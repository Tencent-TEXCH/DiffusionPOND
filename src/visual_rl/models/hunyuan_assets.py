"""Pinned native FastVideo loading and identity-checked cached conditioning."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from visual_rl.config import Experiment
from visual_rl.data import Prompt, PromptDataset
from visual_rl.evaluation.manifest import file_sha256
from visual_rl.models.finetune import FineTuneConfig, prepare_policy
from visual_rl.models.hunyuan import HunyuanVideoAdapter
from visual_rl.rewards.video_reward import VideoReward
from visual_rl.rewards.videoalign import VideoVLMRewardInference
from visual_rl.rewards.videoalign_prompts import build_prompt

NATIVE_REVISION = "15cc71d53cc2e6e18a68ee607d5fb6ba9a99e344"


def native_checkout(root: str | Path | None = None) -> Path:
    """Verify that fastvideo is importable as a standard installed Python package."""
    try:
        native = importlib.import_module("fastvideo")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Hunyuan native loading requires fastvideo installed in the active Python environment"
        ) from exc
    if root is not None:
        return Path(root).resolve()
    return Path(native.__file__).resolve().parent


def cached_conditioning(
    rows: Sequence[Prompt], manifest: str | Path
) -> tuple[torch.Tensor, torch.Tensor]:
    from safetensors import safe_open

    embeddings, masks = [], []
    for row in rows:
        entry = (row.metadata or {}).get("hunyuan_conditioning")
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError("prepare Hunyuan conditioning before training")
        path = Path(manifest).resolve().parent / entry["path"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"conditioning hash differs: {row.sample_id}")
        with safe_open(path, framework="pt", device="cpu") as tensors:
            metadata = tensors.metadata() or {}
            if (metadata.get("prompt_sha256") != hashlib.sha256(row.text.encode()).hexdigest()
                    or metadata.get("native_revision") != NATIVE_REVISION
                    or set(tensors.keys()) != {"prompt_embeds", "attention_mask"}):
                raise ValueError("conditioning prompt/native identity differs")
            embed, mask = tensors.get_tensor("prompt_embeds"), tensors.get_tensor("attention_mask")
        if (embed.ndim != 2 or mask.ndim != 1 or embed.shape[0] != mask.shape[0] + 1
                or not embed.is_floating_point() or not torch.isfinite(embed).all()
                or not ((mask == 0) | (mask == 1)).all()):
            raise ValueError("conditioning must contain pooled token plus masked text tokens")
        embeddings.append(embed)
        masks.append(mask)
    return torch.stack(embeddings), torch.stack(masks)


def load_adapter(c: Experiment, device: torch.device | str) -> HunyuanVideoAdapter:
    native_checkout(c.model.options["native_root"])
    from diffusers import AutoencoderKLHunyuanVideo
    from fastvideo.models.hunyuan_hf.modeling_hunyuan import HunyuanVideoTransformer3DModel
    from fastvideo.utils.parallel_states import initialize_sequence_parallel_state

    initialize_sequence_parallel_state(1)
    common = dict(revision=c.model.revision, local_files_only=True, torch_dtype=torch.float32)
    transformer = HunyuanVideoTransformer3DModel.from_pretrained(c.model.checkpoint, subfolder="transformer", **common)
    if c.model.options["gradient_checkpointing"] and c.runtime.distributed != "fsdp":
        # This pinned native model owns its non-reentrant checkpoint calls;
        # newer Diffusers enable_gradient_checkpointing uses an incompatible hook.
        transformer.gradient_checkpointing = True
    transformer = prepare_policy(transformer, FineTuneConfig(**c.model.options["finetune"]))
    vae = AutoencoderKLHunyuanVideo.from_pretrained(c.model.checkpoint, subfolder="vae", **common)
    vae.enable_tiling()
    adapter = HunyuanVideoAdapter(transformer, vae).eval()
    if c.runtime.distributed != "fsdp":
        adapter.transformer.to(device)
    return adapter


def load_reward(c: Experiment) -> VideoReward:
    base = Path(c.reward.options["backbone"]).resolve(strict=True)
    reward = Path(c.reward.checkpoint).resolve(strict=True)
    inferencer = VideoVLMRewardInference(
        reward, device="cpu", dtype=torch.bfloat16, backbone_path=base
    )
    return VideoReward(inferencer, build_prompt, weights=c.reward.weights,
                       space="fixed_normalized" if c.reward.normalization == "fixed" else "raw",
                       normalization_source=f"VideoReward@{c.reward.revision}", video_fps=c.sampling.fps,
                       reward_fps=c.evaluation.reward_fps, ffprobe=c.model.options["ffprobe"],
                       mq_grayscale=c.reward.options.get("mq_grayscale", False),
                       source_fps=c.reward.options.get("source_fps"))


def prepare_conditioning(
    dataset: PromptDataset,
    *,
    source_manifest: str | Path,
    model_root: str | Path,
    native_root: str | Path,
    output: str | Path,
    device: str | torch.device = "cuda",
) -> dict[str, str]:
    """Generate a new manifest; never mutate a user's source prompt file."""
    from safetensors.torch import save_file

    native_checkout(native_root)
    from fastvideo.utils.load import HunyuanTextEncoderWrapper

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    encoder = HunyuanTextEncoderWrapper(str(Path(model_root).resolve()), device).requires_grad_(False).eval()
    records = []
    with torch.no_grad():
        for index, row in enumerate(dataset.rows):
            embed, mask = encoder.encode_prompt([row.text])
            path = output / f"conditioning-{index:06d}.safetensors"
            save_file({"prompt_embeds": embed[0].contiguous().cpu(), "attention_mask": mask[0].contiguous().cpu()},
                      str(path), metadata={"prompt_sha256": hashlib.sha256(row.text.encode()).hexdigest(),
                                           "native_revision": NATIVE_REVISION})
            records.append({"sample_id": row.sample_id, "prompt": row.text,
                            "metadata": {**(row.metadata or {}), "hunyuan_conditioning": {
                                "path": path.name, "sha256": file_sha256(path)}}})
    manifest = output / "prompts.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in records))
    return {"manifest": str(manifest), "sha256": file_sha256(manifest), "source_manifest": str(source_manifest)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare native Hunyuan text conditioning")
    for option in ("manifest", "sha256", "model-root", "native-root", "output"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    dataset = PromptDataset.load(args.manifest, expected_sha256=args.sha256, task="t2v")
    print(json.dumps(prepare_conditioning(dataset, source_manifest=args.manifest, model_root=args.model_root,
        native_root=args.native_root, output=args.output, device=args.device), sort_keys=True))


if __name__ == "__main__":
    main()
