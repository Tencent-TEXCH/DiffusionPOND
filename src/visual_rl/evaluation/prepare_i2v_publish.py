"""Publication, recipe writing, and FLUX reference generator for I2V datasets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import torch
import yaml
from PIL import Image

from visual_rl.config import ConfigError
from visual_rl.data import file_sha256
from visual_rl.models import wan_assets
from visual_rl.schema.document import read_document

MODEL = {
    "repo_id": "black-forest-labs/FLUX.1-dev",
    "revision": "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21",
}

_CARD = """---
license: cc-by-nc-4.0
task_categories: [image-to-video]
configs:
  - config_name: default
    data_files:
      - split: train
        path: train/prompts.jsonl
      - split: test
        path: test/prompts.jsonl
---
# I2V Reference Dataset

27,815 training prompts from DanceGRPO's released ConsisID list and 1,000
held-out VidProM test prompts, paired with fixed FLUX.1-dev reference images.
The original evaluation100 is the unchanged prefix of the test split.
This is our cross-dataset evaluation protocol, not the official DanceGRPO split.
Exact normalized and token-set Jaccard>=0.8 train/test overlap is excluded;
semantic paraphrase separation is not guaranteed. Training duplicates and order
are preserved. Selection is independent of generated images and reward scores.

Training images are precomputed, unlike the online per-rollout FLUX images in
the historical paper runs. All algorithms use the same fixed references.
One-time image preparation cost is separate from subsequent training cost.

Sources: [DanceGRPO](https://github.com/XueZeyue/DanceGRPO),
[ConsisID](https://huggingface.co/datasets/BestWishYsh/ConsisID-preview-Data)
(CC-BY-4.0), [VidProM](https://huggingface.co/datasets/WenhaoWang/VidProM)
(CC-BY-NC-4.0), and
[FLUX.1-dev output terms](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md).
The dataset license does not replace upstream attribution or model output terms.

`provenance.json` records source pins, reference generation settings, counts and
manifest hashes. Each JSONL row includes relative image paths and image SHA256.
Model weights, internal machine paths, credentials and training logs are excluded.
"""


class ReferenceGenerator(Protocol):
    def __call__(self, prompt: str, seed: int) -> Image.Image: ...


class FinalizeFn(Protocol):
    def __call__(self, output: str | Path) -> dict[str, object]: ...


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


def _atomic(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def publish_dataset(
    output: str | Path, repo_id: str, *, finalize_fn: FinalizeFn
) -> dict[str, object]:
    from huggingface_hub import HfApi

    output = Path(output)
    provenance = finalize_fn(output)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id):
        raise ConfigError("invalid Hub dataset name")
    expected = {"README.md", "provenance.json", "train/prompts.jsonl", "test/prompts.jsonl"}
    hashes = {name: file_sha256(output / name) for name in expected}
    for split in ("train", "test"):
        for line in (output / split / "prompts.jsonl").read_text().splitlines():
            row = json.loads(line)
            name = f"{split}/{row['image']}"
            expected.add(name)
            hashes[name] = row["image_sha256"]
    try:
        api = HfApi()
        api.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)
        existing = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
        if existing - expected - {".gitattributes"}:
            raise ConfigError("Hub dataset has unrelated files; use a clean destination")
        api.upload_large_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(output),
            num_workers=4,
            allow_patterns=sorted(expected),
        )
        revision = api.repo_info(repo_id=repo_id, repo_type="dataset").sha
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ConfigError("Hub publication has no immutable revision")
        files = {
            entry.path: entry
            for entry in api.list_repo_tree(
                repo_id=repo_id, repo_type="dataset", revision=revision, recursive=True
            )
            if hasattr(entry, "lfs")
        }
        if expected != set(files) - {".gitattributes"}:
            raise ConfigError("published I2V dataset has missing or unrelated files")
        for name in expected:
            remote = files[name]
            if remote.lfs is not None:
                matches = remote.lfs.sha256 == hashes[name]
            else:
                data = (output / name).read_bytes()
                matches = (
                    remote.blob_id
                    == hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                )
            if not matches:
                raise ConfigError("published I2V bytes differ at the selected revision")
    except Exception as exc:
        raise ConfigError(f"HF I2V publication failed ({type(exc).__name__})") from None
    result: dict[str, object] = {
        "repo_id": repo_id,
        "revision": revision,
        "splits": provenance["splits"],
    }
    _atomic(Path(output) / "publication.json", (_json(result) + "\n").encode())
    return result


def write_recipe(
    base_config: str | Path, output: str | Path, publication: Mapping[str, object]
) -> None:
    """Bind a real published commit; no invented URLs, revisions or image hashes."""
    base_config, output = Path(base_config).resolve(), Path(output).resolve()
    if not re.fullmatch(r"[0-9a-f]{40}", publication["revision"]) or any(
        not re.fullmatch(r"[0-9a-f]{64}", publication["splits"][split]["sha256"])
        for split in ("train", "test")
    ):
        raise ConfigError("published I2V dataset requires immutable revision and manifest pins")
    base = read_document(base_config)
    if base["model"]["name"] != "wan_i2v_distilled":
        raise ConfigError("fixed I2V dataset recipes require the Wan backend")
    spec = base["assets"]
    snapshots = [entry for entry in spec["snapshots"] if entry["env"] != "FLUX_REFERENCE_MODEL"]
    snapshots.append(
        {
            "env": "WAN_FIXED_DATASET",
            "repo_id": publication["repo_id"],
            "revision": publication["revision"],
            "repo_type": "dataset",
        }
    )
    name = base["name"] + "-fixed-eval1000"
    document = {
        "extends": os.path.relpath(base_config, output.parent),
        "name": name,
        "assets": {
            "snapshots": snapshots,
            "prompts": [],
            "transformations": [
                e for e in spec["transformations"] if e["action"] != "fixed_images"
            ],
        },
        "model": {
            "options": {
                "reference_mode": "fixed_images",
                "reference_checkpoint": None,
                "reference_revision": None,
            }
        },
        "data": {
            "manifest": "${WAN_FIXED_DATASET}/train/prompts.jsonl",
            "sha256": publication["splits"]["train"]["sha256"],
        },
        "evaluation": {
            "manifest": "${WAN_FIXED_DATASET}/test/prompts.jsonl",
            "manifest_sha256": publication["splits"]["test"]["sha256"],
        },
        "runtime": {"output_dir": "${PAPER_VIDEO_OUTPUT_ROOT}/" + name},
        "provenance": {"kind": "fixed_reference_dataset_extension", "run_id": None},
    }
    if output.exists():
        raise ConfigError("refusing to overwrite a training recipe")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        yaml.safe_dump(document, stream, sort_keys=False)


def _flux_generator() -> ReferenceGenerator:
    wan_assets.require_native_version()
    if not torch.cuda.is_available():
        raise ConfigError("reference generation requires an authorized CUDA training node")
    from diffusers import FluxPipeline

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    pipe = FluxPipeline.from_pretrained(
        MODEL["repo_id"], revision=MODEL["revision"], torch_dtype=torch.bfloat16
    ).to(device)
    for component in pipe.components.values():
        if isinstance(component, torch.nn.Module):
            component.requires_grad_(False).eval()

    def generate(prompt: str, seed: int) -> Image.Image:
        with wan_assets.isolated_rng(seed, device), torch.no_grad():
            return pipe(
                prompt,
                height=400,
                width=640,
                num_inference_steps=30,
                guidance_scale=3.5,
                max_sequence_length=512,
                generator=torch.Generator(device="cpu").manual_seed(seed),
            ).images[0]

    return generate
