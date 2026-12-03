"""Replicated Wan T2V inference workers; torchrun partitions without collectives."""

from __future__ import annotations

import argparse
import json
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from diffusers.utils.torch_utils import randn_tensor

from visual_rl.backends import wan_t2v
from visual_rl.evaluation.vbench import load_saved_config
from visual_rl.evaluation.video_checkpoint import load_policy
from visual_rl.evaluation.video_decode import VideoDecoder
from visual_rl.models.wan_assets import compile_blocks, load_t2v_models
from visual_rl.models.wan_causal_transformer import compile_causal_blocks
from visual_rl.sampling import shifted_schedule
from visual_rl.schema.wan import attention_backend
from visual_rl.training.checkpoint_io import atomic_json, file_digest


@torch.no_grad()
def sample(request_path: str | Path) -> None:
    request = json.loads(Path(request_path).read_text())
    root = Path(request_path).parent
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(0)  # Identical freshly initialized zero-output LoRA at step 0.
    c = load_saved_config(root / "config.json")
    # Leave the transformer on CPU until its full checkpoint has been loaded.
    # FSDP config here is a loader placement choice; no FSDP module is created.
    options = {**c.model.options, "compile": False, "activation_checkpoint_policy": "none"}
    options.pop("gradient_checkpointing", None)
    c = replace(
        c, model=replace(c.model, options=options), runtime=replace(c.runtime, distributed="fsdp")
    )
    torch.backends.cuda.matmul.allow_tf32 = c.model.options["allow_tf32"]
    print(f"rank {rank}: loading Wan components", flush=True)
    adapter, pipe = load_t2v_models(c, device)
    if request["checkpoint"]:
        print(f"rank {rank}: loading checkpoint policy", flush=True)
        if file_digest(Path(request["checkpoint"])) != request["checkpoint_sha256"]:
            raise ValueError("checkpoint receipt changed after planning")
        load_policy(
            adapter.transformer,
            request["checkpoint"],
            config_sha256=request["config_sha256"],
            weights=request["weights"],
        )
    adapter.transformer.to(device).eval()
    compiler = compile_causal_blocks if c.model.name == "wan_causal" else compile_blocks
    if request["compile"]:
        compiler(
            adapter.transformer, fullgraph=attention_backend(c.model.options) == "fa3"
        )
    adapter.vae.to(device).eval()
    parts = SimpleNamespace(adapter=adapter, pipe=pipe)
    decode = adapter.vae_decode
    if decode is None:
        def decode(raw: torch.Tensor) -> torch.Tensor:
            return adapter.vae.decode(raw, return_dict=False)[0]
    decoder = VideoDecoder(
        decode,
        geometry=(c.sampling.frames, c.evaluation.height or c.sampling.height,
                  c.evaluation.width or c.sampling.width),
    )
    prompts = json.loads((root / "prompts.json").read_text())
    sigmas = (
        shifted_schedule(
            c.evaluation.sampling_steps or c.sampling.steps,
            c.evaluation.shift or c.sampling.options["shift"],
            device=device, dtype=torch.float64,
        )
        if c.algorithm.name != "pond"
        else None
    )
    def publish(item: tuple[Future[Path], Path, int, int, int]) -> None:
        future, target, index, sample_index, seed = item
        future.result()
        atomic_json(
            root / "samples" / f"{target.stem}.json",
            {"file": target.name, "bytes": target.stat().st_size, "sha256": file_digest(target),
             "prompt_index": index, "sample": sample_index, "seed": seed},
        )
        print(f"rank {rank}: {index + 1}/{len(prompts)} prompt, sample {sample_index + 1}", flush=True)

    with TemporaryDirectory(prefix="vbench-encode-") as scratch, ThreadPoolExecutor(max_workers=2) as encoder:
        encodes = deque()
        batch_size = request["sampling_batch_size"]
        try:
            for index in range(rank, len(prompts), world):
                row = prompts[index]
                paths = [
                    root / "videos" / f"{index:06d}-{i}.mp4"
                    for i in range(request["samples_per_prompt"])
                ]
                pending = [
                    i
                    for i in range(len(paths))
                    if not (root / "samples" / f"{paths[i].stem}.json").exists()
                ]
                if not pending:
                    continue
                text = (
                    row.get("augmented_prompt", row["prompt"])
                    if request["augmented"]
                    else row["prompt"]
                )
                predict = wan_t2v._predict(
                    c, parts, [SimpleNamespace(text=text)], None, batch_size, device,
                    evaluation=True, output_dtype=torch.float64,
                )
                for offset in range(0, len(pending), batch_size):
                    chunk = pending[offset:offset + batch_size]
                    # Keep one graph shape; discard padding after decoding.
                    batch = chunk + [chunk[-1]] * (batch_size - len(chunk))
                    seeds = [request["seed"] + i for i in batch]
                    shape = wan_t2v._shape(c, batch_size, evaluation=True)
                    if c.algorithm.name == "pond":
                        generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]
                        noise = randn_tensor(
                            shape, device=device, generator=generators, dtype=torch.float32
                        )
                        endpoint = wan_t2v.pond_family(c).evaluation_sample(
                            c, predict, noise, generator=generators
                        )
                    else:
                        noise = randn_tensor(
                            shape, generator=[torch.Generator(device=device).manual_seed(s) for s in seeds],
                            device=device, dtype=torch.float32,
                        )
                        endpoint = wan_t2v.evaluation_endpoint(
                            predict, noise, sigmas, dtype=torch.float64, cpu=False,
                        ).float()
                    # Keep affine constants on the producer stream. The decoder
                    # only waits for this raw latent, never the other way round.
                    raw = adapter.to_vae_latents(endpoint)
                    packets = (packet for decode_batch in raw.split(request["vae_decode_batch_size"])
                               for packet in decoder(decode_batch))
                    for packet, i in zip(packets, chunk):
                        target, seed = paths[i], request["seed"] + i
                        future = encoder.submit(
                            packet.encode, target, fps=c.sampling.fps,
                            ffmpeg=c.model.options["ffmpeg"], ffprobe=c.model.options["ffprobe"],
                            scratch_dir=scratch,
                        )
                        encodes.append((future, target, index, i, seed))
                        if len(encodes) >= 8:
                            publish(encodes.popleft())
        finally:
            # Finish valid in-flight videos even if a later model call fails.
            decoder.close()
            while encodes:
                publish(encodes.popleft())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    sample(parser.parse_args().request)
