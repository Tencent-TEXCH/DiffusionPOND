# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mellis, Inc.
"""One model load per GPU worker; baseline then online adapter."""

import json
import re
import time
from pathlib import Path

from config import file_hash, require, reusable, sample_fingerprint, write_json


def build_pipeline(cfg):
    # Loader adapted from Pika release examples (Apache-2.0, Mellis Inc.).
    import torch
    from diffusers import ComponentsManager, ModularPipeline

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(
        device="cuda:0", offload_strategy=lambda hooks, *args, **kwargs: hooks
    )
    pipe = ModularPipeline.from_pretrained(
        cfg["snapshot"],
        revision=cfg["revision"],
        workflow="t2va",
        components_manager=manager,
    )
    pipe.load_components(
        pretrained_model_name_or_path=cfg["snapshot"],
        revision=cfg["revision"],
        dtype={
            "vae": torch.float32,
            "audio_vae": torch.float32,
            "default": torch.bfloat16,
        },
    )
    pipe.load_lora_weights(
        cfg["snapshot"],
        revision=cfg["revision"],
        weight_name="fl2va/adapter.safetensors",
    )

    def release_other_components(module, inputs):
        for hook in manager.model_hooks:
            if hook.model is not module and hook.model.device.type == "cuda":
                hook.offload()

    pipe.transformer.register_forward_pre_hook(release_other_components, prepend=True)
    for name, p in pipe.transformer.named_parameters():
        if ".lora_" in name:
            p.data = p.data.float()
    pipe.register_to_config(
        denoising_step_list=[1000 * t for t in cfg["sampling"]["schedule"]]
    )
    return pipe


def apply_online(model, weights, audit):
    import torch

    if audit["merged"]:
        from peft import LoraConfig

        for name, p in model.named_parameters():
            if ".lora_" in name:
                p.data = p.data.to(torch.bfloat16)
        model.fuse_lora(safe_fusing=True)
        model.unload_lora()
        targets = {k[len("transformer.") :].split(".lora_")[0] for k in weights}
        require(targets <= set(dict(model.named_modules())), "Unknown adapter targets")
        model.add_adapter(
            LoraConfig(
                r=audit["rank"],
                lora_alpha=audit["alpha"],
                target_modules=sorted(targets),
                bias="none",
            ),
            adapter_name="default",
        )
    require(
        all(
            c.r == audit["rank"] and c.lora_alpha == audit["alpha"]
            for c in model.peft_config.values()
        ),
        "Adapter rank/alpha mismatch",
    )
    params = {
        "transformer."
        + re.sub(r"(\.lora_[AB]\.)[^.]+(\.weight)$", r"\1default\2", k): p
        for k, p in model.named_parameters()
        if ".lora_" in k
    }
    require(set(params) == set(weights), "Export and inference adapter keys differ")
    with torch.no_grad():
        for k, value in weights.items():
            require(params[k].shape == value.shape, "Adapter shape mismatch: " + k)
            params[k].data = params[k].data.float()
            params[k].copy_(value)
            require(
                torch.equal(params[k].detach().cpu(), value),
                "Adapter copy failed: " + k,
            )


def probe(path, s):
    import av
    import numpy as np

    with av.open(str(path)) as c:
        require(len(c.streams.video) == len(c.streams.audio) == 1, "Missing AV stream")
        v, a = c.streams.video[0], c.streams.audio[0]
        require((v.width, v.height) == (s["width"], s["height"]), "Wrong resolution")
        require(float(v.average_rate) == 24, "Wrong FPS")
        require(
            a.codec_context.sample_rate == 32000 and a.codec_context.channels == 2,
            "Wrong audio format",
        )
        n = sum(1 for _ in c.decode(video=0))
        require(
            n
            == (
                s["requested_frames"]
                if s.get("trim_to_requested")
                else s["actual_frames"]
            ),
            "Wrong frame count",
        )
    with av.open(str(path)) as c:
        audio = list(c.decode(audio=0))
        require(
            audio and all(np.isfinite(f.to_ndarray()).all() for f in audio),
            "Invalid audio",
        )
    return {
        "frames": n,
        "width": v.width,
        "height": v.height,
        "fps": 24,
        "audio_hz": 32000,
        "channels": 2,
    }


def sample(cfg, worker, workers):
    import functools
    import importlib.metadata

    importlib.metadata.packages_distributions = functools.lru_cache(maxsize=1)(
        importlib.metadata.packages_distributions
    )
    out = Path(cfg["output"])
    audit = json.loads((out / "export.json").read_text())
    require(
        file_hash(out / "online.safetensors") == audit["sha256"], "Export hash changed"
    )
    cases = cfg["cases"][worker::workers]
    s = cfg["sampling"]
    fingerprints = {
        v: sample_fingerprint(cfg, v, audit["sha256"]) for v in ["baseline", "trained"]
    }
    pending = {
        v: [
            c
            for c in cases
            if not reusable(out / v / (c["id"] + ".mp4"), fingerprints[v], c)
        ]
        for v in fingerprints
    }

    def record(state, **extra):
        status = dict(state=state, time=time.time(), **extra)
        write_json(out / f"worker{worker}.json", status)
        print(json.dumps(status), flush=True)

    if not any(pending.values()):
        record("complete")
        return
    try:
        record("loading")
        import torch
        from diffusers.utils.export_utils import encode_video
        from safetensors.torch import load_file

        pipe = build_pipeline(cfg)
        calls = [0]
        pipe.transformer.register_forward_pre_hook(
            lambda *args: calls.__setitem__(0, calls[0] + 1)
        )
        for variant in ["baseline", "trained"]:
            if variant == "trained" and pending[variant]:
                apply_online(
                    pipe.transformer, load_file(str(out / "online.safetensors")), audit
                )
            for case in pending[variant]:
                record("sampling", variant=variant, case=case["id"])
                start = time.monotonic()
                calls[0] = 0
                result = pipe(
                    prompt=case["prompt"],
                    width=s["width"],
                    height=s["height"],
                    num_frames=s["requested_frames"],
                    generator=torch.Generator("cpu").manual_seed(case["seed"]),
                    output=["videos", "audio", "sampling_rate"],
                )
                require(calls[0] == s["steps"], "Wrong denoising call count")
                for scheduler, shift in [
                    (pipe.scheduler, 12),
                    (pipe.audio_scheduler, 3),
                ]:
                    expected = torch.tensor(
                        [shift * t / (1 + (shift - 1) * t) for t in s["schedule"]]
                    )
                    require(
                        torch.allclose(
                            scheduler.sigmas.cpu().float(), expected, atol=1e-6
                        ),
                        "Model schedule mismatch",
                    )
                require(
                    torch.isfinite(result["audio"][0]).all().item(),
                    "Non-finite generated audio",
                )
                require(
                    len(result["videos"][0]) == s["actual_frames"],
                    "Wrong generated frame count",
                )
                video = out / variant / (case["id"] + ".mp4")
                video.parent.mkdir(exist_ok=True)
                temp = video.with_suffix(".partial.mp4")
                frames = (
                    s["requested_frames"]
                    if s.get("trim_to_requested")
                    else s["actual_frames"]
                )
                audio = result["audio"][0].detach().float().cpu()
                if s.get("trim_to_requested"):
                    audio = audio[..., : round(frames / 24 * result["sampling_rate"])]
                encode_video(
                    result["videos"][0][:frames],
                    fps=24,
                    output_path=str(temp),
                    audio=audio,
                    audio_sample_rate=result["sampling_rate"],
                )
                media = probe(temp, s)
                temp.replace(video)
                write_json(
                    video.with_suffix(".json"),
                    dict(
                        case=case,
                        fingerprint=fingerprints[variant],
                        sha256=file_hash(video),
                        media=media,
                        transformer_calls=calls[0],
                        video_sigmas=pipe.scheduler.sigmas.cpu().tolist(),
                        audio_sigmas=pipe.audio_scheduler.sigmas.cpu().tolist(),
                        seconds=time.monotonic() - start,
                    ),
                )
                del result
        record("complete")
    except Exception as e:
        record("failed", error=repr(e))
        raise
