"""Offline rCM Wan2.1 T2V checkpoint converter to Diffusers 0.33.1 format without changing tensor values or dtype.

Strips net. prefixes, drops scalar counters, reshapes the flattened Conv3d patch kernel, and reuses the official name converter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from visual_rl.models.convert_wan import (
    INDEX_NAME,
    RECEIPT_NAME,
    _expected_shapes,
    _native_converter,
    _write_json,
    file_sha256,
    rename_keys,
)

PREFIX = "net."
COUNTERS = {
    "accum_video_sample_counter",
    "accum_image_sample_counter",
    "accum_iteration",
    "accum_train_in_hours",
}
# Wan-AI/Wan2.1-T2V-1.3B-Diffusers transformer/config.json.
T2V_1_3B_CONFIG: dict[str, object] = {
    "_class_name": "WanTransformer3DModel",
    "_diffusers_version": "0.33.1",
    "added_kv_proj_dim": None,
    "attention_head_dim": 128,
    "cross_attn_norm": True,
    "eps": 1e-06,
    "ffn_dim": 8960,
    "freq_dim": 256,
    "image_dim": None,
    "in_channels": 16,
    "num_attention_heads": 12,
    "num_layers": 30,
    "out_channels": 16,
    "patch_size": [1, 2, 2],
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 1024,
    "text_dim": 4096,
}
# Wan-AI/Wan2.1-T2V-14B-Diffusers@38ec498cb3208fb688890f8cc7e94ede2cbd7f68 transformer/config.json.
T2V_14B_CONFIG: dict[str, object] = {
    **T2V_1_3B_CONFIG,
    "ffn_dim": 13824,
    "num_attention_heads": 40,
    "num_layers": 40,
}
# Native hidden size (blocks.0.self_attn.q.weight rows) -> architecture.
CONFIGS: dict[int, dict[str, object]] = {1536: T2V_1_3B_CONFIG, 5120: T2V_14B_CONFIG}


def architecture(state: Mapping[str, torch.Tensor]) -> dict[str, object]:
    """The Diffusers config matching a native state dict's hidden size."""
    weight = state.get("blocks.0.self_attn.q.weight")
    if weight is None or weight.ndim != 2 or weight.shape[0] not in CONFIGS:
        raise ValueError("unsupported rCM Wan2.1 T2V architecture")
    return CONFIGS[weight.shape[0]]


def native_state(checkpoint: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip net. and drop exactly the known scalar counters."""
    state: dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not key.startswith(PREFIX):
            raise ValueError(f"unexpected non-network rCM entry: {key}")
        name = key[len(PREFIX) :]
        if name in COUNTERS:
            if value.ndim:
                raise ValueError(f"rCM counter {name} is not scalar")
            continue
        state[name] = value
    return state


def convert_checkpoint(
    source: str | Path,
    output_dir: str | Path,
    *,
    expected_source_sha256: str | None = None,
) -> dict[str, object]:
    from safetensors.torch import save_file

    source_path = Path(source)
    output = Path(os.path.abspath(output_dir))
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite output: {output}")
    digest = file_sha256(source_path)
    if expected_source_sha256 is not None and digest != expected_source_sha256.lower():
        raise ValueError("source SHA256 mismatch; conversion not started")
    model_cls, converter = _native_converter()
    state = native_state(torch.load(source_path, map_location="cpu", mmap=True, weights_only=True))
    config = architecture(state)
    expected = _expected_shapes(model_cls, config)
    mapping = rename_keys(state, converter)  # new name -> native name
    if set(mapping) != set(expected):
        raise ValueError(
            f"Wan key mismatch: missing={sorted(set(expected) - set(mapping))} "
            f"extra={sorted(set(mapping) - set(expected))}"
        )
    tensors: dict[str, torch.Tensor] = {}
    for name, old in sorted(mapping.items()):
        tensor = state[old]
        if name == "patch_embedding.weight":
            # Linear over "(c kt kh kw)" is the row-major flattening of Conv3d [o, c, kt, kh, kw].
            tensor = tensor.reshape(expected[name])
        if tuple(tensor.shape) != expected[name]:
            raise ValueError(
                f"Wan shape mismatch: {old} -> {name}: {tuple(tensor.shape)} != {expected[name]}"
            )
        tensors[name] = tensor.contiguous()
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    print(f"rCM conversion staging: {stage}", file=sys.stderr, flush=True)
    filename = "diffusion_pytorch_model.safetensors"
    save_file(tensors, str(stage / filename), metadata={"format": "pt"})
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    _write_json(
        stage / INDEX_NAME,
        {"metadata": {"total_size": total}, "weight_map": {name: filename for name in tensors}},
    )
    (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    receipt: dict[str, object] = {
        "schema_version": "rcm-wan-checkpoint-conversion/v1",
        "source": {
            "name": source_path.name,
            "sha256": digest,
            "size": source_path.stat().st_size,
        },
        "converter": {
            "diffusers": converter.__module__,
            "implementation_sha256": file_sha256(__file__),
            "convert_wan_sha256": file_sha256(Path(__file__).with_name("convert_wan.py")),
        },
        "mapping_sha256": hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest(),
        "dropped": sorted(COUNTERS),
        "value_transform": "patch_embedding reshape only",
        "dtype_transform": "none",
        "tensor_count": len(tensors),
        "tensor_bytes": total,
        "files": [
            {"path": f.name, "size": f.stat().st_size, "sha256": file_sha256(f)}
            for f in sorted(stage.iterdir())
        ],
    }
    _write_json(stage / RECEIPT_NAME, receipt)
    os.symlink(stage.name, output, target_is_directory=True)
    return receipt


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-source-sha256")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            convert_checkpoint(
                args.source, args.output_dir, expected_source_sha256=args.expected_source_sha256
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
