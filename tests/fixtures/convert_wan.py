"""Shared synthetic Wan checkpoint builders for conversion tests."""

import hashlib
import json
import os
import shutil
import weakref

import pytest
import torch

from visual_rl.models import convert_wan as convert

diffusers = pytest.importorskip("diffusers")
safetensors = pytest.importorskip("safetensors")
safetensors_torch = pytest.importorskip("safetensors.torch")
load_file, save_file = safetensors_torch.load_file, safetensors_torch.save_file

TINY_CONFIG = dict(
    patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=4,
    in_channels=6, out_channels=2, text_dim=8, freq_dim=8, ffn_dim=16,
    num_layers=1, image_dim=8, added_kv_proj_dim=8,
)


def original_name(name):
    # Independent fixture construction, NOT a production replacement converter.
    replacements = {
        "condition_embedder.time_embedder.linear_1": "time_embedding.0",
        "condition_embedder.time_embedder.linear_2": "time_embedding.2",
        "condition_embedder.text_embedder.linear_1": "text_embedding.0",
        "condition_embedder.text_embedder.linear_2": "text_embedding.2",
        "condition_embedder.time_proj": "time_projection.1",
        "condition_embedder.image_embedder.norm1": "img_emb.proj.0",
        "condition_embedder.image_embedder.ff.net.0.proj": "img_emb.proj.1",
        "condition_embedder.image_embedder.ff.net.2": "img_emb.proj.3",
        "condition_embedder.image_embedder.norm2": "img_emb.proj.4",
        "attn1": "self_attn", "attn2": "cross_attn",
        ".to_out.0.": ".o.", ".to_q.": ".q.", ".to_k.": ".k.", ".to_v.": ".v.",
        ".add_k_proj.": ".k_img.", ".add_v_proj.": ".v_img.",
        ".norm_added_k.": ".norm_k_img.",
        "ffn.net.0.proj": "ffn.0", "ffn.net.2": "ffn.2",
        "scale_shift_table": "modulation", "proj_out": "head.head",
    }
    for new, old in replacements.items():
        name = name.replace(new, old)
    if name == "modulation":
        name = "head.modulation"
    name = name.replace("norm2", "norm__tmp").replace("norm3", "norm2")
    return name.replace("norm__tmp", "norm3")


@pytest.fixture
def native_shapes():
    return convert._expected_shapes(diffusers.WanTransformer3DModel, TINY_CONFIG)


@pytest.fixture
def runtime(monkeypatch, native_shapes):
    if diffusers.__version__ == convert.DIFFUSERS_VERSION:
        return convert._native_converter()[1]
    # The pinned converter is unavailable in this environment. Exercise storage
    # with a clearly identified name-map double and the REAL installed Wan model.
    names = {original_name(name): name for name in native_shapes}
    names.update({"blocks.0.norm2.weight": "blocks.0.norm3.weight"})

    def fallback_name_map(checkpoint):
        return {names.get(key.removeprefix("model.diffusion_model."),
                          key.removeprefix("model.diffusion_model.")): value
                for key, value in checkpoint.items()}

    monkeypatch.setattr(convert, "_native_converter",
                        lambda: (diffusers.WanTransformer3DModel, fallback_name_map))
    return fallback_name_map


@pytest.fixture
def inputs(tmp_path, native_shapes):
    source, config = tmp_path / "source.safetensors", tmp_path / "original.json"
    tensors = {}
    dtypes = (torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int64)
    for i, (name, shape) in enumerate(sorted(native_shapes.items())):
        value = (torch.arange(torch.Size(shape).numel()) % 19).reshape(shape).to(dtypes[i % 5])
        if value.is_floating_point() and value.numel() >= 3:
            value.flatten()[:3] = torch.tensor([-0.0, float("inf"), float("nan")])
        tensors["model.diffusion_model." + original_name(name)] = value
    save_file(tensors, str(source))
    config.write_text(json.dumps(TINY_CONFIG, indent=2) + "\n")
    return source, config, tensors


def run_conversion(inputs, output, **kwargs):
    source, config, _ = inputs
    return convert.convert_checkpoint(source, config, output,
                                      expected_source_sha256=convert.file_sha256(source), **kwargs)


