"""Sharded Wan source conversion, rCM architecture selection, and norm-swap tests."""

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

from fixtures.convert_wan import (
    TINY_CONFIG,
    inputs,
    native_shapes,
    original_name,
    run_conversion,
    runtime,
)

@pytest.mark.skipif(diffusers.__version__ != "0.33.1",
                    reason="genuine pinned Diffusers 0.33.1 converter unavailable")
def test_genuine_pinned_norm_swaps_collisions_and_load(tmp_path, inputs):
    _, official = convert._native_converter()
    mapping = convert.rename_keys(["blocks.0.norm2.weight", "blocks.0.norm3.weight",
                                  "img_emb.proj.4.weight"], official)
    assert mapping == {"blocks.0.norm3.weight": "blocks.0.norm2.weight",
                       "blocks.0.norm2.weight": "blocks.0.norm3.weight",
                       "condition_embedder.image_embedder.norm2.weight": "img_emb.proj.4.weight"}
    with pytest.raises(ValueError, match="lossy/colliding"):
        convert.rename_keys(["head.head.weight", "proj_out.weight"], official)
    source, config, tensors = inputs
    tensors = {k: v.to(torch.bfloat16) for k, v in tensors.items()}
    save_file(tensors, str(source))
    run_conversion((source, config, tensors), tmp_path / "out", shard_bytes=512)
    model = diffusers.WanTransformer3DModel.from_pretrained(
        tmp_path / "out", local_files_only=True, torch_dtype=torch.float32)
    for name, value in model.state_dict().items():
        original = tensors["model.diffusion_model." + original_name(name)]
        # Native loading has its own dtype policy; stored bytes are tested above.
        torch.testing.assert_close(value, original.float(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("hidden, layers, billions", [(1536, 30, 1.42), (5120, 40, 14.29)])
def test_rcm_converter_selects_wan_t2v_architecture(hidden, layers, billions):
    from visual_rl.models.convert_rcm_wan import architecture

    config = architecture({"blocks.0.self_attn.q.weight": torch.empty(hidden, hidden, device="meta")})
    with torch.device("meta"):
        model = diffusers.WanTransformer3DModel.from_config(config)
    assert config["num_attention_heads"] * config["attention_head_dim"] == hidden
    assert len(model.blocks) == layers
    assert sum(p.numel() for p in model.parameters()) / 1e9 == pytest.approx(billions, abs=0.01)
    with pytest.raises(ValueError, match="unsupported"):
        architecture({"blocks.0.self_attn.q.weight": torch.empty(2048, 2048, device="meta")})


@pytest.fixture
def sharded_inputs(tmp_path, inputs):
    """The same native tensors, split across shards with an index."""
    _, config, tensors = inputs
    directory = tmp_path / "sharded"
    directory.mkdir()
    names = sorted(tensors)
    weight_map = {}
    for shard, group in enumerate((names[i::3] for i in range(3)), start=1):
        filename = f"model-{shard:05d}-of-00003.safetensors"
        save_file({name: tensors[name] for name in group}, str(directory / filename))
        weight_map.update(dict.fromkeys(group, filename))
    (directory / convert.INDEX_NAME).write_text(json.dumps(
        {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in tensors.values())},
         "weight_map": weight_map}) + "\n")
    return directory, config, tensors


def test_sharded_source_matches_single_file_conversion(tmp_path, inputs, sharded_inputs, runtime):
    """Wan2.1 14B ships as six shards; the result must equal a one-file source."""
    single = run_conversion(inputs, tmp_path / "single")
    files = convert.source_files(sharded_inputs[0])
    assert [f.name for f in files] == [convert.INDEX_NAME] + [
        f"model-{i:05d}-of-00003.safetensors" for i in (1, 2, 3)]
    digest = convert.source_digest(files)
    receipt = convert.convert_checkpoint(sharded_inputs[0], sharded_inputs[1], tmp_path / "sharded-out",
                                         expected_source_sha256=digest)
    assert receipt["source"] == {"sha256": digest, "size": sum(f.stat().st_size for f in files),
                                 "files": [f.name for f in files]}
    assert digest != convert.file_sha256(inputs[0])  # one digest over every shard, not the first
    assert receipt["tensor_count"] == single["tensor_count"]
    assert receipt["mapping_sha256"] == single["mapping_sha256"]

    def tensors_of(output):
        index = json.loads((output / convert.INDEX_NAME).read_text())
        merged = {}
        for filename in set(index["weight_map"].values()):
            merged.update(load_file(str(output / filename)))
        return merged

    expected, actual = tensors_of(tmp_path / "single"), tensors_of(tmp_path / "sharded-out")
    assert expected.keys() == actual.keys()
    for name, value in expected.items():
        assert value.dtype == actual[name].dtype
        assert torch.equal(value.view(torch.uint8), actual[name].view(torch.uint8))


@pytest.mark.parametrize("damage", ["no_index", "wrong_shard", "extra_tensor", "absolute_path"])
def test_sharded_source_rejects_inconsistent_index(tmp_path, sharded_inputs, runtime, damage):
    directory, config, tensors = sharded_inputs
    index = directory / convert.INDEX_NAME
    if damage == "no_index":
        index.unlink()
        with pytest.raises(ValueError, match=convert.INDEX_NAME):
            convert.source_files(directory)
        return
    document = json.loads(index.read_text())
    weight_map = document["weight_map"]
    shards = sorted(set(weight_map.values()))
    if damage == "wrong_shard":
        name = next(n for n, s in weight_map.items() if s == shards[0])
        weight_map[name] = shards[1]
        message = "wrong shard"
    elif damage == "extra_tensor":
        weight_map.pop(next(iter(weight_map)))
        message = "disagree"
    else:
        weight_map[next(iter(weight_map))] = str(directory / shards[0])
        message = "plain sibling files"
    index.write_text(json.dumps(document))
    if damage == "absolute_path":
        with pytest.raises(ValueError, match=message):
            convert.source_files(directory)
        return
    files = convert.source_files(directory)
    with pytest.raises(ValueError, match=message):
        convert.convert_checkpoint(directory, config, tmp_path / "out",
                                   expected_source_sha256=convert.source_digest(files))
