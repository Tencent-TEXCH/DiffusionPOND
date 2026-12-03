"""CPU preparation tests; only the version-gated test claims pinned integration."""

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

def test_tiny_native_meta_architecture(native_shapes):
    assert native_shapes["blocks.0.norm2.weight"] == (8,)
    assert native_shapes["patch_embedding.weight"] == (8, 6, 1, 2, 2)
    assert len(native_shapes) > 40


@pytest.mark.parametrize("shard_bytes", [1, 512, 10**9])
def test_bitwise_preservation_shards_receipt_and_relocation(tmp_path, inputs, runtime,
                                                           shard_bytes):
    output = tmp_path / "transformer"
    receipt = run_conversion(inputs, output, shard_bytes=shard_bytes)
    assert output.is_dir() and output.is_symlink()
    assert not os.path.isabs(os.readlink(output))
    assert not (output / "INCOMPLETE").exists()
    assert (output / "config.json").read_bytes() == inputs[1].read_bytes()
    assert json.loads((output / convert.RECEIPT_NAME).read_text()) == receipt
    assert receipt["source"] == {"sha256": convert.file_sha256(inputs[0]),
                                 "size": inputs[0].stat().st_size}
    assert receipt["config"]["sha256"] == convert.file_sha256(inputs[1])
    assert receipt["value_transform"] == receipt["dtype_transform"] == "none"
    assert str(tmp_path) not in json.dumps(receipt)
    assert receipt["converter"]["diffusers"] == "0.33.1"
    assert receipt["converter"]["implementation_sha256"] == convert.file_sha256(convert.__file__)
    index = json.loads((output / convert.INDEX_NAME).read_text())
    mapping = convert.rename_keys(inputs[2], runtime)
    total, seen, oversized = 0, set(), False
    for filename in set(index["weight_map"].values()):
        tensors = load_file(str(output / filename))
        size = sum(v.numel() * v.element_size() for v in tensors.values())
        assert size <= shard_bytes or len(tensors) == 1
        oversized |= size > shard_bytes
        for name, value in tensors.items():
            assert name not in seen
            seen.add(name)
            assert index["weight_map"][name] == filename
            original = inputs[2][mapping[name]]
            assert value.dtype == original.dtype and value.shape == original.shape
            assert torch.equal(value.flatten().view(torch.uint8),
                               original.flatten().view(torch.uint8))
        total += size
    assert seen == set(mapping) == set(index["weight_map"])
    assert total == receipt["tensor_bytes"] == index["metadata"]["total_size"]
    assert len(seen) == receipt["tensor_count"]
    if shard_bytes == 1:
        assert oversized
    assert {row["path"] for row in receipt["files"]} == {
        "config.json", convert.INDEX_NAME, *index["weight_map"].values()}
    for row in receipt["files"]:
        path = output / row["path"]
        assert path.stat().st_size == row["size"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    backing = output.resolve()
    shutil.move(str(backing), relocated / backing.name)
    shutil.move(str(output), relocated / output.name)
    assert (relocated / output.name / convert.RECEIPT_NAME).is_file()


def test_hash_checked_before_converter_or_staging(tmp_path, inputs, monkeypatch):
    def forbidden():
        pytest.fail("converter must not load on SHA256 mismatch")

    monkeypatch.setattr(convert, "_native_converter", forbidden)
    with pytest.raises(ValueError, match="source SHA256 mismatch"):
        convert.convert_checkpoint(inputs[0], inputs[1], tmp_path / "out",
                                   expected_source_sha256="0" * 64)
    assert not list(tmp_path.glob(".out.staging-*"))


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_shard_budget(tmp_path, inputs, size):
    with pytest.raises(ValueError, match="positive integer"):
        run_conversion(inputs, tmp_path / "out", shard_bytes=size)


@pytest.mark.parametrize("digest", [None, "", "f" * 63, "z" * 64])
def test_invalid_digest(tmp_path, inputs, digest):
    with pytest.raises(ValueError, match="64-digit"):
        convert.convert_checkpoint(inputs[0], inputs[1], tmp_path / "out",
                                   expected_source_sha256=digest)


@pytest.mark.parametrize("kind", ["directory", "file", "dangling-link"])
def test_existing_destination_is_never_changed(tmp_path, inputs, kind):
    output = tmp_path / "out"
    if kind == "directory":
        output.mkdir()
    elif kind == "file":
        output.write_bytes(b"keep")
    else:
        output.symlink_to("absent")
    before = output.lstat()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_conversion(inputs, output)
    assert output.lstat() == before
    assert not list(tmp_path.glob(".out.staging-*"))


@pytest.mark.parametrize("corruption", ["missing", "extra", "shape"])
def test_complete_architecture_validation_before_tensor_load(tmp_path, inputs, runtime,
                                                           monkeypatch, corruption):
    source, _, tensors = inputs
    if corruption == "missing":
        tensors.pop(next(iter(tensors)))
    elif corruption == "extra":
        tensors["unexpected.weight"] = torch.zeros(1)
    else:
        tensors[sorted(tensors)[-1]] = torch.zeros(1)
    save_file(tensors, str(source))
    real_open = safetensors.safe_open

    class MetadataOnly:
        def __init__(self, *args, **kwargs):
            assert kwargs["device"] == "cpu"
            self.reader = real_open(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def keys(self):
            return self.reader.keys()

        def get_slice(self, name):
            return self.reader.get_slice(name)

        def get_tensor(self, name):
            pytest.fail("all keys/shapes must be validated before tensor loading")

    monkeypatch.setattr(safetensors, "safe_open", MetadataOnly)
    with pytest.raises(ValueError, match="mismatch"):
        run_conversion(inputs, tmp_path / "out")
    stage, = tmp_path.glob(".out.staging-*")
    assert (stage / "INCOMPLETE").exists()
    assert not list(stage.glob("*.safetensors"))
    assert not os.path.lexists(tmp_path / "out")


def test_writer_failure_preserves_partial_staging(tmp_path, inputs, runtime, monkeypatch, capsys):
    writes = []

    def failing_write(tensors, filename, **kwargs):
        if writes:
            raise OSError("disk full")
        save_file(tensors, filename, **kwargs)
        writes.append(filename)

    monkeypatch.setattr("safetensors.torch.save_file", failing_write)
    with pytest.raises(OSError, match="disk full"):
        run_conversion(inputs, tmp_path / "out", shard_bytes=1)
    stage, = tmp_path.glob(".out.staging-*")
    assert (stage / "INCOMPLETE").exists() and len(writes) == 1
    assert not (stage / convert.RECEIPT_NAME).exists()
    assert not os.path.lexists(tmp_path / "out")
    assert str(stage) in capsys.readouterr().err


def test_live_tensor_references_bounded_to_shard_plus_incoming(tmp_path, inputs, runtime,
                                                            monkeypatch):
    real_open, refs, budget = safetensors.safe_open, [], 512

    class TrackingReader:
        def __init__(self, *args, **kwargs):
            assert kwargs["device"] == "cpu"
            self.reader = real_open(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def keys(self):
            return self.reader.keys()

        def get_slice(self, name):
            return self.reader.get_slice(name)

        def get_tensor(self, name):
            live_bytes = sum(size for ref, size in refs if ref() is not None)
            assert live_bytes <= budget  # Oversized tensors must flush immediately.
            value = self.reader.get_tensor(name)
            refs.append((weakref.ref(value), value.numel() * value.element_size()))
            return value

    monkeypatch.setattr(safetensors, "safe_open", TrackingReader)
    run_conversion(inputs, tmp_path / "out", shard_bytes=budget)
    assert len(refs) == len(inputs[2])
    assert all(ref() is None for ref, _ in refs)


@pytest.mark.parametrize("kind", ["directory", "file", "dangling-link"])
def test_publication_race_never_overwrites(tmp_path, inputs, runtime, monkeypatch, kind):
    symlink = os.symlink

    def racing_publish(source, target, **kwargs):
        if kind == "directory":
            target.mkdir()
        elif kind == "file":
            target.write_bytes(b"other writer")
        else:
            symlink("absent", target)
        return symlink(source, target, **kwargs)

    monkeypatch.setattr(convert.os, "symlink", racing_publish)
    output = tmp_path / "out"
    with pytest.raises(FileExistsError):
        run_conversion(inputs, output)
    if kind == "directory":
        assert output.is_dir() and not list(output.iterdir())
    elif kind == "file":
        assert output.read_bytes() == b"other writer"
    else:
        assert os.readlink(output) == "absent"
    stage, = tmp_path.glob(".out.staging-*")
    assert (stage / "INCOMPLETE").exists()
    assert (stage / convert.RECEIPT_NAME).exists()


def test_source_mutation_prevents_publication(tmp_path, inputs, runtime, monkeypatch):
    def mutate_source(tensors, filename, **kwargs):
        save_file(tensors, filename, **kwargs)
        with inputs[0].open("ab") as stream:
            stream.write(b"changed")

    monkeypatch.setattr("safetensors.torch.save_file", mutate_source)
    with pytest.raises(ValueError, match="source changed"):
        run_conversion(inputs, tmp_path / "out")
    assert not os.path.lexists(tmp_path / "out")


def test_cli_required_hash_and_receipt(tmp_path, inputs, runtime, capsys):
    with pytest.raises(SystemExit) as error:
        convert.main(["--source", str(inputs[0]), "--original-config", str(inputs[1]),
                      "--output-dir", str(tmp_path / "out")])
    assert error.value.code == 2
    capsys.readouterr()
    convert.main(["--source", str(inputs[0]), "--original-config", str(inputs[1]),
                  "--output-dir", str(tmp_path / "out"), "--shard-bytes", "512",
                  "--expected-source-sha256", convert.file_sha256(inputs[0]).upper()])
    assert json.loads(capsys.readouterr().out)["shard_bytes"] == 512


def test_installed_version_gate():
    if diffusers.__version__ == convert.DIFFUSERS_VERSION:
        assert callable(convert._native_converter()[1])
    else:
        with pytest.raises(RuntimeError, match="requires diffusers==0.33.1"):
            convert._native_converter()


