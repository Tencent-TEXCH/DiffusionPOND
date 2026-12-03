"""Checkpoint publication must distinguish ambiguous rename from lost data."""
from pathlib import Path
import pytest
import torch
from visual_rl.training import checkpoint_io as io

def test_write_state_roundtrip(tmp_path):
    target = tmp_path / "rank.pt"
    state = {"value": torch.arange(6)}
    receipt = io.write_state(target, state)
    assert receipt == {"file": "rank.pt", "bytes": target.stat().st_size,
                       "sha256": io.file_digest(target)}
    assert torch.equal(torch.load(target, weights_only=True)["value"], state["value"])
    assert not list(tmp_path.glob(".pending-*"))

def test_write_state_accepts_verified_committed_rename(tmp_path, monkeypatch):
    target = tmp_path / "rank.pt"
    replace = io.os.replace
    def ambiguous(source, destination):
        replace(source, destination)
        raise FileNotFoundError("simulated NFS lost rename reply")
    monkeypatch.setattr(io.os, "replace", ambiguous)
    receipt = io.write_state(target, {"value": torch.arange(6)})
    assert receipt["sha256"] == io.file_digest(target)
    assert receipt["bytes"] == target.stat().st_size
    assert torch.equal(torch.load(target, weights_only=True)["value"], torch.arange(6))
    assert not list(tmp_path.glob(".pending-*"))

@pytest.mark.parametrize("damage", ["missing", "short", "same_size_changed"])
def test_write_state_rejects_unverified_rename(tmp_path, monkeypatch, damage):
    target = tmp_path / "rank.pt"
    replace = io.os.replace
    def ambiguous(source, destination):
        if damage != "missing":
            replace(source, destination)
            payload = Path(destination).read_bytes()
            if damage == "short":
                payload = payload[:-1]
            else:
                payload = bytes([payload[0] ^ 1]) + payload[1:]
            Path(destination).write_bytes(payload)
        raise FileNotFoundError("simulated missing or corrupt publication")
    monkeypatch.setattr(io.os, "replace", ambiguous)
    with pytest.raises(FileNotFoundError):
        io.write_state(target, {"value": torch.arange(6)})
    assert not list(tmp_path.glob(".pending-*"))
