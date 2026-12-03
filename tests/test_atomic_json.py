"""An NFS rename acknowledgement must not invalidate a committed publication."""

import errno
import json

import pytest

from visual_rl.training import checkpoint_io as checkpoint


def test_atomic_json_confirms_committed_rename_after_enoent(tmp_path, monkeypatch):
    path = tmp_path / "samples" / "sample.json"
    value = {"prompt": "中文", "betas": (0.9, 0.99), "seed": 4}
    replace = checkpoint.os.replace

    def committed_then_failed(source, target):
        replace(source, target)
        raise FileNotFoundError(errno.ENOENT, "NFS rename reply lost", str(source))

    monkeypatch.setattr(checkpoint.os, "replace", committed_then_failed)
    checkpoint.atomic_json(path, value)
    assert path.read_bytes() == (json.dumps(value, sort_keys=True) + "\n").encode()
    assert not list(path.parent.glob(".publish-*"))


@pytest.mark.parametrize("existing", [None, b"stale", b'{"seed": 4}'])
def test_atomic_json_rejects_unconfirmed_rename(tmp_path, monkeypatch, existing):
    path = tmp_path / "sample.json"
    if existing is not None:
        path.write_bytes(existing)

    def failed(source, target):
        raise FileNotFoundError(errno.ENOENT, "rename did not commit", str(source))

    monkeypatch.setattr(checkpoint.os, "replace", failed)
    with pytest.raises(FileNotFoundError, match="did not commit"):
        checkpoint.atomic_json(path, {"seed": 4})
    assert (path.read_bytes() if path.exists() else None) == existing
    assert not list(tmp_path.glob(".publish-*"))


def test_atomic_json_does_not_mask_other_io_errors(tmp_path, monkeypatch):
    path = tmp_path / "sample.json"
    path.write_text('{"seed": 4}\n')

    def failed(source, target):
        raise OSError(errno.EIO, "storage unavailable")

    monkeypatch.setattr(checkpoint.os, "replace", failed)
    with pytest.raises(OSError, match="storage unavailable"):
        checkpoint.atomic_json(path, {"seed": 4})
    assert path.read_text() == '{"seed": 4}\n'
    assert not list(tmp_path.glob(".publish-*"))
