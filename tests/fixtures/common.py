"""Common test assertions, paths, thread control, and mocked FA3 fixtures."""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F

EXAMPLE = Path(__file__).resolve().parents[2] / "configs/examples/cpu_smoke.yaml"


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    else:
        assert left == right


def assert_tree_close(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_tree_close(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_tree_close(a, b)
    else:
        assert actual == expected


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def fake_fa3():
    monkeypatch = pytest.MonkeyPatch()
    module = ModuleType("flash_attn_interface")
    module.__spec__ = ModuleSpec("flash_attn_interface", None)

    def attention(
        q,
        k,
        v,
        *,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        seqused_k,
        causal,
    ):
        batch = seqused_k.shape[0]
        q = q.unflatten(0, (batch, max_seqlen_q))
        k = k.unflatten(0, (batch, max_seqlen_k))
        v = v.unflatten(0, (batch, max_seqlen_k))
        valid = torch.arange(max_seqlen_k)[None, :] < seqused_k[:, None]
        k = torch.where(valid[:, :, None, None], k, 0.0)
        v = torch.where(valid[:, :, None, None], v, 0.0)
        return (
            F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=valid[:, None, None, :],
            )
            .transpose(1, 2)
            .flatten(0, 1)
        )

    module.flash_attn_varlen_func = attention
    monkeypatch.setitem(sys.modules, "flash_attn_interface", module)
    yield
    monkeypatch.undo()
