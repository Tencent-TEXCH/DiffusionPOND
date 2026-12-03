"""Shared optimizer, GradScaler, and state comparison helpers for scaled update tests."""

import copy
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.parallel import DistributedDataParallel as DDP

from visual_rl.training.checkpoint import load_checkpoint, save_checkpoint
from visual_rl.training.state import PolicyShadow, Progress
from visual_rl.training.update import TerminalStepError, accumulated_step


class CountingAdamW(torch.optim.AdamW):
    def __init__(self, parameters):
        super().__init__(parameters, lr=0.01)
        self.steps = 0
        self.last_gradients = []

    def step(self, closure=None):
        self.steps += 1
        self.last_gradients = [
            p.grad.clone() for group in self.param_groups for p in group["params"]
            if p.grad is not None
        ]
        return super().step(closure)


class RecordingScaler(torch.amp.GradScaler):
    def __init__(self, **kwargs):
        super().__init__("cpu", init_scale=128.0, growth_interval=2, **kwargs)
        self.steps = 0
        self.updates = []

    def step(self, optimizer, *args, **kwargs):
        self.steps += 1
        return super().step(optimizer, *args, **kwargs)

    def update(self, new_scale=None):
        self.updates.append(new_scale)
        return super().update(new_scale)


def case(dropout=0.0):
    torch.manual_seed(73)
    model = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(3, 2))
    optimizer = CountingAdamW(model.parameters())
    x, y = torch.randn(7, 3), torch.randn(7, 2)
    mask = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])

    def loss(rows):
        return (model(x[rows]) - y[rows]).square().mean(1) * mask[rows]

    return model, optimizer, loss


def run(model, optimizer, loss, **kwargs):
    return accumulated_step(
        model, optimizer, list(range(7)), loss, microbatch=2,
        denominator=7, max_grad_norm=0.1, **kwargs,
    )


def assert_state_equal(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_state_equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_state_equal(left, right)
    else:
        assert actual == expected


