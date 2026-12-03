"""Rank-local parameter-only EMA/old-policy shadows for FSDP2 (same-topology checkpoint format; buffers must be frozen)."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from weakref import WeakSet

import torch
from torch.distributed._composable.fsdp import FSDPModule

from visual_rl.training.checkpoint_group import CheckpointGroup
from visual_rl.training.fsdp_layout import model_layout

_ACTIVE_MODELS: WeakSet[torch.nn.Module] = WeakSet()


class FSDPPolicyShadow:
    """Rank-local FSDP2 parameter shadow supporting no-grad inference swaps; failed restores leave the guard locked."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        exclude: Iterable[int] = frozenset(),
        device: str | torch.device | None = None,
    ) -> None:
        """Initialize local parameter shadow, skipping parameter ids in exclude and storing live shards on device (CPU if None)."""
        self.model = model
        self.device = torch.device("cpu" if device is None else device)
        self.active = False
        self._exclude = frozenset(exclude)
        self._group = CheckpointGroup.for_fsdp(model)
        self._check_idle()
        self._metadata()  # Validate the supported FSDP configuration before mutation.
        self._reshard()
        self._parameters = self._live()
        if not self._parameters:
            raise ValueError("policy shadow requires parameters")
        self._layout = self._metadata()
        self.shadow = self._snapshot()

    def _live(self) -> dict[str, torch.nn.Parameter]:
        return {name: p for name, p in self.model.named_parameters()
                if p.requires_grad and id(p) not in self._exclude}

    def _metadata(self) -> dict[str, object]:
        # Reuse checkpoint's per-parameter layout and topology checks,
        # without constructing an optimizer or invoking any state_dict hooks.
        return model_layout(self.model, self._group)

    def _check_idle(self) -> None:
        if self.model in _ACTIVE_MODELS:
            raise RuntimeError("policy shadow requires no active swap")
        self._check_gradients()

    def _check_gradients(self) -> None:
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("policy shadow requires cleared gradients")

    def _reshard(self) -> None:
        for module in self.model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

    def _prepare(self) -> None:
        self._check_gradients()
        self._reshard()
        live = self._live()
        if (live.keys() != self._parameters.keys()
                or any(live[name] is not p for name, p in self._parameters.items())
                or self._metadata() != self._layout):
            raise ValueError("policy shadow model topology/layout changed")

    def _snapshot(self) -> dict[str, torch.Tensor]:
        return {name: p.to_local().detach().to(device=self.device, copy=True)
                for name, p in self._parameters.items()}

    def _validate(self, values: object) -> None:
        if not isinstance(values, dict) or values.keys() != self._parameters.keys():
            raise ValueError("policy shadow parameter names differ")
        for name, p in self._parameters.items():
            value = values[name]
            if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                    or value.shape != p.to_local().shape or value.dtype != p.dtype
                    or value.stride() != p.to_local().stride()):
                raise ValueError(f"policy shadow shard shape/dtype/layout differs: {name}")
        # One host synchronization for all shards, not one per parameter.
        finite = torch.stack([torch.isfinite(values[name]).all().to(self.device) for name in self._parameters])
        if not finite.all():
            name = list(self._parameters)[int(finite.logical_not().nonzero()[0])]
            raise ValueError(f"nonfinite policy shadow: {name}")

    @torch.no_grad()
    def _copy(self, values: dict[str, torch.Tensor]) -> None:
        for name, p in self._parameters.items():
            p.to_local().copy_(values[name])

    @contextmanager
    def use(self) -> Iterator[None]:
        self._check_idle()
        self._prepare()
        self._validate(self.shadow)
        current = self._snapshot()
        self.active = True
        _ACTIVE_MODELS.add(self.model)
        try:
            self._copy(self.shadow)
            with torch.no_grad():
                yield
        finally:
            self._prepare()
            self._copy(current)
            _ACTIVE_MODELS.remove(self.model)
            self.active = False

    @torch.no_grad()
    def update(self, decay: float) -> None:
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("decay must be finite and in [0, 1)")
        self._check_idle()
        self._prepare()
        for name, p in self._parameters.items():
            current = p.to_local().detach().to(self.device)
            if decay == 0:
                self.shadow[name].copy_(current)
            else:
                self.shadow[name].mul_(decay).add_(current, alpha=1 - decay)

    def state_dict(self) -> dict[str, object]:
        self._check_idle()
        self._prepare()
        return {"schema_version": 1, "rank": self._group.rank,
                "layout": copy.deepcopy(self._layout),
                "parameters": {name: p.to(device="cpu", copy=True) for name, p in self.shadow.items()}}

    def load_state_dict(self, state: object) -> None:
        self._check_idle()
        self._prepare()
        if (not isinstance(state, dict)
                or state.keys() != {"schema_version", "rank", "layout", "parameters"}
                or state["schema_version"] != 1 or state["rank"] != self._group.rank
                or state["layout"] != self._layout):
            raise ValueError("policy shadow checkpoint schema/rank/topology/layout differs")
        self._validate(state["parameters"])
        self.shadow = {name: p.detach().to(device=self.device, copy=True)
                       for name, p in state["parameters"].items()}
