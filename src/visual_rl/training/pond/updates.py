"""Model-independent POND score adapters (separate or shared PEFT base) and FM/DMD update helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import torch
from diffusers.training_utils import cast_training_params
from peft import LoraConfig
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

from visual_rl.algorithms.pond import dmd_target, flow_pair
from visual_rl.models.base import VelocityAdapter
from visual_rl.training.checkpoint_format import POND_SCORE_ADAPTERS
from visual_rl.training.pond.rollout import (
    GeneratorSpec as GeneratorSpec,
    RolloutHistory as RolloutHistory,
    VelocityPolicy as VelocityPolicy,
    clip_grad_norm as clip_grad_norm,
    euler_rollout as euler_rollout,
    predict_replay_clean as predict_replay_clean,
    renoise_rollout as renoise_rollout,
    replay_last_step as replay_last_step,
)

ADAPTERS = POND_SCORE_ADAPTERS


class ModuleWrapper(Protocol):
    """FSDP or sharding wrapper transforming a transformer module."""

    def __call__(self, module: torch.nn.Module) -> torch.nn.Module: ...


class ScoreModels:
    """Manage two LoRA score adapters and optimizers on one frozen base (separate or shared); callers select active adapters explicitly."""

    def __init__(
        self,
        adapter: VelocityAdapter,
        lora: Mapping[str, object],
        *,
        lr: float,
        betas: tuple[float, float],
        grad_clip: float,
        shared: bool = False,
    ) -> None:
        self.adapter, self.grad_clip, self.updates = adapter, grad_clip, 0
        self.sharded = False
        self.shared = shared
        transformer = adapter.transformer
        self.generator_adapter: str | None
        if shared:
            # The generator adapter is already attached and must stay trainable.
            self.generator_adapter = transformer.active_adapter
            transformer.requires_grad_(False)
            for name, parameter in transformer.named_parameters():
                if f".{self.generator_adapter}." in name and "lora_" in name:
                    parameter.requires_grad_(True)
        else:
            self.generator_adapter = None
            transformer.requires_grad_(False)
        config = LoraConfig(
            r=lora["rank"],
            lora_alpha=lora["alpha"],
            target_modules=list(lora["target_modules"]),
            init_lora_weights="gaussian",
            lora_dropout=0.0,
            bias="none",
        )
        for name in ADAPTERS:
            if shared:  # PeftModel: add_adapter(name, config)
                transformer.add_adapter(name, config)
            else:  # diffusers PeftAdapterMixin: add_adapter(config, adapter_name)
                transformer.add_adapter(config, adapter_name=name)
        self.parameters: dict[str, list[torch.nn.Parameter]] = {}
        for name in ADAPTERS:
            transformer.set_adapter(name)
            cast_training_params(transformer, dtype=torch.float32)
            self.parameters[name] = [
                p for path, p in transformer.named_parameters() if f".{name}." in path and "lora_" in path
            ]
        if not self.parameters[ADAPTERS[0]] or len(set(map(len, self.parameters.values()))) != 1:
            raise RuntimeError("PEFT did not install both score adapters")
        self._generator: list[torch.nn.Parameter] = []
        self._collect_generator()
        self.optimizers: dict[str, torch.optim.AdamW] = {
            name: torch.optim.AdamW(group, lr=lr, betas=betas, weight_decay=0.0)
            for name, group in self.parameters.items()
        }
        if shared:
            self.use_generator()

    def _collect_generator(self) -> None:
        # Parameter objects change only when the base is (re)sharded.
        self._generator = (
            []
            if not self.shared
            else [
                p
                for path, p in self.adapter.transformer.named_parameters()
                if f".{self.generator_adapter}." in path and "lora_" in path
            ]
        )

    def generator_parameters(self) -> list[torch.nn.Parameter]:
        """Trainable generator LoRA parameters, empty without a shared base."""
        return list(self._generator)

    def score_parameter_ids(self) -> set[int]:
        """Identity set of both score adapters, for excluding them from the generator."""
        return {id(p) for group in self.parameters.values() for p in group}

    def use_generator(self) -> None:
        """Select the generator adapter on a shared base; a no-op otherwise."""
        if self.shared:
            assert self.generator_adapter is not None
            self.activate(self.generator_adapter)

    def active(self) -> str:
        """Name of the adapter the score base currently routes through."""
        adapter = self.adapter.transformer
        for attribute in ("active_adapter", "active_adapters"):
            value = getattr(adapter, attribute, None)
            if value is None:
                continue
            active = value() if callable(value) else value
            if active is not None:
                return active[0] if isinstance(active, (list, tuple)) else active
        raise RuntimeError("score base exposes no active adapter; is it a PEFT adapter?")

    def expect(self, name: str) -> None:
        """Assert the base routes through name without changing that state."""
        current = self.active()
        if current != name:
            raise RuntimeError(f"adapter routing is {current!r}, expected {name!r}")

    def expect_generator(self) -> None:
        """Assert the generator adapter is selected; a no-op without a shared base."""
        if self.shared:
            assert self.generator_adapter is not None
            self.expect(self.generator_adapter)

    def _enable_all(self) -> None:
        # PEFT toggles requires_grad on inactive adapters. FSDP2 must see a stable
        # contract; unused adapter gradients remain None and its optimizer is idle.
        groups = list(self.parameters.values())
        if self.shared:
            groups.append(self.generator_parameters())
        for group in groups:
            for parameter in group:
                parameter.requires_grad_(True)

    def shard(self, wrap: ModuleWrapper) -> None:
        """Prepare both adapters before FSDP2 captures their gradient contract."""
        if self.sharded:
            raise ValueError("score model is already sharded")
        defaults = {name: dict(optimizer.defaults) for name, optimizer in self.optimizers.items()}
        self._collect_generator()
        self._enable_all()
        # A shared base was sharded with the generator; only recollect its names.
        if not isinstance(self.adapter.transformer, FSDPModule):
            self.adapter.transformer = wrap(self.adapter.transformer)
        self.parameters = {
            name: [
                p
                for path, p in self.adapter.transformer.named_parameters()
                if f".{name}." in path and "lora_" in path
            ]
            for name in ADAPTERS
        }
        self._collect_generator()
        self.optimizers = {
            name: torch.optim.AdamW(group, **defaults[name])
            for name, group in self.parameters.items()
        }
        self.sharded = True

    def activate(self, name: str) -> None:
        """Route subsequent forwards of the base to adapter name."""
        self.adapter.transformer.set_adapter(name)
        self._enable_all()

    def broadcast(self) -> None:
        for group in self.parameters.values():
            for parameter in group:
                torch.distributed.broadcast(parameter.data, src=0)

    def step(self, name: str) -> float:
        """Average gradients over data-parallel ranks, clip and update."""
        group = self.parameters[name]
        if not self.sharded:
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in group]
            flat = torch.cat([g.flatten() for g in grads])
            torch.distributed.all_reduce(flat)
            flat.div_(torch.distributed.get_world_size())
            for parameter, value in zip(group, flat.split([g.numel() for g in grads])):
                parameter.grad = value.view_as(parameter)
        norm = float(clip_grad_norm(group, self.grad_clip, sharded=self.sharded))
        self.optimizers[name].step()
        for optimizer in self.optimizers.values() if self.sharded else (self.optimizers[name],):
            optimizer.zero_grad(set_to_none=True)
        return norm

    def state_dict(self) -> dict[str, object]:
        if self.sharded:
            for module in self.adapter.transformer.modules():
                if isinstance(module, FSDPModule):
                    module.reshard()
            # A shared base is frozen and identical to the generator's, so save
            # the score adapters only instead of a second copy of the 1.3B model.
            generator = self.generator_parameters()
            for parameter in generator:
                parameter.requires_grad_(False)
            try:
                model, optimizer = get_state_dict(
                    self.adapter.transformer,
                    tuple(self.optimizers.values()),
                    options=StateDictOptions(ignore_frozen_params=True),
                )
            finally:
                for parameter in generator:
                    parameter.requires_grad_(True)
            return {"model": model, "optimizer": optimizer, "updates": self.updates}
        return {
            "updates": self.updates,
            "lora": {n: [p.detach().cpu().clone() for p in g] for n, g in self.parameters.items()},
            "optimizers": {n: o.state_dict() for n, o in self.optimizers.items()},
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if self.sharded:
            generator = self.generator_parameters()
            for parameter in generator:
                parameter.requires_grad_(False)
            try:
                set_state_dict(
                    self.adapter.transformer,
                    tuple(self.optimizers.values()),
                    model_state_dict=state["model"],
                    optim_state_dict=state["optimizer"],
                    options=StateDictOptions(ignore_frozen_params=True, strict=False),
                )
            finally:
                for parameter in generator:
                    parameter.requires_grad_(True)
            self.updates = int(state["updates"])
            return
        with torch.no_grad():
            for name, group in self.parameters.items():
                if [v.shape for v in state["lora"][name]] != [p.shape for p in group]:
                    raise ValueError(f"score checkpoint {name} shape differs")
                for parameter, value in zip(group, state["lora"][name]):
                    parameter.copy_(value)
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        self.updates = int(state["updates"])


def fm_update(
    scores: ScoreModels,
    name: str,
    predict: VelocityPolicy,
    samples_per_prompt: Sequence[Sequence[tuple[torch.Tensor, float]]],
    *,
    shift: float,
    generator: torch.Generator | None,
    microbatch: int,
) -> tuple[float, float]:
    """Run one microbatched flow-matching optimizer step on adapter name; predict must already have that adapter active."""
    pairs = [
        (row, clean, weight)
        for row, samples in enumerate(samples_per_prompt)
        for clean, weight in samples
    ]
    device = pairs[0][1].device
    rows = torch.tensor([row for row, _, _ in pairs], device=device)
    weights = torch.tensor([weight for _, _, weight in pairs], device=device) / len(
        samples_per_prompt
    )
    noisy, time, velocity = flow_pair(
        torch.stack([clean for _, clean, _ in pairs]), shift=shift, generator=generator
    )
    total: float | torch.Tensor = 0.0
    for start in range(0, len(pairs), microbatch):
        index = slice(start, start + microbatch)
        error = (predict(noisy[index], time[index], rows[index]).float() - velocity[index]).square()
        loss = (error.flatten(1).mean(1) * weights[index]).sum()
        loss.backward()
        total += loss.detach()
    return float(total), scores.step(name)


def generator_targets(
    generated: torch.Tensor,
    noisy: torch.Tensor,
    time: torch.Tensor,
    fake_velocity: torch.Tensor,
    real_velocity: torch.Tensor,
    teacher_velocity: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Detached POND target and score gap on one already-noised pair."""
    target, gap = dmd_target(generated, noisy, time, fake_velocity, real_velocity)
    teacher = (
        None
        if teacher_velocity is None
        else dmd_target(generated, noisy, time, fake_velocity, teacher_velocity)[0]
    )
    return target, teacher, gap


__all__ = [
    "ADAPTERS",
    "ModuleWrapper",
    "ScoreModels",
    "VelocityPolicy",
    "clip_grad_norm",
    "euler_rollout",
    "fm_update",
    "generator_targets",
    "predict_replay_clean",
    "renoise_rollout",
    "replay_last_step",
]
