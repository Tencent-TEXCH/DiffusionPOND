"""AnyFlow Wan2.1 T2V POND family hooks."""

from __future__ import annotations

import torch

from visual_rl.backends.wan_t2v_pond import PONDComponents, WanT2VFamily
from visual_rl.config import ConfigError, Experiment
from visual_rl.models.wan_anyflow import AnyFlowPolicy, flowmap_rollout, flowmap_schedule
from visual_rl.training.pond.family import Policy
from visual_rl.training.pond.rollout import GeneratorSpec, RolloutHistory, renoise_rollout


class AnyFlowT2VFamily(WanT2VFamily):
    """Shared train/eval sampler with target-zero clean replay."""

    clean_replay = True
    evaluation_dtype = torch.float32

    def __init__(self, sampler: str = "renoise") -> None:
        if sampler == "flowmap":
            self.rollout = flowmap_rollout
        elif sampler != "renoise":
            raise ValueError(f"Unknown AnyFlow sampler: {sampler}")

    def load(self, c: Experiment, device: torch.device) -> PONDComponents:
        parts = super().load(c, device)
        if getattr(parts.adapter.transformer.config, "deltatime_type", None) is None:
            raise ConfigError("AnyFlow rollout requires an AnyFlow checkpoint with target-time weights")
        return parts

    def sigmas(self, c: Experiment, device: torch.device) -> torch.Tensor:
        return flowmap_schedule(c.sampling.steps, device=device, **c.sampling.options)

    def evaluation_sigmas(self, c: Experiment, device: torch.device) -> torch.Tensor:
        steps = c.evaluation.sampling_steps or c.sampling.steps
        if steps == c.sampling.steps and c.evaluation.shift is None:
            return self.sigmas(c, device)
        shift = c.evaluation.shift if c.evaluation.shift is not None else c.sampling.options["shift"]
        return flowmap_schedule(steps, shift=shift, device=device)

    @staticmethod
    def clean_policy(predict: AnyFlowPolicy) -> Policy:
        def to_clean(state: torch.Tensor, time: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
            return predict(state, time, rows, target_sigma=torch.zeros_like(time))

        return to_clean

    def replay(
        self,
        predict: AnyFlowPolicy,
        clean: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        return super().replay(self.clean_policy(predict), clean, sigma, rows, generator=generator)

    def replay_exact(
        self,
        predict: AnyFlowPolicy,
        cached: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        return super().replay_exact(
            self.clean_policy(predict), cached, sigma, rows, generator=generator
        )

    def rollout(
        self,
        predict: AnyFlowPolicy,
        noise: torch.Tensor,
        sigmas: torch.Tensor,
        rows: torch.Tensor,
        *,
        steps: int,
        generator: GeneratorSpec,
        grad: bool = False,
        history: RolloutHistory = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return renoise_rollout(
            self.clean_policy(predict),
            noise,
            sigmas,
            rows,
            steps=steps,
            generator=generator,
            grad=grad,
            history=history,
            dtype=dtype,
        )
