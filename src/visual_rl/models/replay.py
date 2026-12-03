"""Inputs retained from a rollout for one differentiable replay per trajectory."""

from dataclasses import dataclass

import torch


@dataclass
class ReplayTrace:
    indices: torch.Tensor | None = None  # Per trajectory; None selects the last input.
    fresh_noise: bool = False
    source: torch.Tensor | None = None

    def capture(
        self,
        selected: torch.Tensor | None,
        state: torch.Tensor,
        previous_clean: torch.Tensor | None,
        index: int,
        depth: int,
    ) -> torch.Tensor | None:
        """Retain the actual input or its clean predecessor for this node."""
        if self.indices is None and index != depth - 1:
            return selected
        if self.fresh_noise:
            # The first rollout input is sigma[0] * epsilon, with no clean term.
            state = torch.zeros_like(state) if previous_clean is None else previous_clean
        return self.select(selected, state, index, depth)

    def select(
        self, selected: torch.Tensor | None, state: torch.Tensor, index: int, depth: int
    ) -> torch.Tensor | None:
        state = state.detach()
        if self.indices is None:
            return state if index == depth - 1 else selected
        if index == 0:
            return state
        assert selected is not None
        mask = (self.indices == index).view(-1, *([1] * (state.ndim - 1)))
        return torch.where(mask, state, selected)


def batch_scale(time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    return time.to(state).reshape(-1, *([1] * (state.ndim - 1)))


def renoise_input(
    clean: torch.Tensor, time: torch.Tensor, generator: torch.Generator | None
) -> torch.Tensor:
    scale = batch_scale(time, clean)
    noise = torch.randn(clean.shape, generator=generator, device=clean.device, dtype=torch.float32)
    return (1 - scale) * clean + scale * noise.to(clean.dtype)
