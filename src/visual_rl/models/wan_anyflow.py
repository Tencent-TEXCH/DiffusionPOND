"""Bidirectional AnyFlow on native Wan blocks with an explicit target-time embedder (Apache-2.0 NVlabs/AnyFlow algebra)."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Protocol

import torch
from diffusers.configuration_utils import register_to_config
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

from visual_rl.models.replay import ReplayTrace
from visual_rl.training.pond.rollout import GeneratorSpec, RolloutHistory


class AnyFlowPolicy(Protocol):
    """Conditioned AnyFlow predictor accepting an explicit target sigma."""

    def __call__(
        self,
        state: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        target_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class AnyFlowConditionEmbedding(torch.nn.Module):
    def __init__(self, base: torch.nn.Module, gate_value: float, deltatime_type: str) -> None:
        super().__init__()
        for name in (
            "timesteps_proj",
            "time_embedder",
            "act_fn",
            "time_proj",
            "text_embedder",
            "image_embedder",
        ):
            setattr(self, name, getattr(base, name))
        self.delta_embedder = copy.deepcopy(base.time_embedder)
        self.gate_value = gate_value
        self.deltatime_type = deltatime_type
        self._target_timestep: torch.Tensor | None = None

    def forward(
        self,
        timestep: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        timestep_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if timestep_seq_len is not None:
            raise ValueError("AnyFlow does not support per-token timestep sequences")
        if isinstance(timestep, tuple):
            timestep, target = timestep
        else:
            target = self._target_timestep
            if target is None:
                raise ValueError("AnyFlow condition embedder requires an explicit target timestep")
        delta = target if self.deltatime_type == "r" else timestep - target
        # Direct lookup remains valid during FSDP2 unsharding.
        dtype = self.time_proj.weight.dtype
        temb = self.time_embedder(self.timesteps_proj(timestep).to(dtype)).type_as(
            encoder_hidden_states
        )
        demb = self.delta_embedder(self.timesteps_proj(delta).to(dtype)).type_as(
            encoder_hidden_states
        )
        temb = (1 - self.gate_value) * temb + self.gate_value * demb
        projected = self.time_proj(self.act_fn(temb))
        text = self.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)
        return temb, projected, text, encoder_hidden_states_image


class AnyFlowTransformer3DModel(WanTransformer3DModel):
    @register_to_config
    def __init__(
        self,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: str = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: int | None = None,
        added_kv_proj_dim: int | None = None,
        rope_max_seq_len: int = 1024,
        gate_value: float = 0.25,
        deltatime_type: str = "r",
    ) -> None:
        if deltatime_type not in ("r", "t-r"):
            raise ValueError("AnyFlow deltatime_type must be r or t-r")
        if (
            type(gate_value) not in (int, float)
            or not math.isfinite(gate_value)
            or not 0 <= gate_value <= 1
        ):
            raise ValueError("AnyFlow gate_value must be in [0, 1]")
        if image_dim is not None:
            raise ValueError("AnyFlow integration currently supports bidirectional T2V only")
        super().__init__(
            patch_size=patch_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            in_channels=in_channels,
            out_channels=out_channels,
            text_dim=text_dim,
            freq_dim=freq_dim,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            cross_attn_norm=cross_attn_norm,
            qk_norm=qk_norm,
            eps=eps,
            image_dim=image_dim,
            added_kv_proj_dim=added_kv_proj_dim,
            rope_max_seq_len=rope_max_seq_len,
        )
        self.condition_embedder = AnyFlowConditionEmbedding(
            self.condition_embedder, gate_value, deltatime_type
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        r_timestep: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, object] | None = None,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        if (
            timestep.ndim != 1
            or r_timestep.shape != timestep.shape
            or len(timestep) != len(hidden_states)
        ):
            raise ValueError("AnyFlow requires one source and target timestep per video")
        previous = self.condition_embedder._target_timestep
        self.condition_embedder._target_timestep = r_timestep
        try:
            return super().forward(
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image=encoder_hidden_states_image,
                return_dict=return_dict,
                attention_kwargs=attention_kwargs,
            )
        finally:
            self.condition_embedder._target_timestep = previous


def flowmap_schedule(
    steps: int,
    shift: float = 5.0,
    *,
    sigmas: Sequence[float] | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    if type(steps) is not int or steps < 1:
        raise ValueError("AnyFlow sampling steps must be positive")
    if type(shift) not in (int, float) or not math.isfinite(shift) or shift <= 0:
        raise ValueError("AnyFlow shift must be positive and finite")
    if sigmas is not None:
        if (
            not isinstance(sigmas, (list, tuple))
            or len(sigmas) != steps + 1
            or any(type(t) not in (int, float) or not math.isfinite(t) for t in sigmas)
            or sigmas[0] != 1
            or sigmas[-1] != 0
            or any(t <= r for t, r in zip(sigmas[:-1], sigmas[1:]))
        ):
            raise ValueError(
                "AnyFlow sigmas must contain steps+1 strictly decreasing nodes from 1 to 0"
            )
        # Explicit nodes are already shifted; never apply shift a second time.
        return torch.tensor(sigmas, dtype=torch.float64, device=device)
    times = torch.linspace(1, 0, steps + 1, dtype=torch.float64, device=device)
    return shift * times / (1 + (shift - 1) * times)


def flowmap_rollout(
    predict: AnyFlowPolicy,
    noise: torch.Tensor,
    sigmas: torch.Tensor,
    rows: torch.Tensor,
    *,
    steps: int,
    generator: GeneratorSpec = None,
    grad: bool = False,
    history: RolloutHistory = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Run deterministic AnyFlow rollout x_r = x_t - (t - r) u(x_t, t, r); only the final step trains and populates clean history."""
    if steps != len(sigmas) - 1:
        raise ValueError("AnyFlow requires a complete flow-map trajectory")
    state = noise.to(dtype)
    for index in range(steps):
        t, r = sigmas[index], sigmas[index + 1]
        if isinstance(history, ReplayTrace) and not history.fresh_noise:
            history.source = history.select(history.source, state, index, steps)
        with torch.enable_grad() if grad and index == steps - 1 else torch.no_grad():
            velocity = predict(
                state, t.expand(len(state)), rows, target_sigma=r.expand(len(state))
            ).to(dtype)
            state = state - (t - r).to(dtype) * velocity
        if index < steps - 1:
            state = state.detach()
    if isinstance(history, ReplayTrace) and history.fresh_noise:
        # Only the endpoint of a deterministic flow map is a clean prediction.
        history.source = state.detach()
    elif isinstance(history, list):
        history.append(state.detach())
    return state
