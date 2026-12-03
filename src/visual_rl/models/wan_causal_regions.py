"""Opaque B1 reduction custom ops for compiled batched no-grad causal sampling, preserving pointwise rounding and batched GEMMs/FA3."""
import torch

from visual_rl.models.wan_causal_batch_norm import modulated_norm, rms_norm
from visual_rl.models.wan_causal_welford import residual_norm


@torch.library.custom_op("visual_rl_causal_regions::modulated", mutates_args=())
def modulated(x: torch.Tensor, table: torch.Tensor, time: torch.Tensor,
              eps: float) -> torch.Tensor:
    with torch.no_grad():
        return modulated_norm(x, table, time, eps)


@modulated.register_fake
def _fake_modulated(
    x: torch.Tensor, table: torch.Tensor, time: torch.Tensor, eps: float
) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("visual_rl_causal_regions::residual_affine", mutates_args=())
def residual_affine(x: torch.Tensor, y: torch.Tensor, table: torch.Tensor,
                    time: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                    eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        return residual_norm(x, y, table, time, weight, bias, eps, affine=True)


@residual_affine.register_fake
def _fake_affine(
    x: torch.Tensor,
    y: torch.Tensor,
    table: torch.Tensor,
    time: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("visual_rl_causal_regions::residual_modulated", mutates_args=())
def residual_modulated(x: torch.Tensor, y: torch.Tensor, table: torch.Tensor,
                       time: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        return residual_norm(x, y, table, time, table, table, eps, affine=False)


@residual_modulated.register_fake
def _fake_resmod(
    x: torch.Tensor, y: torch.Tensor, table: torch.Tensor, time: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("visual_rl_causal_regions::rms", mutates_args=())
def rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    with torch.no_grad():
        return rms_norm(x, weight, eps)


@rms.register_fake
def _fake_rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.empty_like(x)
