"""Single-launch batched Triton normalization preserving B1 2048-lane/16-warp reduction arithmetic for compiled no-grad causal sampling."""
import torch

from visual_rl.models.wan_causal_welford import _combine

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None
    tl = None
    libdevice = None


if triton is not None:
    @triton.jit
    def _modulated_kernel(X, TABLE, TIME, OUT, S: tl.constexpr,
                          TS0: tl.constexpr, EPS: tl.constexpr):
        row = tl.program_id(0)
        batch = row // S
        r = tl.arange(0, 2048)[None, :]
        mask = r < 1536
        value = tl.load(X + row * 1536 + r, mask, other=0).to(tl.float32)
        # Original B1 Welford has one reduction segment; padding has zero weight.
        mean = tl.where(mask, value, 0.0)
        m2 = tl.full((1, 2048), 0, tl.float32)
        count = tl.where(mask, 1.0, 0.0)
        mean, m2, count = tl.reduce((mean, m2, count), 1, _combine)
        centered = value - mean[:, None]
        variance = m2[:, None] / 1536.0
        normalized = centered * libdevice.rsqrt(variance + EPS)
        table_scale = tl.load(TABLE + 1536 + r, mask, other=0)
        time_scale = tl.load(TIME + batch * TS0 + 1536 + r, mask, other=0)
        scale = table_scale + time_scale
        table_shift = tl.load(TABLE + r, mask, other=0)
        time_shift = tl.load(TIME + batch * TS0 + r, mask, other=0)
        shift = table_shift + time_shift
        # No intermediate BF16 round here: original compiled B1 fuses the FP32
        # normalized result directly into time modulation.
        result = normalized * (scale + 1.0) + shift
        tl.store(OUT + row * 1536 + r, result, mask)

    @triton.jit
    def _rms_kernel(X, WEIGHT, OUT, EPS: tl.constexpr):
        row = tl.program_id(0)
        r = tl.arange(0, 2048)[None, :]
        mask = r < 1536
        value = tl.load(X + row * 1536 + r, mask, other=0).to(tl.float32)
        square = value * value
        total = tl.sum(square, 1)[:, None]
        normalized = value * libdevice.rsqrt(total / 1536.0 + EPS)
        # Projection add has already rounded to BF16 at this opaque boundary.
        # Preserve the original RMS result and weight rounds before multiplication.
        rounded = normalized.to(tl.bfloat16).to(tl.float32)
        weight = tl.load(WEIGHT + r, mask, other=0).to(tl.bfloat16).to(tl.float32)
        result = rounded * weight
        tl.store(OUT + row * 1536 + r, result, mask)
else:
    _modulated_kernel = None
    _rms_kernel = None


def _check(x: torch.Tensor) -> None:
    if x.ndim != 3 or x.shape[-1] != 1536 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("batched causal normalization requires contiguous BF16 [B,S,1536]")


def modulated_norm(
    x: torch.Tensor, table: torch.Tensor, time: torch.Tensor, eps: float
) -> torch.Tensor:
    if _modulated_kernel is None:
        raise RuntimeError("triton is required for batched causal normalization")
    _check(x)
    out = torch.empty_like(x)
    _modulated_kernel[(x.shape[0] * x.shape[1],)](
        x, table, time, out, x.shape[1], time.stride(0), eps,
        num_warps=16, num_stages=1, enable_fp_fusion=False)
    return out


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if _rms_kernel is None:
        raise RuntimeError("triton is required for batched causal normalization")
    _check(x)
    out = torch.empty_like(x)
    _rms_kernel[(x.shape[0] * x.shape[1],)](
        x, weight, out, eps, num_warps=16, num_stages=1,
        enable_fp_fusion=False)
    return out
