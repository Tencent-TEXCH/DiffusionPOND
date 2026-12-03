"""Fixed-order FP32 Triton Welford kernel reproducing B1 1536-feature LayerNorm arithmetic for no-grad causal sampling."""
import torch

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
    def _combine(m1, v1, n1, m2, v2, n2):
        delta = m2 - m1
        count = n1 + n2
        ratio = tl.where(count == 0.0, 0.0, n2 / count)
        return m1 + delta * ratio, v1 + v2 + delta * delta * n1 * ratio, count

    @triton.jit
    def _rounded_residual(X, Y, TABLE, TIME, batch, token, r,
                          XS0: tl.constexpr, XS1: tl.constexpr,
                          YS0: tl.constexpr, YS1: tl.constexpr,
                          TS0: tl.constexpr, AFFINE: tl.constexpr):
        x = tl.load(X + batch * XS0 + token * XS1 + r).to(tl.float32)
        y = tl.load(Y + batch * YS0 + token * YS1 + r).to(tl.float32)
        if AFFINE:
            table_gate = tl.load(TABLE + 3072 + r)
            time_gate = tl.load(TIME + batch * TS0 + 3072 + r)
            gate = (table_gate + time_gate).to(tl.bfloat16).to(tl.float32)
            y = (y * gate).to(tl.bfloat16).to(tl.float32)
        return (x + y).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _kernel(X, Y, TABLE, TIME, WEIGHT, BIAS, RESIDUAL, NORMALIZED,
                S: tl.constexpr, XS0: tl.constexpr, XS1: tl.constexpr,
                YS0: tl.constexpr, YS1: tl.constexpr, TS0: tl.constexpr,
                EPS: tl.constexpr, AFFINE: tl.constexpr):
        row = tl.program_id(0)
        batch, token = row // S, row % S
        lanes = tl.arange(0, 512)[None, :]
        mean = tl.full((1, 512), 0, tl.float32)
        m2 = tl.full((1, 512), 0, tl.float32)
        count = tl.full((1, 512), 0, tl.float32)
        for offset in range(0, 1536, 512):
            r = lanes + offset
            value = _rounded_residual(X, Y, TABLE, TIME, batch, token, r,
                                      XS0, XS1, YS0, YS1, TS0, AFFINE)
            if offset == 0:
                mean = value
                m2 = tl.full((1, 512), 0, tl.float32)
                count = tl.full((1, 512), 1, tl.float32)
            else:
                delta = value - mean
                new_count = count + 1
                new_mean = mean + delta / new_count
                m2 = m2 + delta * (value - new_mean)
                mean, count = new_mean, new_count
            tl.store(RESIDUAL + row * 1536 + r, value)
        mean, m2, count = tl.reduce((mean, m2, count), 1, _combine)
        mean, m2 = mean[:, None], m2[:, None]
        for offset in range(0, 1536, 512):
            r = lanes + offset
            value = _rounded_residual(X, Y, TABLE, TIME, batch, token, r,
                                      XS0, XS1, YS0, YS1, TS0, AFFINE)
            centered = value - mean
            variance = m2 / 1536.0
            inv = libdevice.rsqrt(variance + EPS)
            normalized = centered * inv
            if AFFINE:
                weight = tl.load(WEIGHT + r)
                bias = tl.load(BIAS + r)
                result = normalized * weight + bias
            else:
                scale = tl.load(TABLE + 6144 + r) + tl.load(TIME + batch * TS0 + 6144 + r)
                shift = tl.load(TABLE + 4608 + r) + tl.load(TIME + batch * TS0 + 4608 + r)
                result = normalized * (scale + 1.0) + shift
            tl.store(NORMALIZED + row * 1536 + r, result)
else:
    _combine = None
    _kernel = None


def residual_norm(
    x: torch.Tensor,
    y: torch.Tensor,
    table: torch.Tensor,
    time: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    *,
    affine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _kernel is None:
        raise RuntimeError("triton is required for fixed causal normalization")
    if x.dtype != torch.bfloat16 or x.shape[-1] != 1536:
        raise ValueError("fixed causal normalization requires BF16 width1536")
    if x.stride(-1) != 1 or y.stride(-1) != 1:
        raise ValueError("fixed causal normalization requires contiguous features")
    residual = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    normalized = torch.empty_like(residual)
    _kernel[(x.shape[0] * x.shape[1],)](
        x, y, table, time, weight, bias, residual, normalized,
        x.shape[1], x.stride(0), x.stride(1), y.stride(0), y.stride(1),
        time.stride(0), eps, affine, num_warps=8, num_stages=1,
        enable_fp_fusion=False)
    return residual, normalized
