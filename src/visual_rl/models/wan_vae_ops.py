"""Opt-in inference-only compiled FP32 Wan 0.33.1 VAE decoder norm/SiLU regions leaving convolutions and cache updates in Python."""

from __future__ import annotations

from types import FunctionType, MethodType
from typing import Protocol

import diffusers
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import (
    WanCausalConv3d,
    WanDecoder3d,
    WanResidualBlock,
    WanRMS_norm,
)
from torch import nn

FeatCache = list[torch.Tensor | None] | None


class PointwiseRegion(Protocol):
    """Compiled FP32 norm + SiLU region."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...


class StagingRegion(Protocol):
    """Compiled FP32 norm + SiLU + causal staging region."""

    def __call__(
        self, x: torch.Tensor, previous: torch.Tensor | None, cache_enabled: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...


def _isolate_compile(region: FunctionType, name: str) -> PointwiseRegion | StagingRegion:
    # Dynamo caches by code identity: independent regions must not share the
    # default eight-entry limit. Capture still requires all signatures warmed.
    isolated = FunctionType(
        region.__code__.replace(co_name=name),
        region.__globals__,
        name,
        region.__defaults__,
        region.__closure__,
    )
    return torch.compile(
        isolated, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
    )


def _compile_staging_region(
    norm: nn.Module,
    activation: nn.Module,
    conv: WanCausalConv3d,
    dropout: nn.Module | None,
    name: str,
) -> StagingRegion:
    def region(
        x: torch.Tensor, previous: torch.Tensor | None, cache_enabled: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = activation.forward(norm.forward(x))
        if dropout is not None:
            x = dropout.forward(x)
        next_cache = None
        if cache_enabled:
            # Explicit dense allocation prevents Inductor from exposing a sliced
            # temporary with holes between channels as the persistent cache.
            memory_format = (
                torch.contiguous_format if x.is_contiguous() else torch.channels_last_3d
            )
            next_cache = x[:, :, -2:, :, :].clone(memory_format=memory_format)
            if next_cache.shape[2] < 2 and previous is not None:
                next_cache = torch.cat(
                    [previous[:, :, -1, :, :].unsqueeze(2).to(next_cache.device), next_cache],
                    dim=2,
                )
        padding = list(conv._padding)
        # Keep causal time staging; cuDNN handles symmetric spatial zeros.
        padding[:4] = [0, 0, 0, 0]
        if previous is not None and padding[4] > 0:
            previous = previous.to(x.device)
            x = torch.cat([previous, x], dim=2)
            padding[4] -= previous.shape[2]
        return torch.nn.functional.pad(x, padding), next_cache

    return _isolate_compile(region, name)


def _check_dense_layout(
    tensor: torch.Tensor, channels_last: bool, batch_stride: int | None = None
) -> None:
    _, c, t, h, w = tensor.shape
    expected = (
        (c * t * h * w, 1, c * h * w, c * w, c)
        if channels_last
        else (c * t * h * w, t * h * w, h * w, w, 1)
    )
    if batch_stride is not None:
        expected = (batch_stride, *expected[1:])
    if tensor.stride() != expected:
        raise RuntimeError(
            f"Wan staging compiler changed native layout: "
            f"shape={tuple(tensor.shape)}, actual={tensor.stride()}, expected={expected}"
        )


def _staged_conv(
    block: WanResidualBlock,
    index: int,
    conv: WanCausalConv3d,
    x: torch.Tensor,
    feat_cache: FeatCache,
    feat_idx: list[int],
) -> torch.Tensor:
    idx = feat_idx[0] if feat_cache is not None else None
    previous = feat_cache[idx] if idx is not None else None
    padded, next_cache = block._vae_staging_regions[index](x, previous, feat_cache is not None)
    # Native norm/SiLU produces dense output; cat preserves channels-last only
    # when both operands have that layout. Check metadata without a repair copy.
    channels_last = not x.is_contiguous()
    padded_channels_last = channels_last and (
        previous is None
        or conv._padding[4] <= 0
        or previous.is_contiguous(memory_format=torch.channels_last_3d)
    )
    _check_dense_layout(padded, padded_channels_last)
    if next_cache is not None:
        cache_channels_last = channels_last
        if x.shape[2] < 2 and previous is not None:
            cache_channels_last = cache_channels_last and previous[:, :, -1].unsqueeze(
                2
            ).is_contiguous(memory_format=torch.channels_last_3d)
        # Inductor may replace the required dense cache clone with a strided
        # temporary. Materialize only that case, preserving the native cache
        # contract; account for this copy in the actual marginal benchmark.
        cache_format = (
            torch.channels_last_3d if cache_channels_last else torch.contiguous_format
        )
        if not next_cache.is_contiguous(memory_format=cache_format):
            next_cache = next_cache.contiguous(memory_format=cache_format)
        # Native clone(preserve_format) retains the sliced activation's batch
        # stride when B=1 makes that slice dense. Inductor canonicalizes this
        # unused singleton stride. Restore metadata only; storage stays owned
        # by the returned cache and no materialization/copy is introduced.
        batch_stride = None
        if channels_last and x.shape[0] == 1 and x.shape[2] > 2:
            batch_stride = x.shape[1] * x.shape[2] * x.shape[3] * x.shape[4]
            next_cache = next_cache.as_strided(
                next_cache.shape, (batch_stride, *next_cache.stride()[1:])
            )
        _check_dense_layout(next_cache, cache_channels_last, batch_stride)
    # WanCausalConv3d sets Conv3d.padding to zero in its constructor. Bypass
    # only its causal cat/pad forward: execute the identical native convolution
    # once with implicit spatial padding, without mutating convolution attributes.
    x = torch.nn.functional.conv3d(
        padded,
        conv.weight,
        conv.bias,
        conv.stride,
        (0, conv._padding[2], conv._padding[0]),
        conv.dilation,
        conv.groups,
    )
    if feat_cache is not None:
        assert idx is not None
        feat_cache[idx] = next_cache
        feat_idx[0] += 1
    return x


def _compile_region(norm: nn.Module, activation: nn.Module, name: str) -> PointwiseRegion:
    def region(x: torch.Tensor) -> torch.Tensor:
        # Inline the native methods into one pure graph; keep their FP32
        # normalize/scale/affine/SiLU arithmetic unchanged.
        return activation.forward(norm.forward(x))

    # Dynamo caches by code object, not function/module instance. Give each
    # region its own code identity so unrelated channels/layouts do not consume
    # the same eight-entry cache. Each region still reuses its warmed graphs,
    # with ordinary compiler limits and fail-on-recompile during capture.
    return _isolate_compile(region, name)


def _inference_supported(block: WanResidualBlock, x: torch.Tensor) -> bool:
    return (
        not block.training
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled(x.device.type)
        and x.dtype == torch.float32
        and x.ndim == 5
        and block.dropout.p == 0
        and all(p.dtype == torch.float32 for p in block.parameters())
    )


def _supported(block: WanResidualBlock, x: torch.Tensor) -> bool:
    return _inference_supported(block, x) and (
        x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last_3d)
    )


def _cached_conv(
    conv: WanCausalConv3d, x: torch.Tensor, feat_cache: FeatCache, feat_idx: list[int]
) -> torch.Tensor:
    # Exact cache construction/order from diffusers 0.33.1 WanResidualBlock.
    if feat_cache is None:
        return conv(x)
    idx = feat_idx[0]
    cache_x = x[:, :, -2:, :, :].clone()
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        previous = feat_cache[idx]
        assert previous is not None
        cache_x = torch.cat(
            [previous[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
        )
    x = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


def _pointwise(block: WanResidualBlock, index: int, x: torch.Tensor) -> torch.Tensor:
    # Native pointwise output uses canonical dense strides, even when a
    # resample view carries a different (irrelevant) singleton-time stride.
    _, channels, frames, height, width = x.shape
    if x.is_contiguous():
        expected = (
            channels * frames * height * width,
            frames * height * width,
            height * width,
            width,
            1,
        )
    else:
        expected = (
            channels * frames * height * width,
            1,
            channels * height * width,
            channels * width,
            channels,
        )
    y = block._vae_pointwise_regions[index](x)
    if y.stride() != expected:
        raise RuntimeError("Wan pointwise compiler changed the native dense output layout")
    return y


def _residual_forward(
    self: WanResidualBlock,
    x: torch.Tensor,
    feat_cache: FeatCache = None,
    feat_idx: list[int] | None = None,
) -> torch.Tensor:
    if feat_idx is None:
        feat_idx = [0]
    if not _supported(self, x):
        self._vae_pointwise_counts["native"] += 1
        if (
            getattr(self, "_vae_resample_tail", False)
            and _inference_supported(self, x)
            and x.shape[2] > 1
            and x.permute(0, 2, 1, 3, 4).is_contiguous()
        ):
            # Temporal resampling exposes a dense N,T,C,H,W view. Keep its
            # original first half; only fuse after the native conv restores
            # a layout already supported by the existing staging regions.
            h = self.conv_shortcut(x)
            x = self.nonlinearity(self.norm1(x))
            x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
            if _supported(self, x):
                self._vae_resample_tail_calls += 1
                x = _staged_conv(self, 1, self.conv2, x, feat_cache, feat_idx)
            else:
                x = self.dropout(self.nonlinearity(self.norm2(x)))
                x = _cached_conv(self.conv2, x, feat_cache, feat_idx)
            return x + h
        return self._vae_pointwise_native(x, feat_cache, feat_idx)
    self._vae_pointwise_counts["compiled"] += 1
    h = self.conv_shortcut(x)
    if hasattr(self, "_vae_staging_regions"):
        x = _staged_conv(self, 0, self.conv1, x, feat_cache, feat_idx)
        x = _staged_conv(self, 1, self.conv2, x, feat_cache, feat_idx)
        return x + h
    x = _pointwise(self, 0, x)
    x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
    x = _pointwise(self, 1, x)
    x = self.dropout(x)
    x = _cached_conv(self.conv2, x, feat_cache, feat_idx)
    return x + h


def install_vae_pointwise_regions(
    vae: nn.Module, *, causal_staging: bool = False, resample_tail: bool = False
) -> None:
    """Install fullgraph-compiled norm/SiLU instance methods on a Wan 0.33.1 VAE decoder without altering parameters or module names."""
    if diffusers.__version__ != "0.33.1" or type(vae.decoder) is not WanDecoder3d:
        raise ValueError("VAE pointwise regions require native diffusers 0.33.1 WanDecoder3d")
    if resample_tail and not causal_staging:
        raise ValueError("Resample tail requires causal staging")
    if getattr(vae, "_vae_pointwise_installed", False):
        if resample_tail != getattr(vae, "_vae_resample_tail_installed", False):
            raise ValueError("Cannot change resample tail mode after installation")
        if causal_staging != getattr(vae, "_vae_causal_staging_installed", False):
            raise ValueError("Cannot change VAE staging mode after installation")
        return
    blocks = [m for m in vae.decoder.modules() if type(m) is WanResidualBlock]
    for block in blocks:
        if (
            type(block.norm1) is not WanRMS_norm
            or type(block.norm2) is not WanRMS_norm
            or not block.norm1.channel_first
            or not block.norm2.channel_first
            or type(block.nonlinearity) is not nn.SiLU
            or block.nonlinearity.inplace
            or type(block.conv1) is not WanCausalConv3d
            or type(block.conv2) is not WanCausalConv3d
            or type(block.dropout) is not nn.Dropout
            or (
                causal_staging
                and any(conv.padding != (0, 0, 0) for conv in (block.conv1, block.conv2))
            )
        ):
            raise ValueError("Unsupported native Wan residual block for pointwise regions")
    for block_index, block in enumerate(blocks):
        # A plain list avoids registering a second parameter/module tree.
        regions = [
            _compile_region(norm, block.nonlinearity, f"wan_norm_silu_{block_index}_{norm_index}")
            for norm_index, norm in enumerate((block.norm1, block.norm2))
        ]
        block._vae_pointwise_regions = regions
        if causal_staging:
            block._vae_staging_regions = [
                _compile_staging_region(
                    norm,
                    block.nonlinearity,
                    conv,
                    dropout,
                    f"wan_causal_staging_{block_index}_{index}",
                )
                for index, (norm, conv, dropout) in enumerate(
                    ((block.norm1, block.conv1, None), (block.norm2, block.conv2, block.dropout))
                )
            ]
        block._vae_pointwise_native = block.forward
        block._vae_pointwise_counts = {"compiled": 0, "native": 0}
        block._vae_resample_tail = resample_tail
        block._vae_resample_tail_calls = 0
        block.forward = MethodType(_residual_forward, block)
    vae._vae_pointwise_installed = True
    vae._vae_causal_staging_installed = causal_staging
    vae._vae_resample_tail_installed = resample_tail
