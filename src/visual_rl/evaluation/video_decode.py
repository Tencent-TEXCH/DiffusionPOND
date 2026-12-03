"""Bounded CUDA-stream VAE decoding, independent of the next sampling batch."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Protocol

import torch

from visual_rl.evaluation.video import AsyncVideoBytes


class LatentDecodeFn(Protocol):
    def __call__(self, raw: torch.Tensor) -> torch.Tensor: ...


class VideoDecoder:
    """Decode denormalized BCTHW latents asynchronously on a side stream, returning independently owned video packets."""

    def __init__(
        self,
        decode: LatentDecodeFn,
        *,
        geometry: Sequence[int],
        asynchronous: bool = True,
        max_pending: int = 2,
    ) -> None:
        self.decode = decode
        self.geometry = tuple(geometry)
        self.asynchronous = asynchronous
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self.max_pending = max_pending
        self.stream: torch.cuda.Stream | None = None
        self.pending: deque[torch.cuda.Event] = deque()
        self.key: tuple[tuple[int, ...], torch.dtype, torch.device] | None = None

    @torch.no_grad()
    def warmup(self, raw: torch.Tensor) -> None:
        if raw.device.type != "cuda" or raw.ndim != 5 or len(raw) < 1:
            raise ValueError("CUDA BCTHW raw latents required")
        key = (tuple(raw.shape), raw.dtype, raw.device)
        if self.key == key:
            return
        self.close()
        # CUDA graph capture must finish before independent sampling is launched.
        torch.cuda.synchronize(raw.device)
        if self.asynchronous and self.stream is None:
            self.stream = torch.cuda.Stream(device=raw.device)
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            self.decode(raw)
        if self.stream is not None:
            self.stream.synchronize()
        else:
            torch.cuda.current_stream(raw.device).synchronize()
        self.key = key

    @torch.no_grad()
    def __call__(self, raw: torch.Tensor) -> list[AsyncVideoBytes]:
        self.warmup(raw)
        while self.pending and self.pending[0].query():
            self.pending.popleft()
        if len(self.pending) >= self.max_pending:
            self.pending.popleft().synchronize()
        producer = torch.cuda.current_stream(raw.device)
        if self.stream is not None:
            self.stream.wait_stream(producer)
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            decoded = self.decode(raw).clamp(-1, 1)
            if tuple(decoded.shape) != (len(raw), 3, *self.geometry):
                raise ValueError("VAE output differs from configured video geometry")
            packets = [AsyncVideoBytes(frames.permute(1, 0, 2, 3).float()) for frames in decoded]
            ready = torch.cuda.Event()
            ready.record()
            if self.stream is not None:
                raw.record_stream(self.stream)
        self.pending.append(ready)
        return packets

    def close(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()
        else:
            for event in self.pending:
                event.synchronize()
        self.pending.clear()
