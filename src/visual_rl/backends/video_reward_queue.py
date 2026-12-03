"""Incremental decode/encode/reward submission, preserving candidate order."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from visual_rl.config import Experiment
from visual_rl.evaluation.video import submit_decoded_video, submit_video
from visual_rl.models.wan_decode import CudaGraphChunkDecode
from visual_rl.rewards.scalar import ScoreResult, weighted_score
from visual_rl.training.pond.family import Components


class CandidateVideoScoring:
    def __init__(
        self,
        c: Experiment,
        parts: Components,
        device: torch.device,
        *,
        chunk_decoder: CudaGraphChunkDecode | None = None,
    ) -> None:
        self.c, self.parts, self.device = c, parts, device
        self.chunk_decoder = chunk_decoder
        self.on_chunk = self._decode_chunk if chunk_decoder is not None else None
        self.temp = TemporaryDirectory(prefix="train-media-")
        self.directory = Path(self.temp.name)
        self.encoder = ThreadPoolExecutor(max_workers=4)
        self.dispatch = ThreadPoolExecutor(max_workers=1)
        self.pending: list[Future[ScoreResult]] = []
        parts.adapter.vae.to(device).eval()

    def _decode_chunk(self, clean: torch.Tensor, start: int) -> None:
        assert self.chunk_decoder is not None
        self.chunk_decoder(self.parts.adapter.to_vae_latents(clean), start)

    def submit(
        self,
        endpoints: torch.Tensor,
        prompts: Sequence[str],
        metadata: Sequence[dict[str, object]],
    ) -> None:
        # VideoReward scores prompts alone; metadata is part of the scoring interface.
        decoded = self.chunk_decoder.finish() if self.chunk_decoder is not None else None
        for index, (endpoint, prompt) in enumerate(zip(endpoints, prompts)):
            path = self.directory / f"{len(self.pending):06d}.mp4"
            if decoded is None:
                encoded = submit_video(
                    self.c,
                    self.parts,
                    endpoint,
                    path,
                    self.device,
                    self.encoder,
                    evaluation=False,
                    offload=False,
                )
            else:
                encoded = submit_decoded_video(
                    self.c, decoded[index : index + 1], path, self.device, self.encoder
                )
            self.pending.append(self.dispatch.submit(self._score, encoded, prompt))

    def _score(self, encoded: Future[Path], prompt: str) -> ScoreResult:
        return self.parts.scorer.submit([encoded.result()], [prompt]).result()

    def result(self) -> ScoreResult:
        results = [future.result() for future in self.pending]
        first = results[0]
        return weighted_score(
            {key: torch.cat([r.raw[key] for r in results]) for key in first.raw},
            first.weights,
            space=first.space,
            normalization=first.normalization,
        )

    def __enter__(self) -> CandidateVideoScoring:
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            self.dispatch.shutdown(wait=True, cancel_futures=True)
            self.encoder.shutdown(wait=True, cancel_futures=True)
        finally:
            self.temp.cleanup()
