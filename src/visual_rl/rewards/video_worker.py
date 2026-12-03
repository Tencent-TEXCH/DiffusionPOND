"""One persistent VideoReward process per GPU, isolated from Wan SDPA contexts."""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import signal
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import torch

from visual_rl.config import Experiment
from visual_rl.models import hunyuan_assets
from visual_rl.rewards.scalar import FixedNormalization, ScoreResult, weighted_score
from visual_rl.rewards.video_reward import VideoReward

_SCORER: VideoReward | None = None


def _isolate_device(device: torch.device) -> torch.device:
    index = device.index if device.index is not None else 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index].strip() if visible else str(index)
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK",
                "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID"):
        os.environ.pop(key, None)
    return torch.device("cuda", 0)


def _initialize(config: Experiment, device: torch.device, parent_pid: int) -> None:
    global _SCORER
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    if os.getppid() != parent_pid:
        raise RuntimeError("reward owner exited during startup")
    device = _isolate_device(device)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = config.model.options["allow_tf32"]
    _SCORER = hunyuan_assets.load_reward(config).to(device).eval()


def _metadata() -> tuple[dict[str, float], str, dict[str, FixedNormalization]]:
    assert _SCORER is not None
    return dict(_SCORER.weights), _SCORER.space, dict(_SCORER.normalization)


def _score(paths: Sequence[str], prompts: Sequence[str]) -> dict[str, list[float]]:
    assert _SCORER is not None
    result = _SCORER.score_paths(paths, prompts)
    return {key: value.tolist() for key, value in result.raw.items()}


class _Result:
    def __init__(self, future: Future[dict[str, list[float]]], owner: VideoRewardWorker) -> None:
        self.future, self.owner = future, owner

    def result(self) -> ScoreResult:
        raw = self.future.result(timeout=600)
        return weighted_score({key: torch.tensor(value, dtype=torch.float32) for key, value in raw.items()},
                              self.owner.weights, space=self.owner.space, normalization=self.owner.normalization)


class VideoRewardWorker:
    def __init__(self, config: Experiment, device: str | torch.device) -> None:
        self.device = torch.device(device)
        self.pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize, initargs=(config, self.device, os.getpid()))
        try:
            self.weights, self.space, self.normalization = self.pool.submit(_metadata).result(timeout=600)
        except BaseException:
            self.close()
            raise

    def to(self, device: str | torch.device) -> VideoRewardWorker:
        if torch.device(device) != self.device:
            raise ValueError("reward worker stays on its assigned GPU")
        return self

    def eval(self) -> VideoRewardWorker:
        return self

    def modules(self) -> Iterator[VideoRewardWorker]:
        return iter((self,))

    def submit(self, paths: Sequence[str | Path], prompts: Sequence[str]) -> _Result:
        return _Result(self.pool.submit(_score, [str(path) for path in paths], list(prompts)), self)

    def score_paths(self, paths: Sequence[str | Path], prompts: Sequence[str]) -> ScoreResult:
        return self.submit(paths, prompts).result()

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
