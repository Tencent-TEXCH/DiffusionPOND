"""Process-local liveness guard for globally inactive DiffusionART rollouts."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class NoSignalRolloutLimit(RuntimeError):
    """The operational budget for consecutive inactive rollouts was exhausted."""


class NoSignalGuard:
    def __init__(self, maximum: int | None = None) -> None:
        self.maximum = maximum
        self.consecutive = 0

    def skipped(self, *, warn: bool = True) -> None:
        """Call on every rank after the existing global skip decision/publication."""
        self.consecutive += 1
        if self.maximum is not None and self.consecutive >= self.maximum:
            raise NoSignalRolloutLimit(
                "DiffusionART stopped after "
                f"{self.consecutive} consecutive no-signal rollouts: "
                "runtime.max_consecutive_no_signal_rollouts="
                f"{self.maximum} exhausted; skipped rollouts applied no optimizer/EMA updates"
            )
        # Exponential spacing bounds warning volume without another runtime knob.
        if warn and self.consecutive & (self.consecutive - 1) == 0:
            logger.warning(
                f"DiffusionART made no optimizer progress for {self.consecutive} consecutive "
                "no-signal rollouts; skipped rollouts applied no optimizer/EMA updates "
                f"(runtime.max_consecutive_no_signal_rollouts={self.maximum})"
            )

    def updated(self) -> None:
        """Reset only after a useful rollout has actually applied an update."""
        self.consecutive = 0
