"""Interface placeholder for unknown-onset streaming replay.

The campaign scorer did not implement online replay. This interface deliberately
does not emit alarms or metrics; it must be implemented and preregistered before
any future evaluation that claims unknown-onset detection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class MetricFrame:
    timestamp: float
    values: dict[str, float]


@dataclass(frozen=True)
class OnlineAlarm:
    timestamp: float
    probability: float


class UnknownOnsetReplay(Protocol):
    def observe(self, frame: MetricFrame) -> OnlineAlarm | None:
        """Consume one frame without access to fault onset."""
        ...


class SlidingReplay:
    """TODO: implement preregistered rolling-baseline T1 replay.

    No detection result is produced by this placeholder. Do not use it to score
    existing pilot data or present it as an implemented detector.
    """

    def observe(self, frame: MetricFrame) -> OnlineAlarm | None:
        raise NotImplementedError("unknown-onset replay is an unimplemented interface")
