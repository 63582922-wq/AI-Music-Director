"""Deterministic physical-time boundaries for registered audio Takes."""

from __future__ import annotations

from dataclasses import dataclass

from .models import GenerationTake


class AudioTimelineError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AudioTimeline:
    take_id: str
    duration_ms: int

    @classmethod
    def from_take(cls, take: GenerationTake) -> "AudioTimeline":
        if take.duration_seconds is None or take.duration_seconds <= 0:
            raise AudioTimelineError("take duration must be physically measured before annotation")
        return cls(take_id=take.id, duration_ms=round(take.duration_seconds * 1000))

    def contains(self, *, start_ms: int, end_ms: int) -> bool:
        return 0 <= start_ms < end_ms <= self.duration_ms
