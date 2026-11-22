"""The event log of a run.

Each event keeps both of its time fields: ``t_mono_ns`` (run clock, the join
key) and ``t_utc`` (wall clock, for people). On a sound record the two agree to
a few milliseconds. Events logged before the run started can sit on another
clock origin (243.5 s away on RO-70); the log flags every event whose two
fields disagree by more than :data:`EVENT_CLOCK_TOLERANCE_NS`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any

from capa_analyze.core.time import RunClock

EVENT_CLOCK_TOLERANCE_NS = 1_000_000_000
"""Largest accepted difference between an event's two time fields.

On RO-70 the fields of in-run events drift apart by up to 8 ms over 53 min.
The pre-run events differ by 243.5 s. One second separates the two cleanly.
"""


@dataclass(frozen=True, slots=True)
class Event:
    """One row of the event log.

    Attributes:
        id: Row id in the log; breaks ties between equal times.
        t_mono_ns: Run time.
        t_utc: Wall time as recorded, time-zone aware.
        kind: Event kind, such as ``"method.step.entered"``.
        severity: As recorded (``"info"``, ``"warning"``, ...).
        source: Who logged it, such as ``"method_executor"``.
        message: Text for people.
        metadata: Decoded ``metadata_json`` (empty when there was none).
    """

    id: int
    t_mono_ns: int
    t_utc: datetime
    kind: str
    severity: str
    source: str
    message: str
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


class EventLog:
    """The events of one run with their clock check.

    Args:
        events: Events in any order; they are kept in ``(t_mono_ns, id)`` order.
        clock: The run clock, used to compare the two time fields.
        tolerance_ns: Largest accepted difference between the fields.
    """

    def __init__(
        self,
        events: Iterable[Event],
        clock: RunClock,
        tolerance_ns: int = EVENT_CLOCK_TOLERANCE_NS,
    ) -> None:
        self._events = tuple(sorted(events, key=lambda e: (e.t_mono_ns, e.id)))
        self.clock = clock
        self.tolerance_ns = tolerance_ns

    def __iter__(self) -> Iterator[Event]:
        return iter(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def clock_offset_ns(self, event: Event) -> int:
        """``t_utc`` minus the wall time implied by ``t_mono_ns`` (µs resolution)."""
        return self.clock.from_utc(event.t_utc) - event.t_mono_ns

    def clock_mismatch(self, event: Event) -> bool:
        """True when the event's two time fields disagree beyond the tolerance."""
        return abs(self.clock_offset_ns(event)) > self.tolerance_ns

    @property
    def mismatched(self) -> tuple[Event, ...]:
        """Events whose two time fields disagree beyond the tolerance."""
        return tuple(e for e in self._events if self.clock_mismatch(e))

    def of_kind(self, *kinds: str) -> tuple[Event, ...]:
        """Events of the given kinds."""
        return tuple(e for e in self._events if e.kind in kinds)

    @property
    def method_steps(self) -> tuple[Event, ...]:
        """``method.step.*`` events."""
        return tuple(e for e in self._events if e.kind.startswith("method.step."))

    @property
    def prompts(self) -> tuple[Event, ...]:
        """``method.prompt.*`` events."""
        return tuple(e for e in self._events if e.kind.startswith("method.prompt."))
