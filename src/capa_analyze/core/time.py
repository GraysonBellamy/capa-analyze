"""The run clock.

Every time in a bundle data stream is ``t_mono_ns``: int64 nanoseconds since
the run started. Wall time is ``started_utc + t_mono_ns``. Nothing subtracts
``started_mono_ns_anchor``; that value only says where the run started on the
recording PC's own monotonic clock.

Two origins are named: run start (always known) and exposure start (known once
the exposure window has been found).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

NS_PER_S = 1_000_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _utc_ns(when: datetime) -> int:
    """Integer nanoseconds since the Unix epoch, without passing through a float."""
    if when.tzinfo is None:
        raise ValueError(f"{when.isoformat()} has no time zone; give a UTC time")
    return (when - _EPOCH) // timedelta(microseconds=1) * 1000


@dataclass(frozen=True, slots=True)
class RunClock:
    """Converts between run nanoseconds, run seconds, exposure seconds and UTC.

    Attributes:
        started_utc: Wall time of ``t_mono_ns == 0``, time-zone aware.
        exposure_origin_ns: Run time at which exposure started, or None when
            it has not been determined.
    """

    started_utc: datetime
    exposure_origin_ns: int | None = None

    def __post_init__(self) -> None:
        if self.started_utc.tzinfo is None:
            raise ValueError("started_utc must carry a time zone")
        object.__setattr__(self, "started_utc", self.started_utc.astimezone(UTC))

    @property
    def started_utc_ns(self) -> int:
        """Run start as integer nanoseconds since the Unix epoch."""
        return _utc_ns(self.started_utc)

    @overload
    def seconds(self, t_ns: int) -> float: ...
    @overload
    def seconds(self, t_ns: NDArray[np.int64]) -> NDArray[np.float64]: ...
    def seconds(self, t_ns: int | NDArray[np.int64]) -> float | NDArray[np.float64]:
        """Run seconds for run nanoseconds."""
        if isinstance(t_ns, (int, np.integer)):
            return int(t_ns) / NS_PER_S
        return np.asarray(t_ns, dtype=np.int64) / NS_PER_S

    @overload
    def ns(self, seconds: float) -> int: ...
    @overload
    def ns(self, seconds: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def ns(self, seconds: float | NDArray[np.float64]) -> int | NDArray[np.int64]:
        """Run nanoseconds for run seconds, rounded to the nearest nanosecond."""
        if isinstance(seconds, (int, float, np.floating, np.integer)):
            return round(float(seconds) * NS_PER_S)
        return np.rint(np.asarray(seconds, dtype=np.float64) * NS_PER_S).astype(np.int64)

    def exposure_seconds(self, t_ns: ArrayLike) -> NDArray[np.float64]:
        """Seconds from exposure start.

        Raises:
            ValueError: The exposure origin is not known.
        """
        if self.exposure_origin_ns is None:
            raise ValueError("the exposure start of this run has not been determined")
        return (np.asarray(t_ns, dtype=np.int64) - self.exposure_origin_ns) / NS_PER_S

    def with_exposure_origin(self, t_ns: int) -> RunClock:
        """A copy of this clock with the exposure origin set."""
        return replace(self, exposure_origin_ns=int(t_ns))

    def to_utc(self, t_ns: int) -> datetime:
        """Wall time (UTC, microsecond resolution) of one run time."""
        return self.started_utc + timedelta(microseconds=int(t_ns) // 1000)

    def to_utc_array(self, t_ns: ArrayLike) -> NDArray[np.datetime64]:
        """Wall times as ``datetime64[ns]`` in UTC (no time zone attached)."""
        start = np.datetime64(self.started_utc_ns, "ns")
        return np.asarray(
            start + np.asarray(t_ns, dtype=np.int64).astype("timedelta64[ns]"),
            dtype="datetime64[ns]",
        )

    def from_utc(self, when: datetime) -> int:
        """Run nanoseconds of a wall time."""
        return _utc_ns(when) - self.started_utc_ns
