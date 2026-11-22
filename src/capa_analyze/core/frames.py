"""Physical frames and the frames that have a clock row.

A camera file can hold more frames than its frame clock has rows (RO-70: 95 155
against 95 154). Both kinds are kept: every physical frame is in the index, and
only frames with a clock row have a run time and are analysed.

A clock gap is any step between consecutive timed frames longer than
:data:`CLOCK_GAP_NS`. It is called a shutter recalibration only when the
camera's own frame counter jumps across it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

NO_CLOCK = -1
"""``clock_row`` value of a physical frame without a clock row."""

CLOCK_GAP_NS = 200_000_000
"""Steps between timed frames longer than this are reported as clock gaps."""


def _frozen_int64(a: NDArray[np.integer]) -> NDArray[np.int64]:
    out = np.array(a, dtype=np.int64, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True)
class ClockGap:
    """A long step in the frame clock.

    Attributes:
        before_frame: Physical index of the last timed frame before the gap.
        after_frame: Physical index of the first timed frame after the gap.
        start_ns: Run time of ``before_frame``.
        end_ns: Run time of ``after_frame``.
        counter_jump: Step of the camera's frame counter across the gap, or
            None when the file has no counter.
    """

    before_frame: int
    after_frame: int
    start_ns: int
    end_ns: int
    counter_jump: int | None

    @property
    def duration_ns(self) -> int:
        """Length of the gap."""
        return self.end_ns - self.start_ns

    @property
    def is_shutter(self) -> bool:
        """True when the camera skipped frames across the gap."""
        return self.counter_jump is not None and self.counter_jump > 1

    @property
    def label(self) -> str:
        """``"shutter recalibration"`` or ``"clock gap"``."""
        return "shutter recalibration" if self.is_shutter else "clock gap"


@dataclass(frozen=True, eq=False)
class FrameIndex:
    """Where each physical frame is and when it was taken.

    Attributes:
        offsets: Byte offset of each physical frame's record in its file.
        clock_row: Row of the frame clock for each physical frame, or
            :data:`NO_CLOCK`.
        t_ns: Run time of each physical frame; meaningful only where
            ``clock_row`` is not :data:`NO_CLOCK` (0 elsewhere).
        counter: The camera's own frame counter for each physical frame, or
            None when the file has none.
        counter_modulus: The value at which the counter wraps to 0, or None.
    """

    offsets: NDArray[np.int64]
    clock_row: NDArray[np.int64]
    t_ns: NDArray[np.int64]
    counter: NDArray[np.int64] | None = None
    counter_modulus: int | None = None

    def __post_init__(self) -> None:
        n = np.asarray(self.offsets).shape[0]
        for name in ("offsets", "clock_row", "t_ns"):
            a = np.asarray(getattr(self, name))
            if a.shape != (n,):
                raise ValueError(f"FrameIndex.{name} must have one entry per physical frame")
            object.__setattr__(self, name, _frozen_int64(a))
        if self.counter is not None:
            c = np.asarray(self.counter)
            if c.shape != (n,):
                raise ValueError("FrameIndex.counter must have one entry per physical frame")
            object.__setattr__(self, "counter", _frozen_int64(c))
        timed = self.timed
        if timed.size > 1 and bool(np.any(np.diff(self.t_ns[timed]) < 0)):
            raise ValueError("frame clock times must not go backwards")

    @property
    def n_physical(self) -> int:
        """Number of frames in the file."""
        return int(self.offsets.shape[0])

    @property
    def has_clock(self) -> NDArray[np.bool_]:
        """True for each physical frame that has a clock row."""
        return np.asarray(self.clock_row != NO_CLOCK, dtype=np.bool_)

    @property
    def timed(self) -> NDArray[np.int64]:
        """Physical indices of the frames that have a clock row, in order."""
        return np.flatnonzero(self.clock_row != NO_CLOCK).astype(np.int64)

    @property
    def n_timed(self) -> int:
        """Number of frames with a clock row."""
        return int(np.count_nonzero(self.clock_row != NO_CLOCK))

    @property
    def untimed(self) -> NDArray[np.int64]:
        """Physical indices of the frames without a clock row."""
        return np.flatnonzero(self.clock_row == NO_CLOCK).astype(np.int64)

    def time_of(self, frame: int) -> int | None:
        """Run time of a physical frame, or None when it has no clock row."""
        if self.clock_row[frame] == NO_CLOCK:
            return None
        return int(self.t_ns[frame])

    def nearest(self, t_ns: int) -> int:
        """Physical index of the timed frame nearest to ``t_ns``.

        Raises:
            ValueError: No frame has a clock row.
        """
        timed = self.timed
        if timed.size == 0:
            raise ValueError("no frame has a clock row")
        times = self.t_ns[timed]
        k = int(np.searchsorted(times, t_ns))
        if k == 0:
            return int(timed[0])
        if k >= times.size:
            return int(timed[-1])
        before, after = times[k - 1], times[k]
        return int(timed[k - 1] if t_ns - before <= after - t_ns else timed[k])

    def gaps(self, min_ns: int = CLOCK_GAP_NS) -> tuple[ClockGap, ...]:
        """Steps between consecutive timed frames longer than ``min_ns``."""
        timed = self.timed
        if timed.size < 2:
            return ()
        steps = np.diff(self.t_ns[timed])
        out = []
        for k in np.flatnonzero(steps > min_ns):
            a, b = int(timed[k]), int(timed[k + 1])
            jump: int | None = None
            if self.counter is not None:
                jump = int(self.counter[b] - self.counter[a])
                if self.counter_modulus:
                    jump %= self.counter_modulus
            out.append(ClockGap(a, b, int(self.t_ns[a]), int(self.t_ns[b]), jump))
        return tuple(out)
