"""Intervals where a sampled signal is above a threshold."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def intervals_above(
    t_ns: NDArray[np.int64], values: NDArray[np.float64], threshold: float
) -> list[tuple[int, int]]:
    """Runs of consecutive samples above ``threshold``.

    Args:
        t_ns: Sample times, run nanoseconds, in order.
        values: Sample values, in the unit of ``threshold``.
        threshold: Level a sample must exceed.

    Returns:
        ``(first_ns, last_ns)`` of each run: the times of its first and last
        sample above the threshold.
    """
    above = np.asarray(values > threshold, dtype=np.int8)
    edges = np.diff(np.concatenate(([0], above, [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1
    return [(int(t_ns[a]), int(t_ns[b])) for a, b in zip(starts, stops, strict=True)]
