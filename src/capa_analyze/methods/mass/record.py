"""The exposure record: balance samples inside the window, one per microsecond.

Production kept the samples strictly inside the window, stamped to the
microsecond, and averaged samples that share a stamp. Exposure time zero is
the first of them, so every product of a run starts at the first balance
sample after the window start (up to one balance period, 20 ms, after it).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray


def exposure_samples(
    t_us: NDArray[np.int64], grams: NDArray[np.float64], start_us: int, end_us: int
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Samples strictly inside ``(start_us, end_us)``, one per microsecond, in time order.

    Args:
        t_us: Sample times, integer microseconds (any fixed origin).
        grams: Readings, g (already despiked).
        start_us: Window start, microseconds.
        end_us: Window end, microseconds.

    Returns:
        ``(t_us, grams)``; samples sharing a microsecond are averaged.
    """
    t = np.asarray(t_us, dtype=np.int64)
    inside = (t > start_us) & (t < end_us)
    frame = (
        pl.DataFrame({"t": t[inside], "g": np.asarray(grams, dtype=np.float64)[inside]})
        .group_by("t")
        .agg(pl.col("g").mean())
        .sort("t")
    )
    return frame["t"].to_numpy().astype(np.int64), frame["g"].to_numpy().astype(np.float64)


def microseconds(t_ns: NDArray[np.int64]) -> NDArray[np.int64]:
    """Run nanoseconds truncated to microseconds, as production stamped them."""
    return np.asarray(t_ns, dtype=np.int64) // 1000
