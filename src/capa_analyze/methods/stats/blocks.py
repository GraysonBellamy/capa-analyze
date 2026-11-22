"""Mean, scatter and drift of a slowly varying reading, with the scatter of block means.

Production: capa-tools ``examples/calibrate_blackbody_bundles.py`` (``_tc_stats``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class BlockStats:
    """Statistics of a reading over a recording.

    Attributes:
        mean: Mean of the finite samples.
        std: Their standard deviation (population).
        slope_per_min: Least-squares drift, per minute.
        block_std: Standard deviation of the means of consecutive whole blocks
            (0 with one block). Samples after the last whole block are left out.
        n: Finite samples.
    """

    mean: float
    std: float
    slope_per_min: float
    block_std: float
    n: int


def block_stats(
    t_s: NDArray[np.floating], values: NDArray[np.floating], block_s: float
) -> BlockStats:
    """Statistics of ``values`` against ``t_s`` (seconds), blocks of ``block_s`` from the first sample.

    Fewer than 3 finite samples give NaN statistics.
    """
    ok = np.isfinite(values)
    t, a = np.asarray(t_s, dtype=np.float64)[ok], np.asarray(values, dtype=np.float64)[ok]
    if a.size < 3:
        nan = float("nan")
        return BlockStats(nan, nan, nan, nan, int(a.size))
    slope = float(np.polyfit(t, a, 1)[0] * 60.0)
    nb = max(int((t[-1] - t[0]) // block_s), 1)
    blocks = [a[(t >= t[0] + block_s * i) & (t < t[0] + block_s * (i + 1))] for i in range(nb)]
    bm = np.array([b.mean() for b in blocks if b.size])
    return BlockStats(
        mean=float(a.mean()),
        std=float(a.std()),
        slope_per_min=slope,
        block_std=float(bm.std()) if bm.size > 1 else 0.0,
        n=int(a.size),
    )


__all__ = ["BlockStats", "block_stats"]
