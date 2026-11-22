"""Balance spikes: isolated samples far from their neighbours.

The balance records isolated single samples about 344 g above their
neighbours (14 on RO-70) with no status flag. The production rule
(``capa_bundle.mass_raw`` in the research repo) drops every sample more than
5 g from the running median over 51 samples. This is that rule, computed the
same way (a centred Polars rolling median that shrinks at the ends), so the
same samples are dropped.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

WINDOW_SAMPLES = 51
"""Running-median window, samples (about 1 s at the balance's 50 Hz)."""

THRESHOLD_G = 5.0
"""Largest accepted distance from the running median, grams."""


def spike_mask(
    values: NDArray[np.float64],
    window: int = WINDOW_SAMPLES,
    threshold: float = THRESHOLD_G,
) -> NDArray[np.bool_]:
    """True for each sample further than ``threshold`` from the running median.

    Args:
        values: Samples in time order, in any unit (the balance records grams).
        window: Running-median window, samples, centred on each sample.
        threshold: Largest accepted distance, in the unit of ``values``.

    Returns:
        Boolean array, True for a spike. NaN samples are not spikes.
    """
    if values.size == 0:
        return np.zeros(0, dtype=np.bool_)
    median = (
        pl.Series(values, dtype=pl.Float64)
        .rolling_median(window, center=True, min_samples=1)
        .to_numpy()
    )
    with np.errstate(invalid="ignore"):
        return np.asarray(np.abs(values - median) > threshold, dtype=np.bool_)
