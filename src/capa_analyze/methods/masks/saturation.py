"""Pixels at the camera's raw range limits."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def saturated(counts: NDArray[np.integer], raw_min: int, raw_max: int) -> NDArray[np.bool_]:
    """True where counts sit at or beyond the header's raw limits."""
    c = np.asarray(counts)
    return np.asarray((c <= raw_min) | (c >= raw_max), dtype=np.bool_)


__all__ = ["saturated"]
