"""One pass over the frames: raw-signal statistics of the region per frame.

For each frame: the mean and standard deviation of the raw counts over the
region, and how many of the region's pixels sit at the camera's raw limits
(counted, never removed). Statistics are in float32 by default, as in
production's frame pass (``pass1_capture.py``); ``precision = "float64"`` is
a named option.

Pure arrays in, arrays out: the frame source is read by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.masks.saturation import saturated
from capa_analyze.methods.stats.frame_counts import masked_stats

Precision = Literal["float32", "float64"]

COLUMNS = ("mean_roi", "sd_roi", "saturated")
"""Per-frame columns :func:`frame_stats` fills."""


@dataclass(frozen=True, eq=False)
class PassContext:
    """Everything a frame needs that does not change between frames.

    Attributes:
        roi_mask: The region.
        precision: Arithmetic of the statistics.
        raw_limits: Raw count limits for the saturation count, or None.
    """

    roi_mask: NDArray[np.bool_]
    precision: Precision = "float32"
    raw_limits: tuple[int, int] | None = None


def frame_stats(stack: NDArray[np.generic], ctx: PassContext) -> dict[str, NDArray[np.generic]]:
    """Statistics of each frame of a stack ``(n, h, w)``.

    Returns:
        ``{column: array of n}`` for every name in :data:`COLUMNS`.
    """
    n = stack.shape[0]
    out: dict[str, NDArray[np.generic]] = {
        "mean_roi": np.full(n, np.nan),
        "sd_roi": np.full(n, np.nan),
        "saturated": np.zeros(n, dtype=np.int64),
    }
    dtype = np.float32 if ctx.precision == "float32" else np.float64
    roi = ctx.roi_mask
    for i in range(n):
        counts = stack[i]
        raw = np.asarray(counts, dtype=dtype)
        out["mean_roi"][i], out["sd_roi"][i], _ = masked_stats(raw, roi)
        if ctx.raw_limits is not None:
            lo, hi = ctx.raw_limits
            out["saturated"][i] = int(np.count_nonzero(saturated(np.asarray(counts)[roi], lo, hi)))
    return out


__all__ = [
    "COLUMNS",
    "PassContext",
    "Precision",
    "frame_stats",
]
