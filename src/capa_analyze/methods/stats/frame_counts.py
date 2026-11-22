"""Raw-count statistics of a region, frame by frame.

Mean and standard deviation follow the production frame pass
(``pass1_capture.py``): ``np.mean`` and ``np.std`` (population, ``ddof=0``) of
the uint16 counts inside the mask, in float64. Counts are uncalibrated.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def region_stats(
    frames: NDArray[np.uint16], mask: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Mean, standard deviation and pixel count of each frame inside a mask.

    Args:
        frames: Stack of raw frames, ``(n, height, width)``, counts.
        mask: Region, ``(height, width)``.

    Returns:
        Mean (counts) and standard deviation (counts) per frame, and the number
        of pixels in the region. With an empty mask, mean and deviation are NaN.
    """
    if frames.ndim != 3 or frames.shape[1:] != mask.shape:
        raise ValueError(f"frames {frames.shape} do not match mask {mask.shape}")
    pixels = int(np.count_nonzero(mask))
    if pixels == 0:
        nan = np.full(frames.shape[0], np.nan)
        return nan, nan.copy(), 0
    values = frames[:, mask].astype(np.float64)
    return values.mean(axis=1), values.std(axis=1), pixels


def masked_stats(frame: NDArray[np.floating], mask: NDArray[np.bool_]) -> tuple[float, float, int]:
    """Mean, population standard deviation and count of a frame's pixels in a mask.

    The arithmetic is in the frame's own dtype: with float32 counts this is
    production's frame pass (``np.mean`` and ``np.std`` of a float32 array,
    pairwise summation in float32). An empty mask gives NaN, NaN and 0.
    """
    px = frame[mask]
    if px.size == 0:
        return float("nan"), float("nan"), 0
    return float(np.mean(px)), float(np.std(px)), int(px.size)
