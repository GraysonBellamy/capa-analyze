"""Processing stages: plain functions in a fixed order.

The stage here is **region counts**: mean, standard deviation and
pixel count of the raw counts inside the region of interest, for every frame
that has a clock row. Frames without a clock row are left out.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.ir.sources import FrameSource
from capa_analyze.methods.roi.ellipse import ellipse_mask
from capa_analyze.methods.stats.frame_counts import region_stats

REGION_COUNTS_COLUMNS = ("frame", "t_ns", "mean_counts", "sd_counts", "pixels")
"""Columns of the region-counts table.

``frame`` is the physical frame, ``t_ns`` its run time, ``mean_counts`` and
``sd_counts`` the raw counts inside the region (uncalibrated; population
standard deviation), ``pixels`` the number of pixels in the region.
"""

Progress = Callable[[int, int], None]


def region_counts(
    source: FrameSource,
    roi: EllipseRoi,
    *,
    frames: NDArray[np.int64] | None = None,
    block: int = 64,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> pl.DataFrame:
    """Region statistics for every timed frame.

    Args:
        source: The IR frames.
        roi: The region, in source pixels.
        frames: Physical frames to use; by default every frame with a clock row.
        block: Frames read at a time.
        progress: Called with frames done and frames total.
        cancelled: Polled between blocks.

    Raises:
        CapaAnalyzeError: The region covers no pixel of the image.
        JobCancelledError: ``cancelled`` returned True.
    """
    mask = ellipse_mask(source.shape, roi)
    if not mask.any():
        raise CapaAnalyzeError("The region of interest covers no pixel of the image. Redraw it.")
    use = source.index.timed if frames is None else np.asarray(frames, dtype=np.int64)
    total = int(use.size)
    means = np.empty(total)
    sds = np.empty(total)
    pixels = 0
    done = 0
    for stack in source.blocks(use, block):
        m, s, pixels = region_stats(stack, mask)
        means[done : done + len(m)] = m
        sds[done : done + len(m)] = s
        done += len(m)
        if progress is not None:
            progress(done, total)
        if cancelled is not None and cancelled():
            raise JobCancelledError("region counts cancelled")
    return pl.DataFrame(
        {
            "frame": use,
            "t_ns": source.index.t_ns[use],
            "mean_counts": means,
            "sd_counts": sds,
            "pixels": np.full(total, pixels, dtype=np.int64),
        }
    )
