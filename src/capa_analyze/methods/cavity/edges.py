"""The holder's circles, from which each run takes its own image scale.

On an image of the warm cavity minus the cold one, the holder's outer edge and
its bore's visible corner are each the steepest fall in signal along rays from
the centre, in the mirror's clean sectors. A circle through each set of points
gives its centre and radius.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from capa_analyze.methods.cavity.image_model import Array

RAY_INSET_DEG = 2.0
"""The rays keep this far inside each end of a clean sector, deg."""
RAY_STEP_DEG = 1.0
"""Spacing of the rays, deg."""
STEP_PX = 0.05
"""Spacing of the samples along each ray, px."""
OUTLIER_SIGMAS = 3.5
"""Points further than this many robust deviations from the circle are dropped."""
OUTLIER_FLOOR_PX = 0.15
"""...but never those within this distance of it."""


def side_azimuths(sectors: Sequence[tuple[float, float]]) -> Array:
    """The rays' azimuths, deg: every :data:`RAY_STEP_DEG` inside each sector
    ``(start, end)``, :data:`RAY_INSET_DEG` from either end; ``start > end``
    wraps through 0."""
    out = []
    for lo, hi in sectors:
        end = hi + 360.0 if lo > hi else hi
        out.append(np.arange(lo + RAY_INSET_DEG, end - RAY_INSET_DEG + 1e-9, RAY_STEP_DEG))
    return np.asarray(np.concatenate(out) % 360.0 if out else np.zeros(0), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Circle:
    """A fitted circle.

    Attributes:
        cx, cy: Centre, px.
        radius: Radius, px.
        rms: Scatter of the points kept about it, px.
        n: Points kept.
        points: Every edge point ``(n, 2)``, x and y, px.
    """

    cx: float
    cy: float
    radius: float
    rms: float
    n: int
    points: Array


def holder_circle(
    image: Array,
    start: tuple[float, float],
    radii: tuple[float, float],
    azimuths_deg: Sequence[float] | Array,
    *,
    sign: int = -1,
) -> Circle:
    """The circle through the steepest fall (``sign`` −1) or rise (+1) along rays.

    Args:
        image: The image, counts, full frame (x right, y down).
        start: A starting centre ``(x, y)``, px.
        radii: The span of radius searched along each ray, px.
        azimuths_deg: The rays' azimuths, deg.
        sign: −1 for a fall outward, +1 for a rise.
    """
    img = np.asarray(image, dtype=float)
    r = np.arange(radii[0], radii[1], STEP_PX)
    pts = []
    for a in np.deg2rad(np.asarray(azimuths_deg, dtype=float)):
        x = start[0] + r * np.cos(a)
        y = start[1] + r * np.sin(a)
        v = map_coordinates(img, [y, x], order=3)
        g = sign * np.gradient(v, STEP_PX)
        k = int(np.argmax(g))
        if 1 <= k < len(g) - 1:
            den = g[k - 1] - 2 * g[k] + g[k + 1]
            dk = 0.5 * (g[k - 1] - g[k + 1]) / den if den != 0 else 0.0
        else:
            dk = 0.0
        rk = r[k] + dk * STEP_PX
        pts.append((start[0] + rk * np.cos(a), start[1] + rk * np.sin(a)))
    points = np.array(pts)
    keep = np.ones(len(points), dtype=bool)
    p = np.array([start[0], start[1], 0.5 * (radii[0] + radii[1])])
    e = np.zeros(len(points))
    for _ in range(5):

        def off(q: Array, m: NDArray[np.bool_] = keep) -> Array:
            return np.asarray(np.hypot(points[m, 0] - q[0], points[m, 1] - q[1]) - q[2])

        p = least_squares(off, p).x
        e = np.hypot(points[:, 0] - p[0], points[:, 1] - p[1]) - p[2]
        s = 1.4826 * np.median(np.abs(e[keep] - np.median(e[keep])))
        keep = np.abs(e) < max(OUTLIER_SIGMAS * s, OUTLIER_FLOOR_PX)
    return Circle(
        float(p[0]), float(p[1]), float(p[2]), float(np.std(e[keep])), int(keep.sum()), points
    )


__all__ = ["RAY_INSET_DEG", "RAY_STEP_DEG", "Circle", "holder_circle", "side_azimuths"]
