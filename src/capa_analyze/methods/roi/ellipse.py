"""Pixel mask of an elliptical region.

The rule is capa-tools ``make_ellipse_roi``, so a region drawn here selects the
same pixels as the production pipeline. Coordinates are source pixels: ``x``
the column and ``y`` the row, with pixel centres at integers.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from capa_analyze.core.geometry import EllipseRoi


def ellipse_mask(shape: tuple[int, int], roi: EllipseRoi) -> NDArray[np.bool_]:
    """True for each pixel whose centre lies inside or on the ellipse.

    Args:
        shape: ``(height, width)`` of the image, pixels.
        roi: The ellipse, in pixels and radians.

    Returns:
        Boolean mask of ``shape``.
    """
    y, x = np.ogrid[: shape[0], : shape[1]]
    cos_t = np.cos(roi.theta_rad)
    sin_t = np.sin(roi.theta_rad)
    dx = x - roi.cx
    dy = y - roi.cy
    inside = ((dx * cos_t + dy * sin_t) ** 2 / roi.a**2) + (
        (dx * sin_t - dy * cos_t) ** 2 / roi.b**2
    ) <= 1
    return np.asarray(inside, dtype=np.bool_)


def ellipse_outline(roi: EllipseRoi, n: int = 180) -> NDArray[np.float64]:
    """``n`` points ``(x, y)`` on the boundary of :func:`ellipse_mask`'s ellipse, source pixels.

    The semi-axis ``a`` lies along ``(cos θ, sin θ)`` and ``b`` along
    ``(sin θ, −cos θ)``, as in the mask's rule.
    """
    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(roi.theta_rad), np.sin(roi.theta_rad)
    x = roi.cx + roi.a * np.cos(phi) * c + roi.b * np.sin(phi) * s
    y = roi.cy + roi.a * np.cos(phi) * s - roi.b * np.sin(phi) * c
    return np.column_stack([x, y])
