"""Automatic regions of interest from the variance image.

**ellipse_variance** (production's detector): edges are the pixels whose
variance-gradient magnitude is above its 98th percentile; the region enclosed
by edges that contains the image centre is found, its exterior boundary
points are collected, and the largest ellipse inside them is fitted by SLSQP.
The centre is then replaced by the variance-weighted centroid of the pixels
above the median variance, and the axes are shrunk by 0.95.

**Guard** (production's patch of that detector): a fit with a semi-axis under
10 px or a mask under 1000 px is degenerate, as is a fit that fails; the
region is then a circle from the largest high-variance blob (pixels above the
80th percentile): its variance-weighted centroid and the radius of a disc of
equal area, shrunk the same way. The fallback is reported (``ROI_DEGENERATE``).

Production: capa-tools ``processing/ir.py`` (``detect_ellipse_roi``,
``_fit_ellipse``) and ``_patch_roi_detection`` in the research repo's
``scripts/capa_process_all.py``. The boundary walk is vectorised; it visits
pixels in the same order as production's double loop.

The fit runs with one BLAS thread. SLSQP's result depends on the thread count
(on RO-70 four threads move a semi-axis by 0.01 px and the angle by 0.01 rad,
which changes the mask), and production ran with one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.methods.roi.ellipse import ellipse_mask


@dataclass(frozen=True, slots=True)
class RoiSettings:
    """Settings of the ellipse detector.

    Attributes:
        gradient_percentile: Edge threshold on the gradient magnitude, percent.
        shrink: Factor applied to the fitted semi-axes.
        max_iter: SLSQP iteration limit.
        min_axis_px: A semi-axis under this is degenerate, pixels.
        min_pixels: A region with fewer pixels is degenerate.
        blob_percentile: Variance percentile of the fallback blob, percent.
    """

    gradient_percentile: float = 98.0
    shrink: float = 0.95
    max_iter: int = 100_000
    min_axis_px: float = 10.0
    min_pixels: int = 1000
    blob_percentile: float = 80.0


@dataclass(frozen=True, slots=True)
class DetectedRoi:
    """A detected region and how it was found.

    Attributes:
        roi: The region.
        method: ``ellipse_variance`` or ``blob_fallback``.
        fit_converged: False when SLSQP did not converge (its start is used).
        reason: Why the fallback was used, or empty.
    """

    roi: EllipseRoi
    method: str
    fit_converged: bool
    reason: str = ""


def _ellipse_constraint(params: NDArray[np.float64], hull_points: NDArray[np.float64]) -> float:
    x0, y0, a, b, theta = params
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    shifted = hull_points - np.array([x0, y0])
    transformed = shifted @ rot.T
    distances = (transformed[:, 0] / a) ** 2 + (transformed[:, 1] / b) ** 2
    return float(np.min(distances) - 1)


def _ellipse_loss(params: NDArray[np.float64], max_dist: float) -> float:
    _, _, a, b, _ = params
    max_area = np.pi * max_dist**2
    return float(-(np.pi * a * b) / max_area)


def boundary_points(region_mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Exterior boundary pixels of a region as ``(x, y)``, in row-major order.

    A pixel is on the boundary when it is in the region and one of its four
    neighbours is not; the outermost rows and columns are never visited.
    """
    m = region_mask
    inner = m[1:-1, 1:-1]
    edge = inner & (~m[:-2, 1:-1] | ~m[2:, 1:-1] | ~m[1:-1, :-2] | ~m[1:-1, 2:])
    rows, cols = np.nonzero(edge)
    return np.column_stack((cols + 1, rows + 1)).astype(float)


def fit_inscribed_ellipse(
    edges: NDArray[np.bool_], max_iter: int = 100_000
) -> tuple[tuple[float, float], tuple[float, float], float, bool]:
    """Largest ellipse inside the edge-enclosed region holding the image centre.

    Returns:
        ``((cx, cy), (a, b), theta, converged)``; when SLSQP does not converge,
        the starting guess with ``theta = 0``.

    Raises:
        ValueError: No enclosed region holds the centre, or it has no boundary.
    """
    h, w = edges.shape
    region = 1 - edges.astype(np.int64)
    labeled, _ = label(region)
    center_label = labeled[h // 2, w // 2]
    if center_label == 0:
        raise ValueError("no enclosed region contains the image centre")
    pts = boundary_points(labeled == center_label)
    if pts.size == 0:
        raise ValueError("no exterior edge found for the selected region")
    x0, y0 = pts.mean(axis=0)
    a_init, b_init = pts.std(axis=0)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    max_dist = float(np.max(np.linalg.norm(pts - np.array([x0, y0]), axis=1)))
    with threadpool_limits(limits=1, user_api="blas"):
        result = minimize(
            _ellipse_loss,
            [x0, y0, a_init, b_init, 0.0],
            args=(max_dist,),
            bounds=[
                (x_min, x_max),
                (y_min, y_max),
                (0.1, max_dist),
                (0.1, max_dist),
                (-np.pi, np.pi),
            ],
            constraints={"type": "ineq", "fun": _ellipse_constraint, "args": (pts,)},
            method="SLSQP",
            options={"disp": False, "maxiter": max_iter},
        )
    if result.success:
        cx, cy, a, b, theta = (float(v) for v in result.x)
        return (cx, cy), (a, b), theta, True
    return (float(x0), float(y0)), (float(a_init), float(b_init)), 0.0, False


def _clean(variance: NDArray[np.floating]) -> NDArray[np.floating]:
    out: NDArray[np.floating] = np.nan_to_num(variance, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def ellipse_from_variance(
    variance: NDArray[np.floating], settings: RoiSettings | None = None
) -> tuple[EllipseRoi, bool]:
    """Production's ellipse detector, without the guard.

    Returns:
        The region and whether the fit converged.

    Raises:
        ValueError: The fit could not start (no enclosed region).
    """
    s = settings or RoiSettings()
    clean = _clean(variance)
    grad_x, grad_y = np.gradient(clean)
    grad = np.sqrt(grad_x**2 + grad_y**2)
    threshold = np.percentile(grad, s.gradient_percentile)
    _, axes, theta, converged = fit_inscribed_ellipse(grad > threshold, s.max_iter)
    thresh = np.percentile(clean, 50)
    vy, vx = np.where(clean > thresh)
    weights = clean[vy, vx]
    cx = float(np.average(vx, weights=weights))
    cy = float(np.average(vy, weights=weights))
    shrunk = np.array(axes) * s.shrink
    return EllipseRoi(cx=cx, cy=cy, a=float(shrunk[0]), b=float(shrunk[1]), theta_rad=theta), (
        converged
    )


def blob_circle(
    variance: NDArray[np.floating], settings: RoiSettings | None = None
) -> EllipseRoi | None:
    """The fallback circle from the largest high-variance blob, or None."""
    s = settings or RoiSettings()
    clean = _clean(variance)
    blob = clean > np.percentile(clean, s.blob_percentile)
    labeled, n = label(blob)
    if n == 0:
        return None
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    keep = labeled == int(np.argmax(sizes))
    ys, xs = np.where(keep)
    weights = clean[ys, xs]
    cx = float(np.average(xs, weights=weights))
    cy = float(np.average(ys, weights=weights))
    radius = float(np.sqrt(keep.sum() / np.pi)) * s.shrink
    return EllipseRoi(cx=cx, cy=cy, a=radius, b=radius, theta_rad=0.0)


def detect(variance: NDArray[np.floating], settings: RoiSettings | None = None) -> DetectedRoi:
    """The production region: the ellipse, or the blob circle when it is degenerate.

    Raises:
        ValueError: Neither the ellipse nor the blob gives a region.
    """
    s = settings or RoiSettings()
    reason = ""
    try:
        roi, converged = ellipse_from_variance(variance, s)
        shape = (int(variance.shape[0]), int(variance.shape[1]))
        pixels = int(ellipse_mask(shape, roi).sum())
        if min(roi.a, roi.b) < s.min_axis_px or pixels < s.min_pixels:
            reason = (
                f"the fitted ellipse is degenerate (semi-axes {roi.a:.1f} and {roi.b:.1f} px, "
                f"{pixels} px)"
            )
        else:
            return DetectedRoi(roi, "ellipse_variance", converged)
    except (ValueError, ArithmeticError) as exc:
        reason = f"the ellipse fit failed ({exc})"
        converged = False
    fallback = blob_circle(variance, s)
    if fallback is None:
        raise ValueError(f"no region could be detected: {reason}; no high-variance blob either")
    return DetectedRoi(fallback, "blob_fallback", converged, reason)


__all__ = [
    "DetectedRoi",
    "RoiSettings",
    "blob_circle",
    "boundary_points",
    "detect",
    "ellipse_from_variance",
    "fit_inscribed_ellipse",
]
