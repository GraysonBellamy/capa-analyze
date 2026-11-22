"""A bright circular aperture in a mean image: the blackbody cavity's opening.

:func:`threshold_aperture` thresholds the image halfway between its median
(the room) and its 99.9th percentile (the cavity), keeps the largest blob, and
gives its centroid, equal-area radius and axis ratio. :func:`radial_profile`
averages the image in 0.5 px rings about a centre and reports the edge width
(90 to 10 % of the contrast) and how far the plateau falls off inside 0.6 r.

Images are camera counts; lengths pixels.

Production: capa-tools ``examples/calibrate_blackbody_bundles.py``
(``detect_aperture``, ``radial_profile``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage


@dataclass(frozen=True, slots=True)
class Aperture:
    """A detected aperture.

    Attributes:
        cx: Centroid column, pixels.
        cy: Centroid row, pixels.
        d_eq_px: Diameter of the circle with the blob's area, pixels.
        axis_ratio: Ratio of the blob's principal axes (1 for a circle).
        background: Median of the image, counts.
        plateau: 99.9th percentile of the image, counts.
    """

    cx: float
    cy: float
    d_eq_px: float
    axis_ratio: float
    background: float
    plateau: float

    @property
    def r_px(self) -> float:
        """Equal-area radius, pixels."""
        return self.d_eq_px / 2

    def radii(self, shape: tuple[int, int]) -> NDArray[np.float64]:
        """Distance of every pixel of an image of ``shape`` from the centre, pixels."""
        gy, gx = np.mgrid[0 : shape[0], 0 : shape[1]]
        return np.asarray(np.hypot(gx - self.cx, gy - self.cy), dtype=np.float64)


def threshold_aperture(mean: NDArray[np.floating]) -> Aperture:
    """The largest blob brighter than halfway between the median and the 99.9th percentile.

    Raises:
        ValueError: Nothing is above the threshold.
    """
    bg = float(np.median(mean))
    plateau = float(np.percentile(mean, 99.9))
    mask = mean > (bg + plateau) / 2
    labels, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("no pixel is brighter than halfway to the image's brightest")
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    blob = labels == (int(np.argmax(sizes)) + 1)
    yy, xx = np.nonzero(blob)
    cy, cx = float(yy.mean()), float(xx.mean())
    area = float(blob.sum())
    cov = np.cov(np.vstack([xx - cx, yy - cy]))
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    return Aperture(
        cx=cx,
        cy=cy,
        d_eq_px=float(2 * np.sqrt(area / np.pi)),
        axis_ratio=float(np.sqrt(ev[0] / ev[1])) if ev[1] > 0 else float("inf"),
        background=bg,
        plateau=plateau,
    )


@dataclass(frozen=True, slots=True)
class RadialProfile:
    """Ring means about the aperture's centre.

    Attributes:
        r_px: Ring centres, pixels.
        mean: Ring means, counts (NaN for an empty ring).
        r90: Radius where the profile falls to 90 % of the contrast, pixels.
        r10: Radius where it falls to 10 %, pixels.
        edge_px: ``r10 − r90``.
        falloff_06r: Spread of the profile inside 0.6 r, fraction of the contrast.
        centre_level: Mean inside 0.4 r, counts.
        outer_level: Mean between 1.5 and 2.1 r, counts.
    """

    r_px: NDArray[np.float64]
    mean: NDArray[np.float64]
    r90: float
    r10: float
    edge_px: float
    falloff_06r: float
    centre_level: float
    outer_level: float


def radial_profile(mean: NDArray[np.floating], aperture: Aperture) -> RadialProfile:
    """The 0.5 px ring profile out to 2.2 aperture radii."""
    r_ap = aperture.r_px
    r = aperture.radii(mean.shape)
    bins = np.arange(0, r_ap * 2.2, 0.5)
    idx = np.digitize(r.ravel(), bins)
    flat = mean.ravel()
    prof = np.array(
        [flat[idx == k].mean() if np.any(idx == k) else np.nan for k in range(1, len(bins))]
    )
    rc = 0.5 * (bins[1:] + bins[:-1])
    centre = float(np.nanmean(prof[rc < 0.4 * r_ap]))
    outer = float(np.nanmean(prof[(rc > 1.5 * r_ap) & (rc < 2.1 * r_ap)]))
    frac = (prof - outer) / (centre - outer)

    def crossing(level: float) -> float:
        k = np.where((frac[:-1] >= level) & (frac[1:] < level))[0]
        if k.size == 0:
            return float("nan")
        i = int(k[0])
        return float(rc[i] + (frac[i] - level) / (frac[i] - frac[i + 1]) * (rc[i + 1] - rc[i]))

    r90, r10 = crossing(0.9), crossing(0.1)
    inner = prof[rc < 0.6 * r_ap]
    return RadialProfile(
        r_px=rc,
        mean=prof,
        r90=r90,
        r10=r10,
        edge_px=float(r10 - r90),
        falloff_06r=float((np.nanmax(inner) - np.nanmin(inner)) / (centre - outer)),
        centre_level=centre,
        outer_level=outer,
    )


__all__ = ["Aperture", "RadialProfile", "radial_profile", "threshold_aperture"]
