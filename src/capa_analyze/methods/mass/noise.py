"""Correlated balance noise and the analytic band.

The analytic P-spline band (``sqrt(phi B A⁻¹ B')``) assumes independent
noise. The balance's is not: on the contract runs the residuals' lag-1
autocorrelation is about 0.65 at 50 Hz. A smooth fit's error follows the
noise at the spline's own frequencies, below about 1/knot spacing, where the
residuals cannot show it (the spline absorbs it). The closest measurable
proxy is the residual noise just above the passband.

**PSD band** (the default): the Welch power spectral density of the
residuals, averaged over 0.03 to 0.1 Hz (the lower edge raised to one over the
knot spacing when that is higher), over the level white noise of the same
variance would have, ``2σ²/fs``. The variance of the fit is multiplied by that
ratio, so the standard error by its square root; it never narrows the band
(floor 1).

**Batch means** (cross-check, and a named option): the variance of means of
10 s batches of residuals, times the batch length, over the residual
variance: the integrated autocorrelation time at that scale.

On the 8 contract runs the two agree within about 15 % run by run; the
pre-contact baseline segment, the third candidate tried, was too short and
disturbed to be usable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch

WELCH_SEGMENT_S = 400.0
"""Welch segment length, s (shorter records use one segment)."""


@dataclass(frozen=True, slots=True)
class NoiseFactors:
    """How much correlated noise widens a smooth fit's band.

    Attributes:
        psd_ratio: Residual PSD over the band, over the white level (variance ratio).
        batch_ratio: Batch-means variance ratio (integrated autocorrelation time).
        band_hz: The PSD band used, Hz.
        batch_s: The batch length used, s.
        lag1: Lag-1 autocorrelation of the residuals.
    """

    psd_ratio: float
    batch_ratio: float
    band_hz: tuple[float, float]
    batch_s: float
    lag1: float

    def variance_factor(self, method: str) -> float:
        """The factor applied to the fit's covariance (never below 1).

        Args:
            method: ``psd_band``, ``batch_means`` or ``none``.
        """
        if method == "none":
            return 1.0
        ratio = self.psd_ratio if method == "psd_band" else self.batch_ratio
        return max(1.0, ratio) if np.isfinite(ratio) else 1.0


def sample_rate(t_s: NDArray[np.float64]) -> float:
    """Median sample rate of a record, Hz."""
    dt = np.diff(np.asarray(t_s, dtype=float))
    return float(1.0 / np.median(dt)) if dt.size else float("nan")


def psd_ratio(residuals: NDArray[np.float64], fs: float, band_hz: tuple[float, float]) -> float:
    """Mean residual PSD over ``band_hz`` relative to white noise of the same variance."""
    r = np.asarray(residuals, dtype=float)
    if r.size < 16 or not np.isfinite(fs):
        return float("nan")
    nperseg = int(min(r.size, round(fs * WELCH_SEGMENT_S)))
    f, p = welch(r - r.mean(), fs=fs, nperseg=nperseg)
    white = r.var() * 2.0 / fs
    m = (f >= band_hz[0]) & (f < band_hz[1])
    if not m.any() or white <= 0:
        return float("nan")
    return float(np.mean(p[m]) / white)


def batch_ratio(residuals: NDArray[np.float64], fs: float, batch_s: float) -> float:
    """Batch-means variance ratio at batches of ``batch_s`` seconds."""
    r = np.asarray(residuals, dtype=float)
    size = round(batch_s * fs)
    count = r.size // max(size, 1)
    if size < 1 or count < 2 or r.var(ddof=1) <= 0:
        return float("nan")
    means = r[: count * size].reshape(count, size).mean(axis=1)
    return float(size * means.var(ddof=1) / r.var(ddof=1))


def factors(
    residuals: NDArray[np.float64],
    t_s: NDArray[np.float64],
    *,
    segments: int,
    band_hz: tuple[float, float] = (0.03, 0.1),
    batch_s: float = 10.0,
) -> NoiseFactors:
    """The noise factors of a fit's residuals.

    Args:
        residuals: Sample minus fit, g.
        t_s: Sample times, s.
        segments: The spline's segments (sets the knot spacing).
        band_hz: PSD band; its lower edge is raised to one over the knot spacing.
        batch_s: Batch length, s.
    """
    fs = sample_rate(t_s)
    duration = float(t_s[-1] - t_s[0]) if len(t_s) > 1 else 0.0
    low = max(band_hz[0], segments / duration) if duration > 0 else band_hz[0]
    band = (low, band_hz[1])
    r = np.asarray(residuals, dtype=float)
    lag1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if r.size > 2 else float("nan")
    return NoiseFactors(psd_ratio(r, fs, band), batch_ratio(r, fs, batch_s), band, batch_s, lag1)


__all__ = ["NoiseFactors", "batch_ratio", "factors", "psd_ratio", "sample_rate"]
