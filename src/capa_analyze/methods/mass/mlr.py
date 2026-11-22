"""Mass loss rate from the mass spline, the 1 s grid, closure and the edge flag.

**Mass loss rate** is minus the spline's analytic derivative over the specimen
area: ``MLR = -dm/dt / A``, in kg/m²/s. Production computed it as the
derivative per axis unit times ``-1e-3 * (1e6 / scale_us) / A`` and swapped the
band edges (the factor is negative). ``MLR SE`` is ``(upper − MLR) / 1.96``
after that swap: half the upper band width, not a standard deviation
(``docs/reference/uncertainty-fields.md``).

**Output grid** (production): evaluate at every balance sample, then
interpolate linearly to whole seconds from 0 to the last whole second of the
record. Evaluating the spline directly on the grid is a named option.

**Closure**: ``∫ MLR·A dt`` (trapezoid on the 1 s grid) against the mass drop
on the same grid. **Edge flag**: a negative mass loss rate in the last seconds
of the record, where the spline has the least data; flagged, not altered.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.mass.smooth import Z95, FittedSpline, evaluate

G_TO_KG = 1e-3
NS_PER_S = 1e9


def specimen_area_m2(diameter_mm: float) -> float:
    """Exposed area of a disc, m², from its diameter in mm (production's arithmetic)."""
    diameter_m = diameter_mm / 1000
    return float(np.pi * diameter_m**2 / 4)


@dataclass(frozen=True, slots=True)
class MassAndRate:
    """Smoothed mass and mass loss rate at a set of times.

    Attributes:
        mass_g: Smoothed mass, g.
        mass_lower_g: Lower 95 % band edge, g.
        mass_upper_g: Upper 95 % band edge, g.
        mlr: Mass loss rate, kg/m²/s.
        mlr_lower: Lower band edge, kg/m²/s.
        mlr_upper: Upper band edge, kg/m²/s.
    """

    mass_g: NDArray[np.float64]
    mass_lower_g: NDArray[np.float64]
    mass_upper_g: NDArray[np.float64]
    mlr: NDArray[np.float64]
    mlr_lower: NDArray[np.float64]
    mlr_upper: NDArray[np.float64]

    @property
    def mass_se_g(self) -> NDArray[np.float64]:
        """``(upper − mass) / 1.96``, g (half the upper band width)."""
        return np.asarray((self.mass_upper_g - self.mass_g) / Z95, dtype=np.float64)

    @property
    def mlr_se(self) -> NDArray[np.float64]:
        """Legacy ``MLR SE``: ``(upper − MLR) / 1.96``, kg/m²/s."""
        return np.asarray((self.mlr_upper - self.mlr) / Z95, dtype=np.float64)


def mass_and_rate(
    spline: FittedSpline, t_us: NDArray[np.int64], area_m2: float, *, chunk: int = 2000
) -> MassAndRate:
    """Evaluate mass and mass loss rate with their bands.

    Args:
        spline: The fitted mass spline.
        t_us: Times, microseconds on the spline's time base.
        area_m2: Exposed specimen area, m².
        chunk: Query points evaluated at once (memory bound for draws).
    """
    mass = evaluate(spline, t_us, deriv=0, chunk=chunk)
    slope = evaluate(spline, t_us, deriv=1, chunk=chunk)
    scale = -G_TO_KG * spline.axis.per_second / area_m2
    mlr = slope.mean * scale
    lower, upper = slope.lower * scale, slope.upper * scale
    if scale < 0:
        lower, upper = upper, lower
    return MassAndRate(mass.mean, mass.lower, mass.upper, mlr, lower, upper)


def elapsed_s(t_us: NDArray[np.int64]) -> NDArray[np.float64]:
    """Seconds from the first time, as production computed them (ns / 1e9)."""
    t = np.asarray(t_us, dtype=np.int64)
    return np.asarray((t - t[0]) * 1000 / NS_PER_S, dtype=np.float64)


def whole_seconds(last_s: float, step_s: float = 1.0) -> NDArray[np.float64]:
    """The output grid: 0, 1, 2, ... up to the last whole second."""
    if step_s == 1.0:
        return np.arange(0.0, np.floor(last_s) + 1, 1.0)
    return np.arange(0.0, np.floor(last_s / step_s) * step_s + step_s / 2, step_s)


def to_grid(
    grid_s: NDArray[np.float64], t_s: NDArray[np.float64], values: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Linear interpolation of sample values onto the grid."""
    return np.asarray(np.interp(grid_s, t_s, values), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Closure:
    """Mass balance of the 1 s product.

    Attributes:
        integral_g: ``∫ MLR·A dt``, g.
        drop_g: Mass at the first grid point minus mass at the last, g.
        error_g: ``integral_g − drop_g``, g.
    """

    integral_g: float
    drop_g: float
    error_g: float


def closure(
    grid_s: NDArray[np.float64],
    mass_g: NDArray[np.float64],
    mlr: NDArray[np.float64],
    area_m2: float,
) -> Closure:
    """Compare the integrated mass loss rate with the mass drop (production's QA)."""
    integral = float(np.trapezoid(mlr, grid_s) * area_m2 * 1e3)
    drop = float(mass_g[0] - mass_g[-1])
    return Closure(integral, drop, integral - drop)


def negative_at_edge(
    grid_s: NDArray[np.float64], mlr: NDArray[np.float64], edge_s: float
) -> tuple[float, float] | None:
    """The most negative mass loss rate within ``edge_s`` of the end, and its time.

    Returns:
        ``(time_s, value)``, or None when the rate is not negative there.
    """
    if grid_s.size == 0:
        return None
    tail = grid_s >= grid_s[-1] - edge_s
    values = np.where(tail, mlr, np.inf)
    index = int(np.argmin(values))
    if not values[index] < 0:
        return None
    return float(grid_s[index]), float(mlr[index])


def finite_difference_rate(
    t_s: NDArray[np.float64], grams: NDArray[np.float64], interval_s: float = 8.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mass loss rate by finite differences over a fixed interval, for comparison plots.

    For each sample, the first later sample at least ``interval_s`` on gives
    ``(m_i − m_j) / (t_j − t_i)``, placed at the midpoint; results are averaged
    in bins of ``interval_s`` (capa-tools' ``compute_mlr_stas``).

    Returns:
        ``(time_s, rate_g_per_s)``.
    """
    t = np.asarray(t_s, dtype=np.float64)
    m = np.asarray(grams, dtype=np.float64)
    j = np.searchsorted(t, t + interval_s, side="left")
    ok = j < t.size
    i = np.flatnonzero(ok)
    j = j[ok]
    dt = t[j] - t[i]
    good = dt > 0
    i, j, dt = i[good], j[good], dt[good]
    if i.size == 0:
        return np.zeros(0), np.zeros(0)
    rate = (m[i] - m[j]) / dt
    mid = t[i] + dt / 2
    edges = np.arange(mid.min(), mid.max() + interval_s, interval_s)
    which = np.digitize(mid, edges)
    times, rates = [], []
    for b in range(1, edges.size):
        sel = which == b
        if sel.any():
            times.append(float(mid[sel].mean()))
            rates.append(float(rate[sel].mean()))
    return np.asarray(times), np.asarray(rates)
