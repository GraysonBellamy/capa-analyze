"""Smoothing the mass record: a P-spline and its derivative, with uncertainty.

The fit is a P-spline through ``psplines``: 70 equal segments, cubic B-splines,
a second-order difference penalty, the penalty weight from the V-curve (search
range 1 to 1e12), the delta-method standard error ``sqrt(phi B A^-1 B')``
widened for the balance's correlated noise (:mod:`.noise`), and a
±1.96 SE band. Seconds per run.

The Bayesian P-spline production used (NUTS, 4 chains of 2500 draws, seed 42)
was removed with psplines 0.3.0. Stored Bayesian fits, such as
production's own draws, still evaluate: their band is the 2.5 and 97.5 %
percentiles over the draws, the curve their mean.

A fit is kept as a :class:`FittedSpline`: knots, coefficients, and either the
coefficient covariance (analytic) or every posterior coefficient draw (a
stored Bayesian fit). Mass and its derivative can be evaluated again from it,
anywhere, without a refit.

**Spline axis.** The spline's abscissa is ``x = (t_us - origin_us) /
scale_us``. Production fitted on microsecond stamps since the Unix epoch
(origin 0, scale 1), and that axis is the default, because it reproduces
production's basis to the last bit. Seconds from exposure start (origin at the
first sample, scale 1e6) gives the same fit in exact arithmetic but moves the
basis by about 1e-8 relative in floating point; it is a named option.

New smoothers register in :data:`SMOOTHERS`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from psplines import PSpline, credible_band, pointwise_se
from psplines.basis import b_spline_basis, b_spline_derivative_basis
from psplines.optimize import v_curve
from scipy.interpolate import BSpline

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.methods.mass import noise

US_PER_S = 1_000_000
Z95 = 1.96
"""Production's band half-width in standard errors, and its SE divisor."""


@dataclass(frozen=True, slots=True)
class Axis:
    """The spline's abscissa: ``x = (t_us - origin_us) / scale_us``.

    Attributes:
        origin_us: Time of ``x = 0``, microseconds on the caller's time base.
        scale_us: Microseconds per unit of ``x``.
        name: ``"epoch_microseconds"`` or ``"exposure_seconds"``.
    """

    origin_us: int
    scale_us: float
    name: str

    def x(self, t_us: NDArray[np.int64]) -> NDArray[np.float64]:
        """Abscissa values for microsecond times."""
        shifted = np.asarray(t_us, dtype=np.int64) - np.int64(self.origin_us)
        return np.asarray(shifted.astype(np.float64) / self.scale_us, dtype=np.float64)

    @property
    def per_second(self) -> float:
        """Units of ``x`` per second, to turn ``d/dx`` into ``d/dt``."""
        return US_PER_S / self.scale_us


def epoch_axis() -> Axis:
    """Production's axis: microseconds since the Unix epoch (pass epoch stamps)."""
    return Axis(origin_us=0, scale_us=1.0, name="epoch_microseconds")


def exposure_axis(first_us: int) -> Axis:
    """Seconds from the first exposure sample."""
    return Axis(origin_us=int(first_us), scale_us=float(US_PER_S), name="exposure_seconds")


AXES = ("epoch_microseconds", "exposure_seconds")


@dataclass(frozen=True, slots=True)
class PsplineSettings:
    """The P-spline. Defaults are the production values.

    Attributes:
        segments: Equal segments between the first and last sample.
        degree: B-spline degree.
        penalty_order: Order of the difference penalty.
        lambda_bounds: Search range of the V-curve (analytic fit).
        lambda_points: Points of the V-curve search grid.
        noise: Correction for correlated noise: ``psd_band``, ``batch_means`` or
            ``none`` (:mod:`.noise`).
        noise_band_hz: PSD band of ``psd_band``, Hz.
        noise_batch_s: Batch length of ``batch_means``, s.
    """

    segments: int = 70
    degree: int = 3
    penalty_order: int = 2
    lambda_bounds: tuple[float, float] = (1.0, 1e12)
    lambda_points: int = 81
    noise: str = "psd_band"
    noise_band_hz: tuple[float, float] = (0.03, 0.1)
    noise_batch_s: float = 10.0


@dataclass(frozen=True, eq=False)
class FittedSpline:
    """A fitted mass spline, enough to evaluate mass, its derivative and their bands.

    Attributes:
        smoother: Name in :data:`SMOOTHERS`.
        axis: The spline's abscissa.
        degree: B-spline degree.
        segments: Number of segments.
        penalty_order: Order of the difference penalty.
        xl: Left end of the domain, axis units.
        xr: Right end of the domain, axis units.
        knots: Full knot vector, axis units.
        coef: Coefficients (posterior mean for a stored Bayesian fit), g.
        cov: Coefficient covariance (analytic fit), or None.
        draws: Posterior coefficient draws, chains one after another, shape
            (samples, basis), or None.
        lambda_: Penalty weight (posterior mean for a stored Bayesian fit).
        diagnostics: Plain facts about the fit (noise, effective dimension,
            convergence figures, timing).
    """

    smoother: str
    axis: Axis
    degree: int
    segments: int
    penalty_order: int
    xl: float
    xr: float
    knots: NDArray[np.float64]
    coef: NDArray[np.float64]
    cov: NDArray[np.float64] | None
    draws: NDArray[np.float64] | None
    lambda_: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def bayesian(self) -> bool:
        """True when the band comes from posterior draws."""
        return self.draws is not None

    def arrays(self) -> dict[str, NDArray[Any]]:
        """The numerical parts, for storage in an ``.npz`` file."""
        out: dict[str, NDArray[Any]] = {
            "knots": self.knots,
            "coef": self.coef,
            "domain": np.array([self.xl, self.xr]),
        }
        if self.cov is not None:
            out["cov"] = self.cov
        if self.draws is not None:
            out["draws"] = self.draws
        return out

    def meta(self) -> dict[str, Any]:
        """The descriptive parts, for storage as JSON."""
        return {
            "smoother": self.smoother,
            "axis": {
                "name": self.axis.name,
                "origin_us": self.axis.origin_us,
                "scale_us": self.axis.scale_us,
            },
            "degree": self.degree,
            "segments": self.segments,
            "penalty_order": self.penalty_order,
            "lambda": self.lambda_,
            "draws_stored": None if self.draws is None else int(self.draws.shape[0]),
            "draws_thinned": False,
            "diagnostics": self.diagnostics,
        }

    @classmethod
    def from_parts(cls, meta: dict[str, Any], arrays: dict[str, NDArray[Any]]) -> FittedSpline:
        """Rebuild a spline from :meth:`meta` and :meth:`arrays`."""
        axis = meta["axis"]
        domain = np.asarray(arrays["domain"], dtype=np.float64)
        return cls(
            smoother=str(meta["smoother"]),
            axis=Axis(int(axis["origin_us"]), float(axis["scale_us"]), str(axis["name"])),
            degree=int(meta["degree"]),
            segments=int(meta["segments"]),
            penalty_order=int(meta["penalty_order"]),
            xl=float(domain[0]),
            xr=float(domain[1]),
            knots=np.asarray(arrays["knots"], dtype=np.float64),
            coef=np.asarray(arrays["coef"], dtype=np.float64),
            cov=np.asarray(arrays["cov"], dtype=np.float64) if "cov" in arrays else None,
            draws=np.asarray(arrays["draws"], dtype=np.float64) if "draws" in arrays else None,
            lambda_=float(meta["lambda"]),
            diagnostics=dict(meta.get("diagnostics", {})),
        )


@dataclass(frozen=True, slots=True)
class Band:
    """A curve with a 95 % band, in the spline's units (g, or g per axis unit).

    Attributes:
        mean: The curve (posterior mean for the Bayesian fit).
        lower: Lower band edge.
        upper: Upper band edge.
    """

    mean: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


def _basis(spline: FittedSpline, x: NDArray[np.float64], deriv: int) -> NDArray[np.float64]:
    if deriv == 0:
        sparse, _ = b_spline_basis(x, spline.xl, spline.xr, spline.segments, spline.degree)
    else:
        sparse, _ = b_spline_derivative_basis(
            x, spline.xl, spline.xr, spline.segments, spline.degree, deriv, spline.knots
        )
    return np.asarray(sparse.toarray(), dtype=np.float64)


def _draw_basis(spline: FittedSpline, x: NDArray[np.float64], deriv: int) -> NDArray[np.float64]:
    # The same evaluation psplines' Bayesian prediction uses: an identity-coefficient
    # BSpline on the stored knots, not clipped to the domain.
    nb = spline.coef.size
    curve = BSpline(spline.knots, np.eye(nb), spline.degree, extrapolate=False)
    values = curve(x) if deriv == 0 else curve(x, nu=deriv)
    return np.asarray(values, dtype=np.float64)


def evaluate(
    spline: FittedSpline,
    t_us: NDArray[np.int64],
    *,
    deriv: int = 0,
    ci_prob: float = 0.95,
    chunk: int = 2000,
) -> Band:
    """Mass (``deriv=0``) or its derivative with respect to the axis, with a 95 % band.

    Args:
        spline: A fitted spline.
        t_us: Times, microseconds on the time base the spline was fitted on.
        deriv: Derivative order.
        ci_prob: Band probability (Bayesian fit).
        chunk: Query points evaluated at once against all draws (memory bound).

    Returns:
        The band in g (``deriv=0``) or g per axis unit. Divide nothing here: use
        :attr:`Axis.per_second` to convert a derivative to g/s.
    """
    x = spline.axis.x(t_us)
    if spline.draws is not None:
        mean, lower, upper = credible_band(
            _draw_basis(spline, x, deriv), spline.draws, ci_prob=ci_prob, chunk_size=chunk
        )
        return Band(np.asarray(mean), np.asarray(lower), np.asarray(upper))
    if spline.cov is None:
        raise CapaAnalyzeError("the stored spline has neither a covariance nor draws")
    basis = _basis(spline, x, deriv)
    mean = np.asarray(basis @ spline.coef, dtype=np.float64).ravel()
    se = np.asarray(pointwise_se(basis, spline.cov), dtype=np.float64)
    return Band(mean, mean - Z95 * se, mean + Z95 * se)


def posterior_sd(
    spline: FittedSpline, t_us: NDArray[np.int64], *, deriv: int = 0, chunk: int = 2000
) -> NDArray[np.float64]:
    """Standard deviation of mass or its derivative, in the spline's units.

    For the Bayesian fit, the standard deviation over the posterior draws
    (``ddof = 0``), evaluated block by block. For the analytic fit, the
    delta-method standard error.
    """
    x = spline.axis.x(t_us)
    if spline.draws is None:
        if spline.cov is None:
            raise CapaAnalyzeError("the stored spline has neither a covariance nor draws")
        return np.asarray(pointwise_se(_basis(spline, x, deriv), spline.cov), dtype=np.float64)
    out = np.empty(x.size)
    for start in range(0, x.size, chunk):
        block = _draw_basis(spline, x[start : start + chunk], deriv)
        out[start : start + chunk] = (spline.draws @ block.T).std(axis=0)
    return out


Progress = Callable[[str], None]


class Smoother(Protocol):
    """A way to fit the mass record. Registered in :data:`SMOOTHERS`."""

    @property
    def name(self) -> str:
        """Name in :data:`SMOOTHERS`."""
        ...

    @property
    def capability(self) -> str | None:
        """The install capability it needs, or None."""
        ...

    def fit(
        self,
        t_us: NDArray[np.int64],
        grams: NDArray[np.float64],
        axis: Axis,
        spline: PsplineSettings,
        say: Progress | None = None,
    ) -> FittedSpline:
        """Fit the record. Times in microseconds on the axis's time base, masses in g."""
        ...


def _domain(knots: NDArray[np.float64], degree: int) -> tuple[float, float]:
    # The interior knots run from the first to the last sample exactly.
    return float(knots[degree]), float(knots[-degree - 1])


def _pspline(x: NDArray[np.float64], y: NDArray[np.float64], settings: PsplineSettings) -> Any:
    return PSpline(
        x,
        y,
        nseg=settings.segments,
        degree=settings.degree,
        penalty_order=settings.penalty_order,
    )


@dataclass(frozen=True)
class AnalyticPspline:
    """P-spline with the V-curve penalty weight and noise-corrected delta-method errors."""

    name: str = "pspline_analytic"
    capability: str | None = None

    def fit(
        self,
        t_us: NDArray[np.int64],
        grams: NDArray[np.float64],
        axis: Axis,
        spline: PsplineSettings,
        say: Progress | None = None,
    ) -> FittedSpline:
        """Fit by the V-curve and a direct penalized solve, then widen the
        covariance for the residuals' correlated noise."""
        started = time.monotonic()
        if say is not None:
            say("Choosing the smoothing weight (V-curve)")
        y = np.asarray(grams, dtype=np.float64)
        ps = _pspline(axis.x(t_us), y, spline)
        best, _ = v_curve(ps, lambda_bounds=spline.lambda_bounds, num_lambda=spline.lambda_points)
        ps.lambda_ = best
        ps.fit()
        fitted = FittedSpline(
            smoother=self.name,
            axis=axis,
            degree=spline.degree,
            segments=spline.segments,
            penalty_order=spline.penalty_order,
            xl=_domain(ps.knots, spline.degree)[0],
            xr=_domain(ps.knots, spline.degree)[1],
            knots=np.asarray(ps.knots, dtype=np.float64),
            coef=np.asarray(ps.coef, dtype=np.float64),
            cov=np.asarray(ps.coef_covariance, dtype=np.float64),
            draws=None,
            lambda_=float(best),
        )
        residuals = y - evaluate(fitted, t_us).mean
        t_s = (np.asarray(t_us, dtype=np.int64) - int(t_us[0])) / US_PER_S
        nf = noise.factors(
            residuals,
            t_s,
            segments=spline.segments,
            band_hz=spline.noise_band_hz,
            batch_s=spline.noise_batch_s,
        )
        factor = nf.variance_factor(spline.noise)
        assert fitted.cov is not None
        diagnostics = {
            "n_obs": int(t_us.size),
            "effective_dimension": float(ps.ED),
            "noise_variance": float(ps.phi_),
            "noise_correction": spline.noise,
            "noise_variance_factor": factor,
            "noise_se_factor": float(np.sqrt(factor)),
            "noise_psd_ratio": nf.psd_ratio,
            "noise_band_hz": list(nf.band_hz),
            "noise_batch_ratio": nf.batch_ratio,
            "noise_batch_s": nf.batch_s,
            "residual_lag1": nf.lag1,
            "seconds": round(time.monotonic() - started, 3),
        }
        return replace(fitted, cov=fitted.cov * factor, diagnostics=diagnostics)


SMOOTHERS: dict[str, Smoother] = {
    "pspline_analytic": AnalyticPspline(),
}
"""Named ways to fit the mass record."""
