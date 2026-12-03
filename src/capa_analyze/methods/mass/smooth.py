"""Smoothing the mass record: a P-spline and its derivative, with uncertainty.

The fit is a P-spline through ``psplines``: 70 equal segments, cubic B-splines,
a second-order difference penalty, the penalty weight from the V-curve (search
range 1 to 1e12), the delta-method standard error ``sqrt(phi B A^-1 B')``
widened for the balance's correlated noise (:mod:`.noise`), and a
±1.96 SE band. Seconds per run.

**Choosing the penalty weight.** ``v_curve`` (the default) takes the point
where the V-curve of log residual sum of squares against log roughness moves
least. On a noisy record with real bends it can choose far too stiff a curve:
noise sets the residual sum, so a misfit of tens of milligrams barely moves
it, and the choice wanders run to run (effective dimension 6 to 72 on five
gypsum runs). ``blocked_cv`` cross-validates instead: the record is cut into
blocks of ``cv_block_s``, dealt into ``cv_folds`` interleaved folds, and each
fold is predicted from a fit to the others. Leaving out whole blocks, longer
than the balance noise's correlation, keeps that noise from passing for
signal, which makes ordinary cross-validation and GCV choose a near
interpolant. The ``one_se`` rule then takes the smoothest weight whose
fold-by-fold excess error over the best is within one standard error;
``minimum`` takes the best. ``fixed`` uses a weight set by hand.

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
from scipy import sparse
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
LAMBDA_METHODS = ("v_curve", "blocked_cv", "fixed")
"""Ways to choose the penalty weight."""
CV_RULES = ("one_se", "minimum")
"""How ``blocked_cv`` picks from its scores."""


@dataclass(frozen=True, slots=True)
class PsplineSettings:
    """The P-spline. Defaults are the production values.

    Attributes:
        segments: Equal segments between the first and last sample.
        degree: B-spline degree.
        penalty_order: Order of the difference penalty.
        lambda_bounds: Search range of the penalty weight (V-curve and
            cross-validation).
        lambda_points: Points of the search grid, log-spaced.
        noise: Correction for correlated noise: ``psd_band``, ``batch_means`` or
            ``none`` (:mod:`.noise`).
        noise_band_hz: PSD band of ``psd_band``, Hz.
        noise_batch_s: Batch length of ``batch_means``, s.
        lambda_method: ``v_curve``, ``blocked_cv`` or ``fixed`` (see the module).
        lambda_value: The penalty weight of ``fixed``.
        cv_block_s: Block length of ``blocked_cv``, s.
        cv_folds: Interleaved folds of ``blocked_cv``.
        cv_rule: ``one_se`` or ``minimum``.
    """

    segments: int = 70
    degree: int = 3
    penalty_order: int = 2
    lambda_bounds: tuple[float, float] = (1.0, 1e12)
    lambda_points: int = 81
    noise: str = "psd_band"
    noise_band_hz: tuple[float, float] = (0.03, 0.1)
    noise_batch_s: float = 10.0
    lambda_method: str = "v_curve"
    lambda_value: float | None = None
    cv_block_s: float = 10.0
    cv_folds: int = 10
    cv_rule: str = "one_se"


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


def lambda_grid(settings: PsplineSettings) -> NDArray[np.float64]:
    """The penalty weights searched: ``lambda_points`` log-spaced over ``lambda_bounds``."""
    low, high = settings.lambda_bounds
    if not 0 < low <= high:
        raise CapaAnalyzeError(
            f"The smoothing weight's search range {low:g} to {high:g} is not valid: both ends "
            "must be above 0, the first no larger than the second (mass.smooth.lambda_bounds)."
        )
    return np.logspace(np.log10(low), np.log10(high), max(int(settings.lambda_points), 1))


@dataclass(frozen=True, slots=True)
class CvChoice:
    """What blocked cross-validation chose.

    Attributes:
        lambda_: The chosen penalty weight.
        lambda_min: The weight with the lowest mean prediction error.
        folds: Folds that held samples.
        at_bound: True when the best weight is the smallest searched or the
            chosen one the largest: the search range may be too narrow.
        lambdas: The weights searched.
        scores: Mean squared prediction error of each fold at each weight, g²,
            shape (weights, folds).
    """

    lambda_: float
    lambda_min: float
    folds: int
    at_bound: bool
    lambdas: NDArray[np.float64]
    scores: NDArray[np.float64]


def blocked_cv(
    basis: Any,
    y: NDArray[np.float64],
    t_s: NDArray[np.float64],
    penalty_order: int,
    lambdas: NDArray[np.float64],
    block_s: float,
    folds: int,
    rule: str,
) -> CvChoice:
    """Choose the penalty weight by cross-validation on interleaved blocks.

    Block ``i`` (samples ``block_s * i <= t - t[0] < block_s * (i + 1)``) is
    in fold ``i % folds``. Each fold is predicted from the fit to the rest, at
    every weight; a fold's score is its mean squared prediction error.

    Args:
        basis: B-spline basis at the samples, (samples, coefficients), sparse or dense.
        y: The record, g.
        t_s: Sample times, s.
        penalty_order: Order of the difference penalty.
        lambdas: Weights to try, increasing.
        block_s: Block length, s.
        folds: Number of folds.
        rule: ``minimum``: the lowest mean score. ``one_se``: the largest
            weight, going up from that one, whose excess over it, fold by fold,
            averages no more than its own standard error.

    Raises:
        CapaAnalyzeError: The settings are not valid, or the record holds fewer
            than two blocks.
    """
    if rule not in CV_RULES:
        raise CapaAnalyzeError(
            f"Unknown cross-validation rule {rule!r}; one of {', '.join(CV_RULES)}."
        )
    if not block_s > 0:
        raise CapaAnalyzeError("The cross-validation block must be longer than 0 s.")
    if folds < 2:
        raise CapaAnalyzeError("Cross-validation needs at least 2 folds.")
    b = sparse.csr_matrix(basis)
    nb = b.shape[1]
    d = np.diff(np.eye(nb), penalty_order, axis=0)
    penalty = d.T @ d
    elapsed = np.asarray(t_s, dtype=np.float64) - float(t_s[0])
    label = np.floor(elapsed / block_s).astype(np.int64) % folds
    used = np.unique(label)
    if used.size < 2:
        raise CapaAnalyzeError(
            f"The record ({elapsed[-1]:.0f} s) is shorter than two cross-validation blocks of "
            f"{block_s:g} s. Shorten mass.smooth.cv_block_s or choose the smoothing another way."
        )
    btb = np.asarray((b.T @ b).toarray(), dtype=np.float64)
    bty = np.asarray(b.T @ y, dtype=np.float64)
    parts = []
    for f in used:
        test = label == f
        bt = b[test]
        parts.append((btb - (bt.T @ bt).toarray(), bty - bt.T @ y[test], bt, y[test]))
    scores = np.full((lambdas.size, used.size), np.inf)
    for i, lam in enumerate(lambdas):
        for j, (a_train, rhs, bt, yt) in enumerate(parts):
            try:
                coef = np.linalg.solve(a_train + lam * penalty, rhs)
            except np.linalg.LinAlgError:
                continue
            scores[i, j] = float(np.mean((yt - bt @ coef) ** 2))
    mean = scores.mean(axis=1)
    if not np.isfinite(mean).any():
        raise CapaAnalyzeError(
            "Cross-validation could not fit the record at any smoothing weight in "
            "mass.smooth.lambda_bounds."
        )
    best = int(np.argmin(mean))
    chosen = best
    if rule == "one_se":
        excess = scores - scores[best]
        mean_excess = excess.mean(axis=1)
        se = excess.std(axis=1, ddof=1) / np.sqrt(used.size)
        while (
            chosen + 1 < lambdas.size
            and np.isfinite(mean_excess[chosen + 1])
            and mean_excess[chosen + 1] <= se[chosen + 1]
        ):
            chosen += 1
    return CvChoice(
        lambda_=float(lambdas[chosen]),
        lambda_min=float(lambdas[best]),
        folds=int(used.size),
        at_bound=bool(best == 0 or chosen == lambdas.size - 1),
        lambdas=np.asarray(lambdas, dtype=np.float64),
        scores=scores,
    )


@dataclass(frozen=True)
class AnalyticPspline:
    """P-spline with a chosen penalty weight and noise-corrected delta-method errors."""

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
        """Choose the penalty weight (``spline.lambda_method``), fit by a direct
        penalized solve, then widen the covariance for the residuals' correlated
        noise.

        Raises:
            CapaAnalyzeError: The way of choosing the weight is unknown, a fixed
                weight is missing, or cross-validation cannot run.
        """
        started = time.monotonic()
        y = np.asarray(grams, dtype=np.float64)
        t_s = (np.asarray(t_us, dtype=np.int64) - int(t_us[0])) / US_PER_S
        ps = _pspline(axis.x(t_us), y, spline)
        method = spline.lambda_method
        chosen: dict[str, Any] = {"lambda_method": method}
        if method == "v_curve":
            if say is not None:
                say("Choosing the smoothing weight (V-curve)")
            best, _ = v_curve(
                ps, lambda_bounds=spline.lambda_bounds, num_lambda=spline.lambda_points
            )
        elif method == "blocked_cv":
            if say is not None:
                say("Choosing the smoothing weight (blocked cross-validation)")
            ps.fit()
            cv = blocked_cv(
                ps.B,
                y,
                t_s,
                spline.penalty_order,
                lambda_grid(spline),
                spline.cv_block_s,
                spline.cv_folds,
                spline.cv_rule,
            )
            best = cv.lambda_
            chosen |= {
                "cv_rule": spline.cv_rule,
                "cv_block_s": spline.cv_block_s,
                "cv_folds": cv.folds,
                "cv_lambda_min": cv.lambda_min,
                "lambda_at_bound": cv.at_bound,
            }
        elif method == "fixed":
            if spline.lambda_value is None or not spline.lambda_value > 0:
                raise CapaAnalyzeError(
                    "A smoothing weight set by hand needs mass.smooth.lambda_value, a number "
                    "above 0."
                )
            best = float(spline.lambda_value)
        else:
            raise CapaAnalyzeError(
                f"Unknown way to choose the smoothing weight {method!r}; one of "
                f"{', '.join(LAMBDA_METHODS)}."
            )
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
            **chosen,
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
