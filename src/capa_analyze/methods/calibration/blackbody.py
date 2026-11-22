"""The camera's response from blackbody setpoints.

**Forward model** (direct view of a cavity of emissivity ε, room at the air
temperature, both transmission τ)::

    s = (1 − τ) s_atm + τ (ε s_bb(T) + (1 − ε) s_atm)

with ``s_bb`` the Planck response (``methods.radiometry.planck.signal``) and
``s_atm`` the signal of the air temperature, held at its value under the
factory constants (production's choice; the shift is a few millikelvin).

**Fit.** (R1, O) and (R1, O, B) from the factory constants, each by
Levenberg-Marquardt on residuals weighted by the effective variance
``σ_eff² = max(σ_s, 1)² + (∂s/∂T σ_T)² + (τ (s_bb − s_atm) σ_ε)²``, the weights
held fixed in a pass and recomputed from the fitted constants until they stop
changing (at most 10 passes). Covariance ``s² (JᵀJ)⁻¹`` with
``s² = χ² / (n − p)``. The nested F-test chooses the 3-parameter fit when
p < 0.05.

**Reference temperature.** The cavity's Type S thermocouple on the NI 9214
reads high by a fixed emf: ``0.45 °C · S(22 °C) / S(T)`` with ``S`` the Type S
Seebeck coefficient (ITS-90 reference function).

Temperatures kelvin unless a name says °C; signal camera counts.

Production: capa-tools ``examples/calibrate_blackbody.py``
(``blackbody_predicted_signal``, ``invert_measured_signal``,
``_effective_variance_weights``, ``fit_planck_coefficients``,
``_compute_fit_statistics``, ``_f_test_nested``, ``select_recommended_model``)
and ``examples/calibrate_blackbody_bundles.py`` (``ref_correction_c``,
``type_s_seebeck_uv_per_c``, the image-size factor in ``main``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, stats

from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.radiometry.planck import Response

MODELS: dict[str, tuple[str, ...]] = {"2p": ("R1", "O"), "3p": ("R1", "O", "B")}
"""The fitted constants of each model, in production's order."""
F_TEST_ALPHA = 0.05
MAX_PASSES = 10
MIN_SIGNAL_SIGMA = 1.0
"""Floor of a setpoint's signal uncertainty in the weights, counts."""

TYPE_S_C = np.array(
    [
        0.0,
        0.540313308631e-02,
        0.125934289740e-04,
        -0.232477968689e-07,
        0.322028823036e-10,
        -0.331465196389e-13,
        0.255744251786e-16,
        -0.125068871393e-19,
        0.271443176145e-23,
    ]
)
"""ITS-90 Type S reference function, 0 to 1064 °C: emf in mV of t in °C."""


@dataclass(frozen=True, slots=True)
class Setpoint:
    """One blackbody setpoint, as the fit uses it.

    Attributes:
        label: The run's label, such as ``D_300C``.
        temperature_k: Reference temperature, K.
        temperature_sigma_k: Its 1 sigma, K.
        signal: Mean ROI signal, counts.
        signal_sigma: Its 1 sigma (spatial, temporal and any correction), counts.
        tau: Transmission of the path.
        s_atm: Signal of the air temperature under the factory constants, counts.
    """

    label: str
    temperature_k: float
    temperature_sigma_k: float
    signal: float
    signal_sigma: float
    tau: float
    s_atm: float


def predicted_signal(
    temperature_k: Any, response: Response, tau: Any, s_atm: Any, epsilon: float
) -> Any:
    """Signal the camera sees from the cavity at ``temperature_k``, counts."""
    s_bb = planck.signal(temperature_k, response)
    s_obj = epsilon * s_bb + (1 - epsilon) * s_atm
    return (1 - tau) * s_atm + tau * s_obj


def invert_signal(s_meas: Any, tau: Any, s_atm: Any, epsilon: float) -> Any:
    """The blackbody signal ``s_bb`` behind a measured signal (the forward model inverted)."""
    s_obj = (s_meas - (1 - tau) * s_atm) / tau
    return (s_obj - (1 - epsilon) * s_atm) / epsilon


def recovered_temperature_k(
    setpoint: Setpoint, response: Response, epsilon: float, signal: float | None = None
) -> float:
    """The temperature ``response`` reads from a setpoint's signal, K."""
    s = setpoint.signal if signal is None else signal
    s_bb = invert_signal(np.array([s]), setpoint.tau, setpoint.s_atm, epsilon)
    return float(planck.temperature(s_bb, response)[0])


def effective_variance_weights(
    setpoints: Sequence[Setpoint], response: Response, sigma_epsilon: float
) -> NDArray[np.float64]:
    """``1 / σ_eff`` of each setpoint under ``response``."""
    weights = np.empty(len(setpoints))
    for i, sp in enumerate(setpoints):
        sigma_s = max(sp.signal_sigma, MIN_SIGNAL_SIGMA)
        dsdt = float(planck.dsignal_dtemperature(sp.temperature_k, response))
        s_bb = float(planck.signal(sp.temperature_k, response))
        ds_deps = sp.tau * (s_bb - sp.s_atm)
        sigma_eff = np.sqrt(
            sigma_s**2 + (dsdt * sp.temperature_sigma_k) ** 2 + (ds_deps * sigma_epsilon) ** 2
        )
        weights[i] = 1.0 / sigma_eff
    return weights


def fit_statistics(
    weighted_residuals: NDArray[np.float64],
    s_pred: NDArray[np.float64],
    s_meas: NDArray[np.float64],
    n_params: int,
) -> dict[str, float]:
    """χ², reduced χ² and its p value, Shapiro-Wilk, the runs test and Durbin-Watson."""
    n = len(weighted_residuals)
    dof = max(n - n_params, 1)
    chi2 = float(np.sum(weighted_residuals**2))
    sw_w, sw_p = float("nan"), float("nan")
    if n >= 3:
        shapiro = stats.shapiro(weighted_residuals)
        sw_w, sw_p = float(shapiro[0]), float(shapiro[1])
    signs = np.sign(s_meas - s_pred)
    signs = signs[signs != 0]
    n_pos = int(np.sum(signs > 0))
    n_neg = int(np.sum(signs < 0))
    n_total = n_pos + n_neg
    if n_pos > 0 and n_neg > 0 and n_total > 1:
        runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
        mu = 1 + 2 * n_pos * n_neg / n_total
        var = (2 * n_pos * n_neg * (2 * n_pos * n_neg - n_total)) / (n_total**2 * (n_total - 1))
        runs_z = (runs - mu) / np.sqrt(max(var, 1e-12))
        runs_p = float(2 * stats.norm.sf(abs(runs_z)))
    else:
        runs_z, runs_p = float("nan"), float("nan")
    resid = s_meas - s_pred
    dw = float(np.sum(np.diff(resid) ** 2) / max(np.sum(resid**2), 1e-12))
    return {
        "chi2": chi2,
        "reduced_chi2": chi2 / dof,
        "chi2_p_value": float(1 - stats.chi2.cdf(chi2, dof)),
        "shapiro_w": float(sw_w),
        "shapiro_p": float(sw_p),
        "runs_z": float(runs_z),
        "runs_p": float(runs_p),
        "durbin_watson": dw,
    }


@dataclass(frozen=True, eq=False)
class ModelFit:
    """One fitted model.

    Attributes:
        name: ``2p`` or ``3p``.
        params: The fitted constants, in covariance order.
        response: The factory constants with the fitted ones replaced.
        covariance: Covariance of ``params``.
        rms_counts: Unweighted rms of the signal residuals, counts.
        rms_kelvin: Rms of the recovered minus reference temperatures, K.
        statistics: :func:`fit_statistics` of the fit.
        weighted_residuals: The final pass's weighted residuals.
        passes: Weight passes made.
    """

    name: str
    params: tuple[str, ...]
    response: dict[str, float]
    covariance: NDArray[np.float64]
    rms_counts: float
    rms_kelvin: float
    statistics: dict[str, float]
    weighted_residuals: NDArray[np.float64]
    passes: int

    @property
    def sigma(self) -> NDArray[np.float64]:
        """1 sigma of each fitted constant."""
        return np.asarray(np.sqrt(np.diag(self.covariance)), dtype=np.float64)


def _fit_one(
    setpoints: Sequence[Setpoint],
    factory: Response,
    names: tuple[str, ...],
    epsilon: float,
    sigma_epsilon: float,
) -> ModelFit:
    t = np.array([sp.temperature_k for sp in setpoints])
    s = np.array([sp.signal for sp in setpoints])
    tau = np.array([sp.tau for sp in setpoints])
    s_atm = np.array([sp.s_atm for sp in setpoints])
    x0 = np.array([factory[k] for k in names])
    response = dict(factory)
    weights = effective_variance_weights(setpoints, response, sigma_epsilon)
    result: Any = None
    passes = 0
    for _ in range(MAX_PASSES):
        passes += 1

        def residuals(
            params: NDArray[np.float64], weights: NDArray[np.float64] = weights
        ) -> NDArray[np.float64]:
            trial = {**factory, **dict(zip(names, params, strict=True))}
            out: NDArray[np.float64] = (
                predicted_signal(t, trial, tau, s_atm, epsilon) - s
            ) * weights
            return out

        result = optimize.least_squares(residuals, x0, method="lm")
        x0 = result.x
        response = {**factory, **dict(zip(names, (float(v) for v in result.x), strict=True))}
        new = effective_variance_weights(setpoints, response, sigma_epsilon)
        converged = bool(np.allclose(new, weights, rtol=1e-10, atol=0.0))
        weights = new
        if converged:
            break
    n, p = len(setpoints), len(names)
    dof = max(n - p, 1)
    jac = result.jac
    s_sq = np.sum(result.fun**2) / dof
    try:
        cov = s_sq * np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    s_pred = predicted_signal(t, response, tau, s_atm, epsilon)
    s_bb = invert_signal(s, tau, s_atm, epsilon)
    t_rec = planck.temperature(s_bb, response)
    return ModelFit(
        name="",
        params=names,
        response=response,
        covariance=np.asarray(cov, dtype=np.float64),
        rms_counts=float(np.sqrt(np.mean((s_pred - s) ** 2))),
        rms_kelvin=float(np.sqrt(np.mean((t_rec - t) ** 2))),
        statistics=fit_statistics(result.fun, s_pred, s, p),
        weighted_residuals=np.asarray(result.fun, dtype=np.float64),
        passes=passes,
    )


def f_test(
    rss_reduced: float, rss_full: float, p_reduced: int, p_full: int, n_data: int
) -> dict[str, float]:
    """Does the fuller nested model fit significantly better?"""
    dp = p_full - p_reduced
    dof_full = max(n_data - p_full, 1)
    f_stat = ((rss_reduced - rss_full) / dp) / (rss_full / dof_full)
    return {
        "f_statistic": float(f_stat),
        "f_p_value": float(1 - stats.f.cdf(f_stat, dp, dof_full)),
        "df_numerator": dp,
        "df_denominator": dof_full,
    }


@dataclass(frozen=True, eq=False)
class BlackbodyFit:
    """The 2- and 3-parameter fits, the F-test and the chosen model.

    Attributes:
        models: ``{"2p": fit, "3p": fit}``.
        f_test: The nested F-test of 3p against 2p.
        recommended: The chosen model's name.
        epsilon: Cavity emissivity used.
        sigma_epsilon: Its 1 sigma.
        setpoints: The points fitted.
    """

    models: dict[str, ModelFit]
    f_test: dict[str, float]
    recommended: str
    epsilon: float
    sigma_epsilon: float
    setpoints: tuple[Setpoint, ...] = field(default_factory=tuple)

    @property
    def best(self) -> ModelFit:
        """The chosen model."""
        return self.models[self.recommended]

    def residual_counts(self, sp: Setpoint, model: str | None = None) -> float:
        """Measured minus predicted signal of a setpoint, counts."""
        fit = self.models[model or self.recommended]
        pred = predicted_signal(
            np.array([sp.temperature_k]), fit.response, sp.tau, sp.s_atm, self.epsilon
        )
        return float(sp.signal - pred[0])

    def residual_kelvin(self, sp: Setpoint, model: str | None = None) -> float:
        """Recovered minus reference temperature of a setpoint, K."""
        fit = self.models[model or self.recommended]
        return recovered_temperature_k(sp, fit.response, self.epsilon) - sp.temperature_k


def select_model(models: Mapping[str, ModelFit], test: Mapping[str, float]) -> str:
    """3p when the F-test's p is below 0.05, else 2p; rms decides when p is not finite."""
    p = float(test.get("f_p_value", float("nan")))
    if np.isfinite(p):
        return "3p" if p < F_TEST_ALPHA else "2p"
    return "3p" if models["3p"].rms_kelvin < models["2p"].rms_kelvin else "2p"


def fit(
    setpoints: Sequence[Setpoint],
    factory: Response,
    *,
    epsilon: float,
    sigma_epsilon: float,
) -> BlackbodyFit:
    """Fit both models to the setpoints and choose one.

    Args:
        setpoints: The fit points, in the order the runs test and Durbin-Watson
            read them (production: by temperature).
        factory: The camera's factory constants (``R1 R2 B F O`` and the
            atmosphere constants).
        epsilon: Cavity emissivity.
        sigma_epsilon: Its 1 sigma.
    """
    models = {}
    for name, params in MODELS.items():
        one = _fit_one(setpoints, factory, params, epsilon, sigma_epsilon)
        models[name] = ModelFit(
            name=name,
            params=one.params,
            response=one.response,
            covariance=one.covariance,
            rms_counts=one.rms_counts,
            rms_kelvin=one.rms_kelvin,
            statistics=one.statistics,
            weighted_residuals=one.weighted_residuals,
            passes=one.passes,
        )
    test = f_test(
        float(np.sum(models["2p"].weighted_residuals ** 2)),
        float(np.sum(models["3p"].weighted_residuals ** 2)),
        len(MODELS["2p"]),
        len(MODELS["3p"]),
        len(setpoints),
    )
    return BlackbodyFit(
        models=models,
        f_test=test,
        recommended=select_model(models, test),
        epsilon=epsilon,
        sigma_epsilon=sigma_epsilon,
        setpoints=tuple(setpoints),
    )


# The reference thermocouple


def type_s_seebeck_uv_per_c(t_c: Any) -> Any:
    """Seebeck coefficient of a Type S thermocouple at ``t_c`` °C, µV/°C."""
    d = np.polyder(np.poly1d(TYPE_S_C[::-1]))
    return 1000.0 * d(np.asarray(t_c, dtype=float))


def reference_correction_c(t_c: Any, offset_room_c: float, room_c: float) -> Any:
    """How much the reference thermocouple reads high at ``t_c`` °C.

    A fixed emf: ``offset_room_c`` at ``room_c``, scaled by the Seebeck
    coefficient.
    """
    return offset_room_c * type_s_seebeck_uv_per_c(room_c) / type_s_seebeck_uv_per_c(t_c)


# Image size


def image_size_factor(near: Setpoint, far: Setpoint, response: Response, epsilon: float) -> float:
    """Fraction of contrast a farther setpoint's signal sits below a nearer one's.

    ``far``'s signal is moved to ``near``'s reference temperature along
    ``response`` (the slope only); the factor is the difference over
    ``near``'s contrast ``S − s_atm``.
    """
    at_near = float(
        predicted_signal(np.array([near.temperature_k]), response, far.tau, far.s_atm, epsilon)[0]
    )
    at_far = float(
        predicted_signal(np.array([far.temperature_k]), response, far.tau, far.s_atm, epsilon)[0]
    )
    moved = far.signal + at_near - at_far  # production's operation order
    return (near.signal - moved) / (near.signal - near.s_atm)


__all__ = [
    "MODELS",
    "BlackbodyFit",
    "ModelFit",
    "Setpoint",
    "effective_variance_weights",
    "f_test",
    "fit",
    "fit_statistics",
    "image_size_factor",
    "invert_signal",
    "predicted_signal",
    "recovered_temperature_k",
    "reference_correction_c",
    "select_model",
    "type_s_seebeck_uv_per_c",
]
