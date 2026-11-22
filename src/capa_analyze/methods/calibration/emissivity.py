"""Paint emissivity from a slug run: the mirror-path solve and its 1 sigma.

A copper slug with a painted face is heated with a thermocouple in it; the
camera sees the face through the fold mirror. At each thermocouple sample
the mirror path (``methods.radiometry.path``) is solved for the emissivity
that makes the slug's signal at its thermocouple temperature give the
measured signal, with the air and mirror temperatures, and so the
transmission of each half of the path, evaluated per sample.

The 1 sigma is a first-order (GUM) propagation of the ROI signal's standard
error, the slug and background thermocouples (special limits of error,
rectangular), the reflectance, the transmission (1 % of the distance), the
mirror and air temperatures and the humidity (numerical partials), and the
calibration's constants with their covariance. It takes one air and mirror
temperature, so a record is split into blocks (60 by default), each with
its own means. The cavity's surface temperatures add their own term, which
comes from the cavity field (research repo) as an input.

A row is valid when its emissivity is finite and the slug sits more than
55 K above the effective background.

Production: research repo ``scripts/mdh_tools/extract_emissivity.py``
(``chain_signals``, ``solve_eps``, ``blockwise_sigma``, the valid rule) and
capa-tools ``processing/emissivity.py`` (``solve_emissivity``,
``compute_emissivity``, ``compute_emissivity_uncertainty``,
``_sle_type_k_sigma``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.methods.radiometry.path import mirror_emissivity
from capa_analyze.methods.radiometry.planck import Response

MIN_DELTA_T_K = 55.0
"""A row is valid when the slug is this far above its background, K (production)."""
SIGMA_BLOCKS = 60
SIGMA_T_MIRR_K = 1.5
SIGMA_T_ATM_K = 1.0
SIGMA_RH_PERCENT = 2.0

FloatArray = NDArray[np.float64]


def sle_type_k_sigma(temperature_k: Any) -> Any:
    """1 sigma of a special-limits Type K thermocouple: ``max(1.1, 0.004 |t °C|) / √3``, K."""
    t_c = np.asarray(temperature_k, dtype=float) - 273.15
    return np.asarray(np.maximum(1.1, 0.004 * np.abs(t_c)) / np.sqrt(3))


def per_sample(
    s_tot: FloatArray,
    response: Response,
    *,
    t_obj_k: FloatArray,
    t_amb_k: FloatArray,
    t_atm_k: FloatArray,
    t_mirr_k: FloatArray,
    rho: float,
    rh_percent: float,
    distance_m: float,
) -> tuple[FloatArray, FloatArray]:
    """Emissivity of each sample, every environment term per sample.

    Returns:
        The emissivity and the half-path transmission of each sample.
    """
    hum = np.array([atmosphere.absolute_humidity(rh_percent, float(x)) for x in t_atm_k])
    tau = np.array([atmosphere.transmission(distance_m / 2, float(h), response) for h in hum])
    s_atm = np.asarray(planck.signal(t_atm_k, response), dtype=float)
    s_mirr = np.asarray(planck.signal(t_mirr_k, response), dtype=float)
    s_amb = np.asarray(planck.signal(t_amb_k, response), dtype=float)
    s_obj = np.asarray(planck.signal(t_obj_k, response), dtype=float)
    return mirror_emissivity(s_tot, s_atm, s_mirr, s_amb, s_obj, rho, tau), tau  # type: ignore[arg-type]


def constant_environment(
    s_tot: FloatArray,
    response: Response,
    *,
    t_obj_k: Any,
    t_amb_k: Any,
    t_atm_k: float,
    t_mirr_k: float,
    rho: float,
    rh_percent: float,
    distance_m: float,
) -> FloatArray:
    """Emissivity with one air and one mirror temperature (capa-tools ``compute_emissivity``)."""
    h = atmosphere.absolute_humidity(rh_percent, t_atm_k)
    tau = atmosphere.transmission(distance_m / 2, h, response)
    return mirror_emissivity(
        s_tot,
        planck.signal(t_atm_k, response),
        planck.signal(t_mirr_k, response),
        planck.signal(t_amb_k, response),
        planck.signal(t_obj_k, response),
        rho,
        tau,
    )


def gum_sigma(
    s_tot: FloatArray,
    sigma_s_tot: FloatArray,
    response: Response,
    *,
    t_obj_k: FloatArray,
    t_amb_k: FloatArray,
    t_atm_k: float,
    t_mirr_k: float,
    rho: float,
    rh_percent: float,
    distance_m: float,
    sigma_rho: float,
    sigma_t_mirr_k: float = SIGMA_T_MIRR_K,
    sigma_t_atm_k: float = SIGMA_T_ATM_K,
    sigma_rh_percent: float = SIGMA_RH_PERCENT,
    cal_params: Sequence[str] | None = None,
    cal_covariance: FloatArray | None = None,
) -> FloatArray:
    """First-order 1 sigma of the emissivity with one air and mirror temperature."""
    s_tot = np.asarray(s_tot, dtype=float)
    sigma_s_tot = np.asarray(sigma_s_tot, dtype=float)
    t_obj_k = np.asarray(t_obj_k, dtype=float)
    t_amb_k = np.asarray(t_amb_k, dtype=float)
    h = atmosphere.absolute_humidity(rh_percent, t_atm_k)
    tau = atmosphere.transmission(distance_m / 2, h, response)
    s_atm = float(planck.signal(t_atm_k, response))
    s_mirr = float(planck.signal(t_mirr_k, response))
    s_amb = np.asarray(planck.signal(t_amb_k, response), dtype=float)
    s_obj = np.asarray(planck.signal(t_obj_k, response), dtype=float)

    a = 1.0 - tau + tau * (1.0 - tau) * rho
    m = s_tot - s_atm * a - tau * (1.0 - rho) * s_mirr - tau**2 * rho * s_amb
    n = tau**2 * rho * (s_obj - s_amb)

    de_ds_tot = 1.0 / n
    de_ds_obj = -m / n**2 * tau**2 * rho
    sigma_s_obj = np.abs(np.asarray(planck.dsignal_dtemperature(t_obj_k, response))) * (
        sle_type_k_sigma(t_obj_k)
    )
    dm_ds_amb = -(tau**2) * rho
    dn_ds_amb = -(tau**2) * rho
    de_ds_amb = (dm_ds_amb * n - m * dn_ds_amb) / n**2
    sigma_s_amb = np.abs(np.asarray(planck.dsignal_dtemperature(t_amb_k, response))) * (
        sle_type_k_sigma(t_amb_k)
    )
    da_drho = tau * (1.0 - tau)
    dm_drho = -s_atm * da_drho + tau * s_mirr - tau**2 * s_amb
    dn_drho = tau**2 * (s_obj - s_amb)
    de_drho = (dm_drho * n - m * dn_drho) / n**2

    dtau = tau * 0.01
    tau_hi, tau_lo = tau + dtau, tau - dtau
    a_hi = 1.0 - tau_hi + tau_hi * (1.0 - tau_hi) * rho
    a_lo = 1.0 - tau_lo + tau_lo * (1.0 - tau_lo) * rho
    m_hi = s_tot - s_atm * a_hi - tau_hi * (1.0 - rho) * s_mirr - tau_hi**2 * rho * s_amb
    m_lo = s_tot - s_atm * a_lo - tau_lo * (1.0 - rho) * s_mirr - tau_lo**2 * rho * s_amb
    n_hi = tau_hi**2 * rho * (s_obj - s_amb)
    n_lo = tau_lo**2 * rho * (s_obj - s_amb)
    de_dtau = (m_hi / n_hi - m_lo / n_lo) / (2.0 * dtau)
    tau_d_hi = atmosphere.transmission(distance_m / 2 * 1.01, h, response)
    tau_d_lo = atmosphere.transmission(distance_m / 2 * 0.99, h, response)
    sigma_tau = abs(tau_d_hi - tau_d_lo) / 2.0

    def eps_at(t_atm: float, t_mirr: float, rh: float, resp: Response = response) -> FloatArray:
        return np.asarray(
            constant_environment(
                s_tot,
                resp,
                t_obj_k=t_obj_k,
                t_amb_k=t_amb_k,
                t_atm_k=t_atm,
                t_mirr_k=t_mirr,
                rho=rho,
                rh_percent=rh,
                distance_m=distance_m,
            ),
            dtype=float,
        )

    dt_k, drh = 0.5, 0.5
    de_dt_mirr = (
        eps_at(t_atm_k, t_mirr_k + dt_k, rh_percent) - eps_at(t_atm_k, t_mirr_k - dt_k, rh_percent)
    ) / (2.0 * dt_k)
    de_dt_atm = (
        eps_at(t_atm_k + dt_k, t_mirr_k, rh_percent) - eps_at(t_atm_k - dt_k, t_mirr_k, rh_percent)
    ) / (2.0 * dt_k)
    de_drh = (
        eps_at(t_atm_k, t_mirr_k, rh_percent + drh) - eps_at(t_atm_k, t_mirr_k, rh_percent - drh)
    ) / (2.0 * drh)
    var = (
        de_ds_tot**2 * sigma_s_tot**2
        + de_ds_obj**2 * sigma_s_obj**2
        + de_ds_amb**2 * sigma_s_amb**2
        + de_drho**2 * sigma_rho**2
        + de_dtau**2 * sigma_tau**2
        + de_dt_mirr**2 * sigma_t_mirr_k**2
        + de_dt_atm**2 * sigma_t_atm_k**2
        + de_drh**2 * sigma_rh_percent**2
    )
    if cal_params is not None and cal_covariance is not None:
        cov = np.asarray(cal_covariance, dtype=float)
        jac = np.zeros((len(s_tot), len(cal_params)))
        for i, name in enumerate(cal_params):
            p0 = response[name]
            dp = max(float(np.sqrt(cov[i, i])) * 0.01, abs(p0) * 1e-6)
            hi = {**response, name: p0 + dp}
            lo = {**response, name: p0 - dp}
            jac[:, i] = (
                eps_at(t_atm_k, t_mirr_k, rh_percent, hi)
                - eps_at(t_atm_k, t_mirr_k, rh_percent, lo)
            ) / (2.0 * dp)
        var = var + np.sum((jac @ cov) * jac, axis=1)
    return np.asarray(np.sqrt(var), dtype=np.float64)


def blockwise_sigma(
    s_tot: FloatArray,
    sigma_s_tot: FloatArray,
    response: Response,
    *,
    t_obj_k: FloatArray,
    t_amb_k: FloatArray,
    t_atm_k: FloatArray,
    t_mirr_k: FloatArray,
    rho: float,
    rh_percent: float,
    distance_m: float,
    sigma_rho: float,
    blocks: int = SIGMA_BLOCKS,
    **kwargs: Any,
) -> FloatArray:
    """:func:`gum_sigma` over a record whose air and mirror temperatures move.

    The record is split into ``blocks`` contiguous pieces (``np.array_split``),
    each with the mean air and mirror temperature of its samples.
    """
    sigma = np.empty_like(np.asarray(s_tot, dtype=float))
    for idx in np.array_split(np.arange(len(sigma)), blocks):
        if idx.size == 0:
            continue
        sigma[idx] = gum_sigma(
            np.asarray(s_tot)[idx],
            np.asarray(sigma_s_tot)[idx],
            response,
            t_obj_k=np.asarray(t_obj_k)[idx],
            t_amb_k=np.asarray(t_amb_k)[idx],
            t_atm_k=float(np.mean(np.asarray(t_atm_k)[idx])),
            t_mirr_k=float(np.mean(np.asarray(t_mirr_k)[idx])),
            rho=rho,
            rh_percent=rh_percent,
            distance_m=distance_m,
            sigma_rho=sigma_rho,
            **kwargs,
        )
    return sigma


def valid_rows(
    eps: FloatArray, t_obj_k: FloatArray, t_amb_k: FloatArray, min_delta_k: float = MIN_DELTA_T_K
) -> NDArray[np.bool_]:
    """Rows a lookup may use: finite emissivity, slug ``min_delta_k`` above its background."""
    return np.asarray(np.isfinite(eps) & ((t_obj_k - t_amb_k) > min_delta_k), dtype=np.bool_)


__all__ = [
    "MIN_DELTA_T_K",
    "SIGMA_BLOCKS",
    "blockwise_sigma",
    "constant_environment",
    "gum_sigma",
    "per_sample",
    "sle_type_k_sigma",
    "valid_rows",
]
