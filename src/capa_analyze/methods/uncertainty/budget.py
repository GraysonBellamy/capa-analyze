"""The emissivity curve's uncertainty, split into shared and independent parts.

The published ``eps_1sigma`` of each extraction row is a first-order (GUM)
budget of the emissivity measurement. Three of its roots are shared with the
forward solve of every run (the mirror reflectance, the path length through
the transmission, and the camera response constants); the Monte Carlo draws
those once and uses them on both sides. The rest is independent of the
application:

    σ_ind² = σ_pub² − v_ρ − v_τ − v_cal          (clamped at 0)

and its smooth part, the calibration thermocouple's, is kept apart from the
residual (``σ_tc`` and ``σ_rest``), each binned like the lookup (median per
bin).

Production: ``scripts/capa_ir_uncertainty/emis_budget.py`` (``gum_components``
and the partition), with capa-tools ``compute_emissivity`` and
``_sle_type_k_sigma``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.methods.radiometry.emissivity import Extraction
from capa_analyze.methods.radiometry.path import mirror_emissivity
from capa_analyze.methods.radiometry.planck import Response

Array = NDArray[np.float64]


def type_k_sigma(temperature_k: Any) -> Array:
    """1 sigma of a special-limits type K thermocouple, K.

    ASTM E230 special limits ``max(1.1 °C, 0.4 %)`` taken as a rectangular
    distribution (divided by √3).
    """
    t_c = np.asarray(temperature_k, dtype=float) - 273.15
    limit = np.maximum(1.1, 0.004 * np.abs(t_c))
    return np.asarray(limit / np.sqrt(3))


def extract(
    s_tot: Array,
    response: Response,
    *,
    t_atm_k: float,
    t_amb_k: Any,
    t_mirr_k: float,
    t_obj_k: Any,
    rho: float,
    rh_percent: float,
    distance_m: float,
) -> Array:
    """Emissivity of each row under a full set of conditions (capa-tools ``compute_emissivity``)."""
    h = atmosphere.absolute_humidity(rh_percent, t_atm_k)
    tau = atmosphere.transmission(distance_m / 2, h, response)
    s_atm = planck.signal(t_atm_k, response)
    s_amb = planck.signal(t_amb_k, response)
    s_mirr = planck.signal(t_mirr_k, response)
    s_obj = planck.signal(t_obj_k, response)
    return mirror_emissivity(s_tot, s_atm, s_mirr, s_amb, s_obj, rho, tau)


@dataclass(frozen=True, slots=True)
class ReflectedSigmas:
    """1 sigma of the extraction's reflected states (production's defaults)."""

    t_mirr_k: float = 1.5
    t_atm_k: float = 1.0
    rh_percent: float = 2.0
    distance_fraction: float = 0.01


def components(
    ex: Extraction,
    response: Response,
    fitted: Sequence[str],
    covariance: Array,
    sigma_rho: float,
    sigmas: ReflectedSigmas | None = None,
) -> dict[str, Array]:
    """Per-kept-row variances of the extracted emissivity, by root.

    Keys: ``tobj``, ``tamb``, ``rho``, ``tau``, ``tmirr``, ``tatm``, ``rh``, ``cal``.
    """
    sg = sigmas or ReflectedSigmas()
    s_tot = ex.s_raw[ex.keep]
    t_obj = ex.t_tc[ex.keep]
    t_amb = ex.t_amb_kept
    cal = response
    h = atmosphere.absolute_humidity(ex.rh, ex.t_atm)
    tau = atmosphere.transmission(ex.distance / 2, h, cal)
    rho = ex.rho

    s_atm = float(planck.signal(ex.t_atm, cal))
    s_mirr = float(planck.signal(ex.t_mirr, cal))
    s_amb = np.asarray(planck.signal(t_amb, cal), dtype=float)
    s_obj = np.asarray(planck.signal(t_obj, cal), dtype=float)

    a = 1.0 - tau + tau * (1.0 - tau) * rho
    m = s_tot - s_atm * a - tau * (1.0 - rho) * s_mirr - tau**2 * rho * s_amb
    n = tau**2 * rho * (s_obj - s_amb)

    v: dict[str, Array] = {}
    de_ds_obj = -m / n**2 * tau**2 * rho
    ds_obj_dt = np.asarray(planck.dsignal_dtemperature(t_obj, cal), dtype=float)
    v["tobj"] = (de_ds_obj * ds_obj_dt * type_k_sigma(t_obj)) ** 2

    de_ds_amb = (-(tau**2) * rho * n - m * -(tau**2) * rho) / n**2
    ds_amb_dt = np.asarray(planck.dsignal_dtemperature(t_amb, cal), dtype=float)
    v["tamb"] = (de_ds_amb * ds_amb_dt * type_k_sigma(t_amb)) ** 2

    da_drho = tau * (1.0 - tau)
    dm_drho = -s_atm * da_drho + tau * s_mirr - tau**2 * s_amb
    dn_drho = tau**2 * (s_obj - s_amb)
    de_drho = (dm_drho * n - m * dn_drho) / n**2
    v["rho"] = (de_drho * sigma_rho) ** 2

    dtau = tau * 0.01
    tau_hi, tau_lo = tau + dtau, tau - dtau
    a_hi = 1.0 - tau_hi + tau_hi * (1.0 - tau_hi) * rho
    a_lo = 1.0 - tau_lo + tau_lo * (1.0 - tau_lo) * rho
    m_hi = s_tot - s_atm * a_hi - tau_hi * (1.0 - rho) * s_mirr - tau_hi**2 * rho * s_amb
    m_lo = s_tot - s_atm * a_lo - tau_lo * (1.0 - rho) * s_mirr - tau_lo**2 * rho * s_amb
    n_hi = tau_hi**2 * rho * (s_obj - s_amb)
    n_lo = tau_lo**2 * rho * (s_obj - s_amb)
    de_dtau = (m_hi / n_hi - m_lo / n_lo) / (2.0 * dtau)
    tau_d_hi = atmosphere.transmission(ex.distance / 2 * 1.01, h, cal)
    tau_d_lo = atmosphere.transmission(ex.distance / 2 * 0.99, h, cal)
    sigma_tau = abs(tau_d_hi - tau_d_lo) / 2.0
    v["tau"] = (de_dtau * sigma_tau) ** 2

    def eps_at(t_atm_v: float, t_mirr_v: float, rh_v: float) -> Array:
        return extract(
            s_tot,
            cal,
            t_atm_k=t_atm_v,
            t_amb_k=t_amb,
            t_mirr_k=t_mirr_v,
            t_obj_k=t_obj,
            rho=rho,
            rh_percent=rh_v,
            distance_m=ex.distance,
        )

    dt_k, drh = 0.5, 0.5
    de_dt_mirr = (
        eps_at(ex.t_atm, ex.t_mirr + dt_k, ex.rh) - eps_at(ex.t_atm, ex.t_mirr - dt_k, ex.rh)
    ) / (2 * dt_k)
    de_dt_atm = (
        eps_at(ex.t_atm + dt_k, ex.t_mirr, ex.rh) - eps_at(ex.t_atm - dt_k, ex.t_mirr, ex.rh)
    ) / (2 * dt_k)
    de_drh = (
        eps_at(ex.t_atm, ex.t_mirr, ex.rh + drh) - eps_at(ex.t_atm, ex.t_mirr, ex.rh - drh)
    ) / (2 * drh)
    v["tmirr"] = (de_dt_mirr * sg.t_mirr_k) ** 2
    v["tatm"] = (de_dt_atm * sg.t_atm_k) ** 2
    v["rh"] = (de_drh * sg.rh_percent) ** 2

    jac = np.zeros((len(s_tot), len(fitted)))
    for i, name in enumerate(fitted):
        p0 = cal[name]
        sigma_i = float(np.sqrt(covariance[i, i]))
        dp = max(sigma_i * 0.01, abs(p0) * 1e-6)
        cal_hi = dict(cal)
        cal_hi[name] = p0 + dp
        cal_lo = dict(cal)
        cal_lo[name] = p0 - dp
        e_hi = extract(
            s_tot,
            cal_hi,
            t_atm_k=ex.t_atm,
            t_amb_k=t_amb,
            t_mirr_k=ex.t_mirr,
            t_obj_k=t_obj,
            rho=rho,
            rh_percent=ex.rh,
            distance_m=ex.distance,
        )
        e_lo = extract(
            s_tot,
            cal_lo,
            t_atm_k=ex.t_atm,
            t_amb_k=t_amb,
            t_mirr_k=ex.t_mirr,
            t_obj_k=t_obj,
            rho=rho,
            rh_percent=ex.rh,
            distance_m=ex.distance,
        )
        jac[:, i] = (np.asarray(e_hi) - np.asarray(e_lo)) / (2 * dp)
    v["cal"] = np.sum((jac @ covariance) * jac, axis=1)
    return v


@dataclass(frozen=True, eq=False)
class CurveBudget:
    """The binned partition of the curve's uncertainty.

    Attributes:
        t_k: Bin temperatures, K (the lookup's).
        sig_pub: Published 1 sigma (median per bin).
        sig_shared: Shared part.
        sig_ind: Independent part.
        sig_tc: Its smooth (calibration thermocouple) part.
        sig_rest: The rest of it.
        clamped: Rows whose independent variance came out negative and was clamped.
    """

    t_k: Array
    sig_pub: Array
    sig_shared: Array
    sig_ind: Array
    sig_tc: Array
    sig_rest: Array
    clamped: int


def partition(ex: Extraction, v: dict[str, Array]) -> CurveBudget:
    """Split the published uncertainty with :func:`components`' variances."""
    sig_pub = ex.sig_pub[ex.keep]
    var_shared = v["rho"] + v["tau"] + v["cal"]
    var_ind = sig_pub**2 - var_shared
    clamped = int((var_ind < 0).sum())
    var_ind = np.clip(var_ind, 0.0, None)
    var_tc = np.minimum(v["tobj"], var_ind)
    var_rest = var_ind - var_tc
    c = ex.curve
    return CurveBudget(
        t_k=c.t_k,
        sig_pub=c.bin_values(sig_pub),
        sig_shared=c.bin_values(np.sqrt(var_shared)),
        sig_ind=c.bin_values(np.sqrt(var_ind)),
        sig_tc=c.bin_values(np.sqrt(var_tc)),
        sig_rest=c.bin_values(np.sqrt(var_rest)),
        clamped=clamped,
    )


__all__ = [
    "CurveBudget",
    "ReflectedSigmas",
    "components",
    "extract",
    "partition",
    "type_k_sigma",
]
