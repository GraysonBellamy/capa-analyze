"""A first-order budget through the same chain, for quick looks.

The same roots and groups as the Monte Carlo (:mod:`.montecarlo`), but each
root moves by ±1 sigma once and the change in temperature is taken as its
first-order contribution (central difference), added in quadrature within a
group. Correlated response constants move along the Cholesky directions of
their covariance, so the covariance is kept exactly at first order; shared
roots move the re-extracted curve and the forward solve together, so the
calibration closure's cancellation is kept too. The independent per-bin part
of the curve enters through the curve's interpolation weights at each frame's
temperature.

About 40 solves instead of 4 800: seconds, not minutes. It agrees with the
Monte Carlo where the chain is close to linear over ±1 sigma; the Monte Carlo
stays the reference (``standard`` and ``production`` use it).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.radiometry import atmosphere
from capa_analyze.methods.radiometry.background import BandMove
from capa_analyze.methods.uncertainty.budget import type_k_sigma
from capa_analyze.methods.uncertainty.montecarlo import McInputs, McResult, _forward, _tau

Array = NDArray[np.float64]


def _interp_weights(t: Array, nodes: Array) -> tuple[NDArray[np.intp], Array]:
    """Index of the lower node and the upper node's weight, per value (ends clamped)."""
    idx = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, nodes.size - 2)
    span = nodes[idx + 1] - nodes[idx]
    w = np.clip((t - nodes[idx]) / span, 0.0, 1.0)
    return idx, np.where(np.isfinite(w), w, 0.0)


def run(inp: McInputs) -> McResult:
    """First-order budget of every frame.

    Returns:
        The same fields as the Monte Carlo.
    """
    a = inp.atmosphere
    cal = inp.response
    ex = inp.extraction
    curve_t = inp.budget.t_k
    curve_e = ex.curve.eps
    rho0, dist0 = inp.rho, inp.distance_m
    tau0 = _tau(dist0, a.rh_percent, a.t_atm_k, cal)
    model = inp.background()
    h_cal = atmosphere.absolute_humidity(ex.rh, ex.t_atm)

    def fwd(
        *,
        s_raw: Array | None = None,
        t_wall: Array | None = None,
        response: dict[str, float] | None = None,
        rho: float = rho0,
        tau: float = tau0,
        curve: Array | None = None,
        t_atm: float = a.t_atm_k,
        t_mirr: float = a.t_mirr_k,
        d_band: BandMove = 0.0,
    ) -> Array:
        t, _ = _forward(
            inp,
            model,
            inp.s_raw if s_raw is None else s_raw,
            inp.t_wall_k if t_wall is None else t_wall,
            dict(cal) if response is None else response,
            rho,
            tau,
            curve_e if curve is None else curve,
            t_atm,
            t_mirr,
            d_band,
        )
        return t

    t_nom, eps_nom = _forward(
        inp, model, inp.s_raw, inp.t_wall_k, dict(cal), rho0, tau0, curve_e, a.t_atm_k, a.t_mirr_k
    )
    de = 0.003
    dt_deps = (fwd(curve=curve_e + de) - fwd(curve=curve_e - de)) / (2 * de)

    def half(hi: Array, lo: Array) -> Array:
        return np.asarray(0.5 * (hi - lo), dtype=float)

    # Shared roots: along each Cholesky direction, rho and distance.
    chol = np.linalg.cholesky(inp.covariance)
    shared_terms: list[Array] = []
    direct_terms: list[Array] = []
    for j in range(chol.shape[1]):
        moves = []
        for sign in (1.0, -1.0):
            ck = dict(cal)
            for i, name in enumerate(inp.fitted):
                ck[name] = cal[name] + sign * chol[i, j]
            tau_cal = atmosphere.transmission(dist0 / 2, h_cal, ck)
            shift = ex.shared_shift(ck, rho0, tau_cal)
            moves.append((ck, shift))
        (c_hi, s_hi), (c_lo, s_lo) = moves
        shared_terms.append(
            half(fwd(response=c_hi, curve=curve_e + s_hi), fwd(response=c_lo, curve=curve_e + s_lo))
        )
        direct_terms.append(half(fwd(response=c_hi), fwd(response=c_lo)))
    for sign_moves in ((inp.sigma_rho, 0.0), (0.0, inp.sigma_distance_fraction)):
        d_rho, d_frac = sign_moves
        res_s, res_d = [], []
        for sign in (1.0, -1.0):
            rho_k = rho0 + sign * d_rho
            dist_k = dist0 * (1 + sign * d_frac)
            tau_cal = atmosphere.transmission(dist_k / 2, h_cal, cal)
            shift = ex.shared_shift(dict(cal), rho_k, tau_cal)
            tau_k = _tau(dist_k, a.rh_percent, a.t_atm_k, cal)
            res_s.append(fwd(rho=rho_k, tau=tau_k, curve=curve_e + shift))
            res_d.append(fwd(rho=rho_k, tau=tau_k))
        shared_terms.append(half(*res_s))
        direct_terms.append(half(*res_d))
    sigma_shared = np.sqrt(np.sum(np.square(shared_terms), axis=0))
    sigma_direct = np.sqrt(np.sum(np.square(direct_terms), axis=0))

    # Independent curve part: the smooth thermocouple term and the per-bin rest.
    sig_tc_at = np.interp(t_nom, curve_t, inp.budget.sig_tc)
    idx, w = _interp_weights(t_nom, curve_t)
    rest = inp.budget.sig_rest
    rest_var = ((1 - w) * rest[idx]) ** 2 + (w * rest[idx + 1]) ** 2
    sigma_emis = np.abs(dt_deps) * np.sqrt(sig_tc_at**2 + rest_var)

    # Spatial.
    sigma_spatial = np.abs(half(fwd(s_raw=inp.s_raw + inp.sem), fwd(s_raw=inp.s_raw - inp.sem)))

    # Reflected states of the run.
    sig_wall = np.asarray(type_k_sigma(inp.t_wall_k), dtype=float)
    refl = [
        half(
            fwd(
                t_atm=a.t_atm_k + a.sigma_t_atm_k,
                tau=_tau(dist0, a.rh_percent, a.t_atm_k + a.sigma_t_atm_k, cal),
            ),
            fwd(
                t_atm=a.t_atm_k - a.sigma_t_atm_k,
                tau=_tau(dist0, a.rh_percent, a.t_atm_k - a.sigma_t_atm_k, cal),
            ),
        ),
        half(fwd(t_mirr=a.t_mirr_k + a.sigma_t_mirr_k), fwd(t_mirr=a.t_mirr_k - a.sigma_t_mirr_k)),
        half(
            fwd(tau=_tau(dist0, a.rh_percent + a.sigma_rh_percent, a.t_atm_k, cal)),
            fwd(tau=_tau(dist0, max(a.rh_percent - a.sigma_rh_percent, 0.5), a.t_atm_k, cal)),
        ),
        half(fwd(t_wall=inp.t_wall_k + sig_wall), fwd(t_wall=inp.t_wall_k - sig_wall)),
    ]
    if inp.band_kinds:
        # Each input of the band table's shifts on its own: a normal one at ±1 sigma,
        # a uniform one (its draw 0 to 1) by its standard deviation, 1/√12 of its range.
        n = len(inp.band_kinds)
        for i, kind in enumerate(inp.band_kinds):
            up = tuple(1.0 if j == i else 0.0 for j in range(n))
            if kind == "normal":
                down = tuple(-1.0 if j == i else 0.0 for j in range(n))
                refl.append(half(fwd(d_band=up), fwd(d_band=down)))
            else:
                flat = (fwd(d_band=up) - fwd(d_band=(0.0,) * n)) / np.sqrt(12.0)
                refl.append(np.asarray(flat, dtype=float))
    elif inp.sigma_band_k:
        refl.append(half(fwd(d_band=inp.sigma_band_k), fwd(d_band=-inp.sigma_band_k)))
    sigma_reflected = np.sqrt(np.sum(np.square(refl), axis=0))

    scale = inp.camera_state
    sigma_camera = np.abs(half(fwd(curve=curve_e * (1 + scale)), fwd(curve=curve_e * (1 - scale))))
    lof = inp.lack_of_fit_k
    total_sq = sigma_shared**2 + sigma_emis**2 + sigma_spatial**2 + sigma_reflected**2
    sigma_total_no_camera = np.sqrt(total_sq + lof**2)
    sigma_total = np.hypot(sigma_total_no_camera, sigma_camera)
    sig_pub_at = np.interp(t_nom, curve_t, inp.budget.sig_pub)
    sigma_naive = np.sqrt(
        sigma_direct**2
        + (dt_deps * sig_pub_at) ** 2
        + sigma_spatial**2
        + sigma_reflected**2
        + sigma_camera**2
        + lof**2
    )
    beyond = (t_nom > curve_t[-1]) | (t_nom < curve_t[0])
    return McResult(
        t_nom=t_nom,
        eps_nom=eps_nom,
        sigma_total=sigma_total,
        sigma_total_no_camera=sigma_total_no_camera,
        sigma_camera=sigma_camera,
        sigma_shared=sigma_shared,
        sigma_emis_ind=sigma_emis,
        sigma_spatial=sigma_spatial,
        sigma_reflected=sigma_reflected,
        sigma_naive=sigma_naive,
        beyond_lookup=np.asarray(beyond, dtype=np.bool_),
        dt_deps=dt_deps,
    )


__all__ = ["run"]
