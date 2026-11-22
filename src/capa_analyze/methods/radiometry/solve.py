"""Object temperature with an emissivity that depends on temperature.

The mirror path is inverted for the object signal with a guessed ε, the
signal is turned into a temperature, ε is read from the lookup at that
temperature, and the loop repeats until ε stops moving. Production has two
loops, kept as two functions:

- :func:`solve_each` (pass 1, the intermediate stage): every frame on its own,
  ε starts at 1.0, stops when ``|Δε| < 1e-3``, at most 10 rounds.
- :func:`solve_together` (the production nominal and every Monte Carlo
  draw): all frames at once, ε starts at 1.0, stops when the largest
  ``|Δε|`` over all frames is under 1e-6, at most 80 rounds. A background
  that depends on the sample temperature is updated each round.

Both end with one more inversion at the final ε. Arrays are kelvin and
counts. Production: ``pass1_capture.py`` (``solve_t``) and ``mc_sigma.py``
(``forward_T``).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.radiometry.path import mirror_object_signal
from capa_analyze.methods.radiometry.planck import Response

Background = Callable[[NDArray[np.float64]], NDArray[np.float64]]
"""``background(sample_temperature_k) -> effective background temperature_k`` per frame."""


def solve_each(
    s_tot: NDArray[np.float64],
    s_atm: float,
    s_mirr: float,
    s_amb: NDArray[np.float64],
    rho: float,
    tau: float,
    response: Response,
    curve_t: NDArray[np.float64],
    curve_e: NDArray[np.float64],
    *,
    eps0: float = 1.0,
    tol: float = 1e-3,
    max_iter: int = 10,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each frame's own fixed point (production's pass-1 loop).

    Args:
        s_tot: Signal at the camera per frame, counts.
        s_atm: Signal of the air temperature, counts.
        s_mirr: Signal of the mirror temperature, counts.
        s_amb: Signal of the background per frame, counts.
        rho: Mirror reflectance.
        tau: Segment transmission.
        response: Camera response.
        curve_t: Lookup temperatures, K.
        curve_e: Lookup emissivities.
        eps0: Starting emissivity.
        tol: A frame stops when its ε moves less than this.
        max_iter: Rounds at most.

    Returns:
        Temperature (K) and the emissivity used, per frame.
    """
    s_tot = np.asarray(s_tot, dtype=np.float64)
    s_amb = np.broadcast_to(np.asarray(s_amb, dtype=np.float64), s_tot.shape)
    eps = np.full(s_tot.shape, eps0)
    active = np.ones(s_tot.shape, dtype=bool)
    for _ in range(max_iter):
        if not active.any():
            break
        idx = np.flatnonzero(active)
        s_obj = mirror_object_signal(s_tot[idx], s_atm, s_mirr, s_amb[idx], rho, eps[idx], tau)
        with np.errstate(invalid="ignore"):
            t = np.asarray(planck.temperature(s_obj, response), dtype=np.float64)
        eps_new = np.interp(t, curve_t, curve_e)
        with np.errstate(invalid="ignore"):
            done = np.abs(eps_new - eps[idx]) < tol
        eps[idx] = eps_new
        active[idx[done]] = False
    s_obj = mirror_object_signal(s_tot, s_atm, s_mirr, s_amb, rho, eps, tau)
    with np.errstate(invalid="ignore"):
        t_final = np.asarray(planck.temperature(s_obj, response), dtype=np.float64)
    return t_final, eps


def solve_together(
    s_tot: NDArray[np.float64],
    t_amb_k: NDArray[np.float64],
    response: Response,
    rho: float,
    tau: float,
    curve_t: NDArray[np.float64],
    curve_e: NDArray[np.float64],
    t_atm_k: float,
    t_mirr_k: float,
    background: Background | None = None,
    *,
    tol: float = 1e-6,
    max_iter: int = 80,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """All frames' fixed point together (production's nominal and draws).

    Args:
        s_tot: Signal at the camera per frame, counts.
        t_amb_k: Background temperature per frame before the first round, K
            (production: the inner wall).
        response: Camera response.
        rho: Mirror reflectance.
        tau: Segment transmission.
        curve_t: Lookup temperatures, K.
        curve_e: Lookup emissivities.
        t_atm_k: Air temperature, K.
        t_mirr_k: Mirror temperature, K.
        background: Updates the background from the current temperature each
            round, or None to keep ``t_amb_k``.
        tol: Stop when the largest ε change over all frames is under this.
        max_iter: Rounds at most.

    Returns:
        Temperature (K) and the emissivity used, per frame.
    """
    s_atm = float(planck.signal(t_atm_k, response))
    s_mirr = float(planck.signal(t_mirr_k, response))
    s_amb = np.asarray(planck.signal(t_amb_k, response), dtype=float)
    eps = np.ones_like(s_tot)
    for _ in range(max_iter):
        s_obj = mirror_object_signal(s_tot, s_atm, s_mirr, s_amb, rho, eps, tau)
        with np.errstate(invalid="ignore"):
            t = np.asarray(planck.temperature(s_obj, response), dtype=float)
        if background is not None:
            s_amb = np.asarray(planck.signal(background(t), response), dtype=float)
        eps_new = np.interp(t, curve_t, curve_e)
        if np.nanmax(np.abs(eps_new - eps)) < tol:
            eps = eps_new
            break
        eps = eps_new
    s_obj = mirror_object_signal(s_tot, s_atm, s_mirr, s_amb, rho, eps, tau)
    with np.errstate(invalid="ignore"):
        t_final = np.asarray(planck.temperature(s_obj, response), dtype=float)
    return t_final, eps


__all__ = ["Background", "solve_each", "solve_together"]
