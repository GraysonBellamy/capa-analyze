"""The fold mirror's reflectance from matched mirror and direct blackbody runs.

For each pair (the same cavity seen through the mirror and directly):

1. The direct run's signal is moved to the mirror run's reference temperature
   along the fitted response (the forward model's slope only).
2. Its contrast against the room, with the room term moved to the mirror
   run's room: ``c_d = (S_d,Tm − s_room,d) / τ_d + ε (s_room,d − s_room,m)``.
3. ``ρ = (S_m − s_room,m) / (τ_half² c_d)``, with ``τ_half`` the transmission
   of each of the mirror path's two halves.

Beside it, ``ρ_model`` takes the blackbody signal from the fitted response
instead of the direct run, and ``ρ_simple`` is the plain contrast ratio. The
pair's 1 sigma combines both runs' signal noise, their reference
thermocouples' scatter and the camera's day-to-day stability. The constant is
the weighted mean of the pairs at nominal setpoints of 300 °C and above, with
``σ = √(1/Σw + scatter² + (stability · ρ)²)``.

Production: capa-tools ``examples/calibrate_blackbody_bundles.py``
(``rho_for_pair`` and the mirror block of ``main``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from capa_analyze.methods.calibration.blackbody import Setpoint, predicted_signal
from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.radiometry.planck import Response

CAMERA_DAY_TO_DAY = 0.0015
"""Camera stability between the mirror and the direct session, fraction of contrast."""
HOT_SETPOINT_C = 300.0
"""Pairs at nominal setpoints from here up make the constant (production)."""


@dataclass(frozen=True, slots=True)
class PairRun:
    """One run of a mirror and direct pair.

    Attributes:
        setpoint: The run as a setpoint (its signal, reference, τ, s_atm).
        temporal_sigma: Standard deviation of its ROI mean over time, counts.
        reference_block_sigma: Scatter of its reference thermocouple's 20 s
            block means, K.
        tau_half: Transmission of half its path (mirror runs), else its τ.
    """

    setpoint: Setpoint
    temporal_sigma: float
    reference_block_sigma: float
    tau_half: float


@dataclass(frozen=True, slots=True)
class PairReflectance:
    """The reflectance of one pair.

    Attributes:
        mirror: The mirror run's label.
        direct: The direct run's label.
        setpoint_c: Nominal setpoint, °C.
        aoi_deg: Angle of incidence on the mirror, degrees.
        s_direct_at_t_mirror: The direct signal at the mirror run's temperature.
        shift_counts: How far it was moved, counts.
        rho_pair: Reflectance from the pair.
        rho_model: Reflectance with the blackbody signal from the fit.
        rho_simple: Plain contrast ratio.
        sigma_rho: 1 sigma of ``rho_pair``.
        slope_counts_per_k: The direct view's slope at the mirror run's temperature.
    """

    mirror: str
    direct: str
    setpoint_c: float
    aoi_deg: float | None
    s_direct_at_t_mirror: float
    shift_counts: float
    rho_pair: float
    rho_model: float
    rho_simple: float
    sigma_rho: float
    slope_counts_per_k: float


def pair_reflectance(
    mirror: PairRun,
    direct: PairRun,
    response: Response,
    epsilon: float,
    *,
    setpoint_c: float,
    aoi_deg: float | None = None,
    stability: float = CAMERA_DAY_TO_DAY,
) -> PairReflectance:
    """The reflectance of one mirror and direct pair."""
    sm, sd = mirror.setpoint, direct.setpoint

    def predicted(t_k: float) -> float:
        return float(predicted_signal(np.array([t_k]), response, sd.tau, sd.s_atm, epsilon)[0])

    shift = predicted(sm.temperature_k) - predicted(sd.temperature_k)
    s_d_at_tm = sd.signal + shift
    s_room_d, s_room_m = sd.s_atm, sm.s_atm
    contrast_d = (s_d_at_tm - s_room_d) / sd.tau + epsilon * (s_room_d - s_room_m)
    tau_h = mirror.tau_half
    rho_pair = (sm.signal - s_room_m) / (tau_h**2 * contrast_d)
    s_bb_fit = float(planck.signal(sm.temperature_k, response))
    rho_model = (sm.signal - s_room_m) / (tau_h**2 * epsilon * (s_bb_fit - s_room_m))
    rho_simple = (sm.signal - s_room_m) / (s_d_at_tm - s_room_m)
    dsdt = float(planck.dsignal_dtemperature(sm.temperature_k, response)) * sd.tau * epsilon
    sig_dt = np.hypot(mirror.reference_block_sigma, direct.reference_block_sigma)
    sig_s = np.hypot(mirror.temporal_sigma, direct.temporal_sigma)
    den = s_d_at_tm - s_room_m
    rel = np.sqrt((sig_s / den) ** 2 + (dsdt * sig_dt / den) ** 2 + stability**2)
    return PairReflectance(
        mirror=sm.label,
        direct=sd.label,
        setpoint_c=setpoint_c,
        aoi_deg=aoi_deg,
        s_direct_at_t_mirror=s_d_at_tm,
        shift_counts=shift,
        rho_pair=float(rho_pair),
        rho_model=float(rho_model),
        rho_simple=float(rho_simple),
        sigma_rho=float(rho_pair * rel),
        slope_counts_per_k=dsdt,
    )


@dataclass(frozen=True, slots=True)
class Reflectance:
    """The mirror constant.

    Attributes:
        rho: Weighted mean of the hot pairs.
        sigma_rho: Its 1 sigma.
        rho_all_points_weighted: Weighted mean of every pair.
        hot_scatter: Standard deviation of the hot pairs' values.
        pairs: Every pair.
    """

    rho: float
    sigma_rho: float
    rho_all_points_weighted: float
    hot_scatter: float
    pairs: tuple[PairReflectance, ...]


def reflectance(
    pairs: Sequence[PairReflectance],
    *,
    hot_from_c: float = HOT_SETPOINT_C,
    stability: float = CAMERA_DAY_TO_DAY,
) -> Reflectance:
    """The mirror constant from the pairs.

    Raises:
        ValueError: No pair is at or above ``hot_from_c``.
    """
    w = np.array([1 / p.sigma_rho**2 for p in pairs])
    rho_all = float(np.sum(w * np.array([p.rho_pair for p in pairs])) / w.sum())
    hot = [p for p in pairs if p.setpoint_c >= hot_from_c]
    if not hot:
        raise ValueError(f"no mirror pair at {hot_from_c:g} °C or above")
    wh = np.array([1 / p.sigma_rho**2 for p in hot])
    rho_hot = float(np.sum(wh * np.array([p.rho_pair for p in hot])) / wh.sum())
    scatter = float(np.std([p.rho_pair for p in hot]))
    sigma = float(np.sqrt((1 / wh.sum()) + scatter**2 + (rho_hot * stability) ** 2))
    return Reflectance(rho_hot, sigma, rho_all, scatter, tuple(pairs))


__all__ = [
    "CAMERA_DAY_TO_DAY",
    "PairReflectance",
    "PairRun",
    "Reflectance",
    "pair_reflectance",
    "reflectance",
]
