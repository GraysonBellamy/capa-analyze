"""NI 9214 corrections, removed in the emf domain.

The module reads every thermocouple high by a cold-junction error (an ice
point read +0.43 °C), the fixed emf ``ΔT_cj · S(22 °C)`` of the channel's type;
in high-speed timing mode each channel also carries a fixed positive offset.
A reading is corrected as ``T = E⁻¹(E(T) − offset)``, with ``E`` the NIST
ITS-90 reference function and ``E⁻¹`` interpolated on a 0.005 °C table.
Readings outside the reference function's range pass unchanged. Not for the
heater controller, which is not on the NI module.

Production: ``scripts/gas_temp_tools/daq_offsets.py`` of the research repo.
"""

from __future__ import annotations

from functools import cache
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

TcType = Literal["K", "S"]
TimingMode = Literal["high-resolution", "high-speed"]

# NIST ITS-90 reference functions, E in mV, t in °C.
_CK = [
    -0.176004136860e-01,
    0.389212049750e-01,
    0.185587700320e-04,
    -0.994575928740e-07,
    0.318409457190e-09,
    -0.560728448890e-12,
    0.560750590590e-15,
    -0.320207200030e-18,
    0.971511471520e-22,
    -0.121047212750e-25,
]
_AK = (0.118597600000e00, -0.118343200000e-03, 0.126968600000e03)
_CS = [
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
_RANGE_C = {"K": (0.0, 1372.0), "S": (-50.0, 1064.18)}


def emf_mv(tc_type: str, t_c: Any) -> NDArray[np.float64]:
    """Reference emf of a thermocouple type at ``t_c`` (°C), mV."""
    t = np.asarray(t_c, float)
    if tc_type == "K":
        return np.asarray(
            np.polyval(_CK[::-1], t) + _AK[0] * np.exp(_AK[1] * (t - _AK[2]) ** 2), dtype=float
        )
    if tc_type == "S":
        return np.asarray(np.polyval(_CS[::-1], t), dtype=float)
    raise ValueError(f"unsupported thermocouple type {tc_type!r}")


@cache
def _table(tc_type: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lo, hi = _RANGE_C[tc_type]
    t = np.arange(lo, hi, 0.005)
    return t, emf_mv(tc_type, t)


def seebeck_uv(tc_type: str, t_c: float) -> float:
    """Seebeck coefficient of the reference function at ``t_c`` (°C), µV/K."""
    return float((emf_mv(tc_type, t_c + 0.01) - emf_mv(tc_type, t_c - 0.01)) / 0.02 * 1e3)


def shift_temperature(t_k: Any, tc_type: str, offset_uv: float) -> NDArray[np.float64]:
    """Remove an emf offset (µV) from temperatures (K).

    Values outside the reference function's range (open channels, bad samples)
    pass unchanged.
    """
    t = np.asarray(t_k, float)
    t_grid, e_grid = _table(tc_type)
    lo, hi = _RANGE_C[tc_type]
    t_c = t - 273.15
    ok = np.isfinite(t_c) & (t_c >= lo) & (t_c <= hi)
    out = t.copy()
    e = emf_mv(tc_type, t_c[ok]) - offset_uv * 1e-3
    out[ok] = np.interp(e, e_grid, t_grid) + 273.15
    return out


def total_offset_uv(
    tc_type: str,
    mode: str,
    *,
    cold_junction_error_k: float,
    cold_junction_ref_c: float,
    high_speed_uv: float | None,
    apply_modes: tuple[str, ...],
) -> float:
    """The emf removed from a channel read in ``mode``, µV.

    The cold-junction emf in every mode, plus the channel's high-speed offset in
    the modes listed in ``apply_modes``.

    Raises:
        ValueError: The mode needs a channel offset and none is known.
    """
    total = float(cold_junction_error_k) * float(seebeck_uv(tc_type, cold_junction_ref_c))
    if mode in apply_modes:
        if high_speed_uv is None:
            raise ValueError("no high-speed offset is known for this channel")
        total += high_speed_uv
    return total


def correct(
    t_k: Any,
    tc_type: str,
    mode: str,
    *,
    cold_junction_error_k: float,
    cold_junction_ref_c: float,
    high_speed_uv: float | None,
    apply_modes: tuple[str, ...],
) -> NDArray[np.float64]:
    """Corrected readings of one channel recorded in ``mode``, K.

    Raises:
        ValueError: The timing mode is unknown.
    """
    if mode not in ("high-speed", "high-resolution"):
        raise ValueError(f"timing mode {mode!r} is unknown; cannot correct")
    offset = total_offset_uv(
        tc_type,
        mode,
        cold_junction_error_k=cold_junction_error_k,
        cold_junction_ref_c=cold_junction_ref_c,
        high_speed_uv=high_speed_uv,
        apply_modes=apply_modes,
    )
    return shift_temperature(t_k, tc_type, offset)


__all__ = [
    "TcType",
    "TimingMode",
    "correct",
    "emf_mv",
    "seebeck_uv",
    "shift_temperature",
    "total_offset_uv",
]
