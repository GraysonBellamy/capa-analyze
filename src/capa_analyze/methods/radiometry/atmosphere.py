"""Humidity and transmission of an air path.

Production: capa-tools ``processing/emissivity.py`` (``absolute_humidity``,
``atmospheric_transmission``): the FLIR five-constant transmission model with
the Sonntag humidity approximation.
"""

from __future__ import annotations

import numpy as np

from capa_analyze.methods.radiometry.planck import Response

_H_C1 = 1.5587
_H_C2 = 6.939e-2
_H_C3 = 2.7816e-4
_H_C4 = 6.8455e-7


def absolute_humidity(rh_percent: float, t_atm_k: float) -> float:
    """Absolute humidity of air, g/m³.

    Args:
        rh_percent: Relative humidity, percent (0 to 100).
        t_atm_k: Air temperature, K.
    """
    temp_c = t_atm_k - 273.15
    return float(
        (rh_percent / 100.0)
        * np.exp(_H_C1 + _H_C2 * temp_c - _H_C3 * temp_c**2 + _H_C4 * temp_c**3)
    )


def transmission(distance_m: float, humidity: float, response: Response) -> float:
    """Transmission of an air segment.

    Args:
        distance_m: Segment length, m.
        humidity: Absolute humidity, g/m³ (from :func:`absolute_humidity`).
        response: Supplies ``alpha1 alpha2 beta1 beta2 X``.
    """
    X = response["X"]  # noqa: N806
    a1, a2 = response["alpha1"], response["alpha2"]
    b1, b2 = response["beta1"], response["beta2"]
    d_sqrt = np.sqrt(distance_m)
    h_sqrt = np.sqrt(humidity)
    return float(
        X * np.exp(-d_sqrt * (a1 + b1 * h_sqrt)) + (1 - X) * np.exp(-d_sqrt * (a2 + b2 * h_sqrt))
    )


def mirror_segment_transmission(
    distance_m: float, rh_percent: float, t_atm_k: float, response: Response
) -> float:
    """Transmission of one of the two equal segments of the folded mirror path.

    The mirror sits at the midpoint, so each segment is ``distance_m / 2``.
    """
    return transmission(distance_m / 2, absolute_humidity(rh_percent, t_atm_k), response)


__all__ = ["absolute_humidity", "mirror_segment_transmission", "transmission"]
