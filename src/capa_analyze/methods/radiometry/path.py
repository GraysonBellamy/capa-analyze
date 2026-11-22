"""Optical paths: the folded mirror chain and the direct view.

**Mirror path** (camera → air → gold mirror → air → object, mirror at the
midpoint, both segments of transmission τ)::

    s = s_atm (1 − τ + τ(1 − τ)ρ) + τ(1 − ρ) s_mirror + τ²ρ(1 − ε) s_background + τ²ρε s_object

**Direct view** (the standard FLIR model, with an external optic)::

    s = ε τ τ_ext s_object + (1 − ε) τ τ_ext s_reflected + (1 − τ) s_atm + (1 − τ_ext) τ s_ext

Production used the direct view only to make the temperature image its masks
were thresholded on (the *segmentation image*, :func:`segmentation_image`),
in float32. This package uses it for the variance image the region is
detected on and for the IR workspace's apparent-temperature view. Production: capa-tools ``processing/emissivity.py``
(``compute_total_signal``, ``solve_object_signal``, ``solve_emissivity``) and
``io/ir.py`` (``FrameStack.to_temperature``, ``_env_coefficients``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.methods.radiometry.planck import Response


def mirror_total_signal(
    s_atm: Any, s_mirr: Any, s_amb: Any, s_obj: Any, rho: float, epsilon: Any, tau: float
) -> Any:
    """Signal at the camera through the mirror path, counts."""
    return (
        s_atm * (1 - tau + tau * (1 - tau) * rho)
        + tau * (1 - rho) * s_mirr
        + tau**2 * rho * (1 - epsilon) * s_amb
        + tau**2 * epsilon * rho * s_obj
    )


def mirror_object_signal(
    s_tot: Any, s_atm: Any, s_mirr: Any, s_amb: Any, rho: float, epsilon: Any, tau: float
) -> Any:
    """Object signal from the signal at the camera, inverting the mirror path.

    Args:
        s_tot: Signal at the camera, counts.
        s_atm: Signal of the air temperature, counts.
        s_mirr: Signal of the mirror temperature, counts.
        s_amb: Signal of the reflected background, counts.
        rho: Mirror reflectance.
        epsilon: Object emissivity (scalar or array).
        tau: Transmission of one segment.

    Returns:
        Object signal, counts.
    """
    numerator = (
        s_tot
        - s_atm * (1 - tau + tau * (1 - tau) * rho)
        - tau * (1 - rho) * s_mirr
        - tau**2 * rho * (1 - epsilon) * s_amb
    )
    denominator = tau**2 * epsilon * rho
    with np.errstate(divide="ignore", invalid="ignore"):
        return numerator / denominator


def mirror_emissivity(
    s_tot: Any, s_atm: Any, s_mirr: Any, s_amb: Any, s_obj: Any, rho: float, tau: float
) -> NDArray[np.float64]:
    """Emissivity that makes the mirror path give ``s_tot`` for a known object signal.

    Infinite where the object and background signals are equal.
    """
    numerator = (
        s_tot
        - s_atm * (1 - tau + tau * (1 - tau) * rho)
        - tau * (1 - rho) * s_mirr
        - tau**2 * rho * s_amb
    )
    denominator = tau**2 * rho * (s_obj - s_amb)
    numerator = np.asarray(numerator, dtype=np.float64)
    out: NDArray[np.float64] = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.inf, dtype=float),
        where=np.asarray(denominator) != 0,
    )
    return out


@dataclass(frozen=True, slots=True)
class DirectImager:
    """Settings of the direct-view conversion (an imager's object parameters).

    Attributes:
        emissivity: Object emissivity.
        atmosphere_k: Air temperature, K.
        distance_m: Camera-to-object distance, m.
        relative_humidity: Relative humidity as a fraction (0.2 is 20 %).
        reflected_k: Reflected apparent temperature, K.
        external_optics_k: External optic temperature, K.
        external_optics_transmission: External optic transmission.
    """

    emissivity: float
    atmosphere_k: float
    distance_m: float
    relative_humidity: float
    reflected_k: float
    external_optics_k: float
    external_optics_transmission: float

    def coefficients(self, response: Response) -> tuple[float, float]:
        """``(offset, scale)`` with ``s_object = (s − offset) / scale``."""
        h = atmosphere.absolute_humidity(self.relative_humidity * 100, self.atmosphere_k)
        tau = atmosphere.transmission(self.distance_m, h, response)
        tau_ext = self.external_optics_transmission
        s_atm = float(planck.signal(self.atmosphere_k, response))
        s_refl = float(planck.signal(self.reflected_k, response))
        s_ext = float(planck.signal(self.external_optics_k, response))
        epsilon = self.emissivity
        offset = (
            (1 - tau) * s_atm + (1 - tau_ext) * tau * s_ext + (1 - epsilon) * tau * tau_ext * s_refl
        )
        scale = epsilon * tau * tau_ext
        return offset, scale


def segmentation_image(
    counts: NDArray[Any], offset: float, scale: float, response: Response
) -> NDArray[np.float32]:
    """Temperature image of raw counts through a linear conversion, in float32.

    This is production's ``FrameStack.to_temperature``: the counts as float32,
    every step in float32, NaN where the Planck inversion has no solution.

    Args:
        counts: Raw counts, one frame ``(h, w)`` or a stack ``(n, h, w)``.
        offset: From :meth:`DirectImager.coefficients`, counts.
        scale: From :meth:`DirectImager.coefficients`.
        response: The camera response.

    Returns:
        Temperature, K, float32, same shape.
    """
    raw = np.asarray(counts, dtype=np.float32)
    s_obj = (raw - offset) / scale
    R1, R2, B, F, O = (  # noqa: N806, E741
        response["R1"],
        response["R2"],
        response["B"],
        response["F"],
        response["O"],
    )
    denom = R2 * (s_obj + O)
    arg = F + np.divide(R1, denom, out=np.full_like(raw, np.nan), where=denom != 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        temp_k = np.where(arg > 0, B / np.log(arg), np.nan)
    return np.asarray(temp_k, dtype=np.float32)


__all__ = [
    "DirectImager",
    "mirror_emissivity",
    "mirror_object_signal",
    "mirror_total_signal",
    "segmentation_image",
]
