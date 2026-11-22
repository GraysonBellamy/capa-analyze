"""Planck model of the camera: signal ↔ temperature.

    s(T) = R1 / (R2 (exp(B / T) − F)) − O
    T(s) = B / ln(F + R1 / (R2 (s + O)))

``R1 R2 B F O`` come from a camera response (factory or fitted). Signal is
camera counts, temperature kelvin. Production: capa-tools
``processing/emissivity.py`` (``temperature_to_signal``,
``signal_to_temperature``, ``dsignal_dtemp``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

Response = Mapping[str, float]
"""Planck and atmosphere constants: ``R1 R2 B F O alpha1 alpha2 beta1 beta2 X``."""


def signal(temperature_k: Any, response: Response) -> Any:
    """Camera signal of a blackbody at ``temperature_k``.

    Args:
        temperature_k: Temperature, K (scalar or array).
        response: The camera response.

    Returns:
        Signal, counts, same shape.
    """
    R1, R2, B, F, O = (  # noqa: N806, E741
        response["R1"],
        response["R2"],
        response["B"],
        response["F"],
        response["O"],
    )
    return R1 / (R2 * (np.exp(B / temperature_k) - F)) - O


def temperature(signal_counts: Any, response: Response) -> Any:
    """Blackbody temperature of a signal.

    Args:
        signal_counts: Signal, counts (scalar or array).
        response: The camera response.

    Returns:
        Temperature, K, same shape. NaN where the logarithm's argument is not
        positive.
    """
    R1, R2, B, F, O = (  # noqa: N806, E741
        response["R1"],
        response["R2"],
        response["B"],
        response["F"],
        response["O"],
    )
    return B / np.log(F + R1 / (R2 * (signal_counts + O)))


def dsignal_dtemperature(temperature_k: Any, response: Response) -> Any:
    """Derivative of the signal with temperature, counts/K."""
    R1, R2, B, F = response["R1"], response["R2"], response["B"], response["F"]  # noqa: N806
    exp_bt = np.exp(B / temperature_k)
    return R1 * B * exp_bt / (R2 * temperature_k**2 * (exp_bt - F) ** 2)


__all__ = ["Response", "dsignal_dtemperature", "signal", "temperature"]
