"""The temperature unit the whole app shows, K or °C, chosen in View and remembered.

Results are computed and exported in kelvin; this only changes what is shown.
Uncertainties and other differences are the same number in either unit.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal

ZERO_C_K = 273.15


class TemperatureUnit(QObject):
    """K or °C for every temperature on screen.

    Signals:
        changed: The unit changed; temperatures on screen are drawn again.
    """

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.kelvin = True

    def set_kelvin(self, on: bool) -> None:
        """Show kelvin (True) or degrees Celsius (False)."""
        if on != self.kelvin:
            self.kelvin = on
            self.changed.emit()

    @property
    def symbol(self) -> str:
        """``K`` or ``°C``."""
        return "K" if self.kelvin else "°C"

    def show(self, kelvin: NDArray[np.float64]) -> NDArray[np.float64]:
        """Temperatures in kelvin, in the unit shown."""
        return kelvin if self.kelvin else kelvin - ZERO_C_K

    def show_one(self, kelvin: float) -> float:
        """One temperature in kelvin, in the unit shown."""
        return kelvin if self.kelvin else kelvin - ZERO_C_K


TEMPERATURE = TemperatureUnit()
"""The app's one temperature unit."""


__all__ = ["TEMPERATURE", "ZERO_C_K", "TemperatureUnit"]
