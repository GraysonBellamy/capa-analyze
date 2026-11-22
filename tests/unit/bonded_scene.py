"""A synthetic back face for the bonded-region tests: a heated disc with planted defects.

Pure numpy, no randomness (the noise is a fixed pattern), so the research repo's
functions and capa-analyze's port see the same cube (``tests/data``).

| Patch | Planted |
|---|---|
| ``fall`` | falls 25 K over 2 s at 200 s, heater on |
| ``behind`` | lags its ring, 20 K below it at the end |
| ``lit`` | runs hot, 20 K above its ring from 250 s |
| ``loss`` | lit by the heater: 8 K hot, then cools 2.5 K/s after heater-off |
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SHAPE = (120, 160)
PX_MM = 0.97
CENTRE = (60.0, 80.0)
R_ROI_MM = 30.0
HEATER_OFF_S = 300.0
T_S = np.arange(-20.0, HEATER_OFF_S + 30.0, 0.5)


def rr_mm() -> NDArray[np.float64]:
    """Distance of each pixel from the centre, mm."""
    y, x = np.indices(SHAPE)
    return np.asarray(np.hypot(y - CENTRE[0], x - CENTRE[1]) * PX_MM)


def patches() -> dict[str, NDArray[np.bool_]]:
    """The planted patches."""
    y, x = np.indices(SHAPE)

    def disc(cy: float, cx: float, r_mm: float) -> NDArray[np.bool_]:
        return np.asarray(np.hypot(y - cy, x - cx) * PX_MM < r_mm)

    return {
        "fall": disc(50, 70, 4),
        "behind": disc(72, 95, 5),
        "lit": disc(45, 95, 4),
        "loss": disc(70, 62, 4),
    }


def cube() -> NDArray[np.float32]:
    """Pixel temperatures ``(frames, rows, cols)``, K."""
    t = T_S
    base = np.where(t < 0, 300.0, 300.0 + 320.0 * (1 - np.exp(-np.clip(t, 0, None) / 70.0)))
    at_off = base[int(np.searchsorted(t, HEATER_OFF_S))]
    base = np.where(t > HEATER_OFF_S, at_off - 0.4 * (t - HEATER_OFF_S), base)
    r = rr_mm()
    cube = np.broadcast_to(base[:, None, None], (t.size, *SHAPE)).copy()
    cube += 0.004 * (r**2)[None]  # the cavity pattern: the centre runs colder
    p = patches()
    cube[:, p["fall"]] -= (25.0 * np.clip((t - 200.0) / 2.0, 0.0, 1.0))[:, None]
    cube[:, p["behind"]] -= (20.0 * np.clip((t - 150.0) / 150.0, 0.0, 1.0))[:, None]
    cube[:, p["lit"]] += (20.0 * np.clip((t - 100.0) / 150.0, 0.0, 1.0))[:, None]
    cube[:, p["loss"]] += (8.0 * (t > 0))[:, None]
    cube[:, p["loss"]] -= (2.5 * np.clip(t - HEATER_OFF_S, 0.0, None))[:, None]
    f, y, x = np.indices(cube.shape)
    cube += 0.15 * np.sin(12.9898 * f + 78.233 * y + 37.719 * x)  # fixed "noise"
    cube[:, r > R_ROI_MM + 6.0] = 300.0
    return cube.astype(np.float32)
