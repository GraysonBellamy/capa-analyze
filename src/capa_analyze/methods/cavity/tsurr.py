"""The back boundary's surroundings temperature: what a receiver on the face sees.

A receiver (the face's pixels whose mean is the exported back face, or the
whole bore disc) sees the cavity's bands by their first-hit view factors
``w_j``. Its irradiation is ``G = σ Σ w_j T_j⁴ / Σ w_j``, every band at its
radiosity temperature; ``T_surr = (G / σ)^¼``. The bore wall's bands take the
wall model's total radiosity at their depth (the model tied to the camera's
wall, :mod:`capa_analyze.methods.cavity.wall`); the other bands are the
camera's (cavity bands), the inner wall's (the cooled tube) and the room's
(the open end), as the run's camera-band table holds them.

An inverse model takes the net loss of the face as ``ε σ (T⁴ − T_surr⁴)``
with the paint's exchange emissivity and a view factor of 1.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.cavity.wall import SIGMA_SB

Array = NDArray[np.float64]


def band_depths(names: Sequence[str], prefix: str) -> tuple[NDArray[np.intp], Array]:
    """The bands named ``<prefix><k>`` and each one's depth fraction down its
    surface, ``(k + 0.5) / n``."""
    idx = np.array([i for i, n in enumerate(names) if n.startswith(prefix)], dtype=np.intp)
    return idx, (np.arange(idx.size) + 0.5) / max(idx.size, 1)


def irradiation(
    weights: Array,
    names: Sequence[str],
    t_band_k: Array,
    wall_total: Array,
    wall_depth: Array,
) -> Array:
    """A receiver's irradiation at each row, W/m².

    Args:
        weights: Its view factor of each band.
        names: The bands' names.
        t_band_k: Each band's radiosity temperature at each row ``(rows, bands)``, K.
        wall_total: The bore wall's total radiosity by depth at each row
            ``(rows, rings)``, W/m²; it replaces the bore bands' temperatures.
        wall_depth: The rings' depth fractions, top 0 to bottom 1.
    """
    bore, at = band_depths(names, "bore_")
    j = SIGMA_SB * np.asarray(t_band_k, dtype=float) ** 4
    for r in range(j.shape[0]):
        j[r, bore] = np.interp(at, wall_depth, wall_total[r])
    w = np.asarray(weights, dtype=float)
    return np.asarray((j * w).sum(axis=1) / w.sum(), dtype=float)


def t_surr(g_w_m2: Array) -> Array:
    """The surroundings temperature of an irradiation, ``(G / σ)^¼``, K."""
    return np.asarray((np.asarray(g_w_m2, dtype=float) / SIGMA_SB) ** 0.25, dtype=float)


__all__ = ["band_depths", "irradiation", "t_surr"]
