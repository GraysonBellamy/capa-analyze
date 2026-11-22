"""The copper foil under the coupon: its conductivity and the thin-sheet balance.

The painted foil (one 12.7 µm layer of annealed C11000 copper under the wood
coupons) conducts heat sideways far better than the coupon above it, so a
temperature map is a blurred picture of what happens above the foil. Per pixel
the thin-sheet balance gives the heat the foil receives from above,

    q_above = q_below(T) + C_f dT/dt − div(k_f(T) t_f grad T)        [W/m²]

with ``C_f = ρ c_p t_f``. The in-plane term is evaluated exactly as
``k_ref t_f lap(ψ(T))`` with the Kirchhoff transform ``ψ(T) = (1/k_ref) ∫_293^T k dT'``.

**Conductivity.** Pure copper, the recommended values for well-annealed
high-purity copper of Ho, Powell and Liley, J. Phys. Chem. Ref. Data 1 (1972)
279 (table on p. 332), with the alloy's impurity resistance added in series
and falling as 1/T (constant residual resistivity through Wiedemann–Franz),
fixed by the alloy's value at 293 K (391 W/m/K for C11000 annealed): 391,
386, 374 and 363 W/m/K at 293, 400, 600 and 800 K.

Production: the research repo's ``capa_backface_foil_balance.py`` (``cu_k``,
``cu_psi``, ``RHO_CU``, ``CP_CU``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

SIGMA_SB = 5.670374e-8
"""Stefan–Boltzmann constant, W/m²/K⁴."""

# fmt: off
PURE_COPPER_T_K = (
    200.0, 223.2, 250.0, 273.2, 298.2, 300.0, 323.2, 350.0, 373.2, 400.0, 473.2, 500.0, 573.2,
    600.0, 673.2, 700.0, 773.2, 800.0, 873.2, 900.0, 973.2, 1000.0, 1073.2, 1100.0, 1173.2,
    1200.0,
)
# fmt: on
"""Temperatures of the pure-copper table, K."""
# fmt: off
PURE_COPPER_K_W_MK = tuple(100.0 * v for v in (
    4.13, 4.09, 4.06, 4.03, 4.01, 4.01, 3.99, 3.96, 3.95, 3.93, 3.88, 3.86, 3.81, 3.79,
    3.74, 3.73, 3.68, 3.66, 3.61, 3.59, 3.54, 3.52, 3.47, 3.46, 3.41, 3.39,
))
# fmt: on
"""Conductivity of well-annealed high-purity copper at those temperatures, W/m/K."""


@dataclass(frozen=True)
class Foil:
    """The foil's facts.

    Attributes:
        thickness_m: Thickness, m.
        density_kg_m3: Density, kg/m³.
        cp_j_kgk: Specific heat, J/kg/K.
        k_ref_w_mk: The alloy's conductivity at 293 K, W/m/K.
        table_t_k: Temperatures of the pure metal's conductivity table, K.
        table_k_w_mk: The pure metal's conductivity, W/m/K.
    """

    thickness_m: float = 12.7e-6
    density_kg_m3: float = 8960.0
    cp_j_kgk: float = 385.0
    k_ref_w_mk: float = 391.0
    table_t_k: Sequence[float] = PURE_COPPER_T_K
    table_k_w_mk: Sequence[float] = PURE_COPPER_K_W_MK
    _psi: tuple[Array, Array] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        grid = np.arange(200.0, 1200.25, 0.25)
        k = self.k(grid)
        psi = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(grid))])
        psi /= self.k_ref_w_mk
        psi -= np.interp(293.0, grid, psi)
        object.__setattr__(self, "_psi", (grid, psi))

    @property
    def kt(self) -> float:
        """Sheet conductance at 293 K, ``k_ref t_f``, W/K."""
        return self.k_ref_w_mk * self.thickness_m

    @property
    def heat_capacity(self) -> float:
        """Heat capacity per area, ``ρ c_p t_f``, J/m²/K."""
        return self.density_kg_m3 * self.cp_j_kgk * self.thickness_m

    def k(self, t_k: Array) -> Array:
        """Conductivity of the alloy at ``t_k``, W/m/K."""
        t = np.asarray(t_k, dtype=float)
        t_tab = np.asarray(self.table_t_k, dtype=float)
        k_tab = np.asarray(self.table_k_w_mk, dtype=float)
        impurity = 1.0 / self.k_ref_w_mk - 1.0 / float(np.interp(293.0, t_tab, k_tab))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(1.0 / (1.0 / np.interp(t, t_tab, k_tab) + impurity * 293.0 / t))

    def psi(self, t_k: Array) -> Array:
        """Kirchhoff transform ``(1/k_ref) ∫_293^T k dT'``, K."""
        grid, psi = self._psi
        return np.asarray(np.interp(t_k, grid, psi))


__all__ = ["PURE_COPPER_K_W_MK", "PURE_COPPER_T_K", "SIGMA_SB", "Foil"]
