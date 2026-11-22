"""The ε(T) lookup and its re-extraction under other constants.

An emissivity extraction is a series of rows from a calibration run: the slug
thermocouple temperature, the raw signal and the emissivity that makes the
mirror path reproduce the thermocouple. The lookup keeps the rows whose
thermocouple sits more than a floor above the rig ambient (55 K above
295.15 K in production), bins them in 5 K steps starting at the coldest kept
row, and takes the median temperature and median emissivity of each bin.
Temperatures between bins are interpolated; outside the range the end values
hold (frames there are flagged, not altered).

:class:`Extraction` repeats the extraction with another camera response,
reflectance or transmission, for the Monte Carlo's shared draws: the keep mask
and the bins stay fixed, so every draw bins the same rows.

Production: ``scripts/capa_ir_uncertainty/common.py`` (``paint_lookup``,
``_bins``, ``CalCurve``) and capa-tools ``examples/process_macfp.py``
(``_build_emissivity_lookup``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.methods.radiometry.path import mirror_emissivity
from capa_analyze.methods.radiometry.planck import Response

BIN_K = 5.0
"""Lookup bin width, K."""


def bins(
    t_kept: NDArray[np.float64], bin_k: float = BIN_K
) -> tuple[list[NDArray[np.intp]], NDArray[np.float64]]:
    """Bin rows by temperature: edges every ``bin_k`` from the coldest row.

    Returns:
        Row indices of each non-empty bin, and each bin's median temperature, K.
        Rows at or above the last edge fall in no bin (production's rule).
    """
    edges = np.arange(float(t_kept.min()), float(t_kept.max()) + bin_k, bin_k)
    idx = np.digitize(t_kept, edges)
    rows: list[NDArray[np.intp]] = []
    bt: list[float] = []
    for i in range(1, len(edges)):
        m = idx == i
        if m.any():
            rows.append(np.where(m)[0])
            bt.append(float(np.median(t_kept[m])))
    return rows, np.array(bt)


@dataclass(frozen=True, eq=False)
class EmissivityCurve:
    """A binned ε(T) lookup.

    Attributes:
        t_k: Bin temperatures, K, increasing.
        eps: Bin emissivities.
        bin_rows: Row indices (into the kept rows) of each bin.
    """

    t_k: NDArray[np.float64]
    eps: NDArray[np.float64]
    bin_rows: tuple[NDArray[np.intp], ...]

    def at(self, temperature_k: Any) -> Any:
        """Emissivity at ``temperature_k`` (end values outside the range)."""
        return np.interp(temperature_k, self.t_k, self.eps)

    def bin_values(self, kept_row_values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Median of ``kept_row_values`` in each bin."""
        return np.array([np.median(kept_row_values[ix]) for ix in self.bin_rows])

    def outside(self, temperature_k: NDArray[np.float64]) -> NDArray[np.bool_]:
        """True where ``temperature_k`` is outside the lookup's range."""
        return np.asarray(
            (temperature_k > self.t_k[-1]) | (temperature_k < self.t_k[0]), dtype=np.bool_
        )

    @property
    def range_k(self) -> tuple[float, float]:
        """Coldest and hottest bin temperature, K."""
        return float(self.t_k[0]), float(self.t_k[-1])


def keep_rows(
    t_tc_k: NDArray[np.float64],
    eps: NDArray[np.float64],
    floor_k: float,
    valid: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Rows a lookup uses: valid, finite emissivity, thermocouple above ``floor_k``."""
    keep = np.isfinite(eps) & (t_tc_k > floor_k)
    if valid is not None:
        keep &= valid
    return np.asarray(keep, dtype=np.bool_)


def build_curve(
    t_tc_k: NDArray[np.float64],
    eps: NDArray[np.float64],
    floor_k: float,
    bin_k: float = BIN_K,
) -> tuple[EmissivityCurve, NDArray[np.bool_]]:
    """The binned lookup of an extraction.

    Args:
        t_tc_k: Thermocouple temperature of each row, K.
        eps: Emissivity of each row.
        floor_k: Rows at or below this temperature are left out, K.
        bin_k: Bin width, K.

    Returns:
        The curve and the keep mask over the rows.
    """
    keep = keep_rows(t_tc_k, eps, floor_k)
    if not keep.any():
        raise ValueError(f"no extraction row is above {floor_k} K")
    rows, bt = bins(t_tc_k[keep], bin_k)
    e = eps[keep]
    values = np.array([float(np.median(e[ix])) for ix in rows])
    return EmissivityCurve(bt, values, tuple(rows)), keep


class Extraction:
    """An extraction that can be repeated under other constants.

    The rows keep their own effective background; air and mirror temperature
    are the medians over the kept rows; transmission uses the extraction's
    humidity and distance (production's ``CalCurve``).

    Args:
        t_tc_k: Thermocouple temperature of each row, K.
        s_tot: Raw signal of each row, counts.
        eps: Published emissivity of each row.
        eps_1sigma: Published 1 sigma of each row.
        t_amb_eff_k: Effective background of each row, K.
        t_atm_k: Air temperature of each row, K.
        t_mirror_k: Mirror temperature of each row, K.
        floor_k: Lookup floor, K.
        rh_percent: Relative humidity of the extraction run, %.
        distance_m: Total path of the extraction run, m.
        response: The camera response the extraction was made with.
        rho: The mirror reflectance it was made with.
    """

    def __init__(
        self,
        *,
        t_tc_k: NDArray[np.float64],
        s_tot: NDArray[np.float64],
        eps: NDArray[np.float64],
        eps_1sigma: NDArray[np.float64],
        t_amb_eff_k: NDArray[np.float64],
        t_atm_k: NDArray[np.float64],
        t_mirror_k: NDArray[np.float64],
        floor_k: float,
        rh_percent: float,
        distance_m: float,
        response: Response,
        rho: float,
    ) -> None:
        self.curve, self.keep = build_curve(t_tc_k, eps, floor_k)
        self.t_tc = t_tc_k
        self.s_raw = s_tot
        self.eps_pub = eps
        self.sig_pub = eps_1sigma
        self.t_amb_kept = t_amb_eff_k[self.keep]
        self.t_atm = float(np.median(t_atm_k[self.keep]))
        self.t_mirr = float(np.median(t_mirror_k[self.keep]))
        self.t_amb = float(np.median(self.t_amb_kept))
        self.rho = rho
        self.rh = rh_percent
        self.distance = distance_m
        self.response = response
        self.tau_nom = self.tau(response, distance_m)
        self._eps_nom_binned = self.curve.bin_values(self.reextract(response, rho, self.tau_nom))

    def tau(self, response: Response, distance_m: float) -> float:
        """Segment transmission of the extraction run under ``response``."""
        h = atmosphere.absolute_humidity(self.rh, self.t_atm)
        return atmosphere.transmission(distance_m / 2, h, response)

    def reextract(self, response: Response, rho: float, tau: float) -> NDArray[np.float64]:
        """Emissivity of each kept row under other constants."""
        s_atm = float(planck.signal(self.t_atm, response))
        s_mirr = float(planck.signal(self.t_mirr, response))
        s_amb = np.asarray(planck.signal(self.t_amb_kept, response), dtype=float)
        s_obj = np.asarray(planck.signal(self.t_tc[self.keep], response), dtype=float)
        return mirror_emissivity(self.s_raw[self.keep], s_atm, s_mirr, s_amb, s_obj, rho, tau)

    def shared_shift(self, response: Response, rho: float, tau: float) -> NDArray[np.float64]:
        """Shift of the binned curve when the shared constants move."""
        return self.curve.bin_values(self.reextract(response, rho, tau)) - self._eps_nom_binned


__all__ = ["BIN_K", "EmissivityCurve", "Extraction", "bins", "build_curve", "keep_rows"]
