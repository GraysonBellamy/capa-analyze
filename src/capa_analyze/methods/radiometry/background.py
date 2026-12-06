"""The reflected background the sample sees, as an effective temperature.

The mirror-path inversion needs the background signal ``s_amb`` the sample
reflects toward the camera. Each provider returns the *effective background
temperature* per frame; the solve turns it into signal with the response of
the current draw (production's arithmetic).

| Provider | Background from |
|---|---|
| :class:`ConstantBackground` | one fixed temperature |
| :class:`ChannelBackground` | a recorded channel per frame (the inner wall) |
| :class:`FractionTableBackground` | the extension-fraction table and view factors |
| :class:`BandTableBackground` | an imported per-run band table, the fraction table outside its coverage |

A provider is called as ``provider(t_sample_k, t_wall_k, response, t_open_k,
d_band_k)``: the current sample temperature, the wall per frame (moved by the
wall-thermocouple draw), the camera response of the draw, the temperature
seen through the open end (production: the mirror temperature) and the
common offset of the camera-read bands. ``covered`` says which frames the
provider's own source covers.

Production: ``scripts/capa_ir_uncertainty/enclosure_ambient.py``,
``cavity_reflection.py`` and capa-tools ``processing/environment.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.radiometry.planck import Response

Array = NDArray[np.float64]


class BackgroundProvider(Protocol):
    """Effective background temperature per frame."""

    @property
    def source(self) -> str:
        """Name of the source, recorded per frame."""
        ...

    @property
    def covered(self) -> NDArray[np.bool_]:
        """Frames the provider's own source covers."""
        ...

    def __call__(
        self,
        t_sample_k: Array,
        t_wall_k: Array,
        response: Response,
        t_open_k: float,
        d_band_k: float = 0.0,
    ) -> Array:
        """Effective background temperature per frame, K."""
        ...


@dataclass(frozen=True, eq=False)
class ConstantBackground:
    """One fixed background temperature."""

    t_k: float
    n_frames: int
    source: str = "constant"

    @property
    def covered(self) -> NDArray[np.bool_]:
        """Every frame."""
        return np.ones(self.n_frames, dtype=bool)

    def __call__(
        self,
        t_sample_k: Array,
        t_wall_k: Array,
        response: Response,
        t_open_k: float,
        d_band_k: float = 0.0,
    ) -> Array:
        """``t_k`` for every frame."""
        return np.full(np.shape(t_sample_k), self.t_k, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class ChannelBackground:
    """The wall channel itself (production's intermediate-stage convention)."""

    n_frames: int
    source: str = "channel"

    @property
    def covered(self) -> NDArray[np.bool_]:
        """Every frame."""
        return np.ones(self.n_frames, dtype=bool)

    def __call__(
        self,
        t_sample_k: Array,
        t_wall_k: Array,
        response: Response,
        t_open_k: float,
        d_band_k: float = 0.0,
    ) -> Array:
        """The wall temperature per frame."""
        return np.broadcast_to(np.asarray(t_wall_k, dtype=np.float64), np.shape(t_sample_k))


@dataclass(frozen=True, eq=False)
class FractionTableBackground:
    """Insulation ring and holder from extension fractions, signal-weighted.

    ``T_ext = T_wall + fraction(T_sample) (T_sample − T_wall)`` for the
    insulation ring and the sample holder, then the view-factor-weighted
    signal of tube, holder, wall and open end, back to a temperature.

    Attributes:
        t_sample_c: Fraction-table sample temperatures, °C.
        insulation: Insulation-ring fractions.
        sample_holder: Sample-holder fractions.
        view_factors: ``{"Tube ext. wall", "Secondary ext. wall", "Main cyl.
            wall", "Open end"}`` view factors (others ignored).
        n_frames: Frames served.
    """

    t_sample_c: Sequence[float]
    insulation: Sequence[float]
    sample_holder: Sequence[float]
    view_factors: Mapping[str, float]
    n_frames: int
    source: str = "fraction_table"
    _arrays: tuple[Array, Array, Array] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_arrays",
            (
                np.asarray(self.t_sample_c, dtype=np.float64),
                np.asarray(self.insulation, dtype=np.float64),
                np.asarray(self.sample_holder, dtype=np.float64),
            ),
        )

    @property
    def covered(self) -> NDArray[np.bool_]:
        """Every frame."""
        return np.ones(self.n_frames, dtype=bool)

    def __call__(
        self,
        t_sample_k: Array,
        t_wall_k: Array,
        response: Response,
        t_open_k: float | Array,
        d_band_k: float = 0.0,
    ) -> Array:
        """Effective background per frame, K (``t_open_k`` one value or one per frame)."""
        frac_t, frac_ins_tab, frac_sh_tab = self._arrays
        t_sample_c = t_sample_k - 273.15
        frac_ins = np.interp(t_sample_c, frac_t, frac_ins_tab)
        frac_sh = np.interp(t_sample_c, frac_t, frac_sh_tab)
        delta = t_sample_k - t_wall_k
        t_ins_k = t_wall_k + frac_ins * delta
        t_sh_k = t_wall_k + frac_sh * delta
        vf = self.view_factors
        f_tube = vf.get("Tube ext. wall", 0.0)
        f_sec = vf.get("Secondary ext. wall", 0.0)
        f_wall = vf.get("Main cyl. wall", 0.0)
        f_open = vf.get("Open end", 0.0)
        s_eff = (
            f_tube * planck.signal(t_ins_k, response)
            + f_sec * planck.signal(t_sh_k, response)
            + f_wall * planck.signal(t_wall_k, response)
            + f_open * planck.signal(t_open_k, response)
        )
        with np.errstate(invalid="ignore"):
            return np.asarray(planck.temperature(s_eff, response), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class BandTable:
    """A per-run band table: band temperatures against time and their weights.

    Attributes:
        t_s: Times of the rows, seconds from exposure start.
        t_band_k: Radiosity temperature of each band, ``(rows, bands)``, K.
        weights: View factor of each band to the receiver.
        band_names: Band names.
        camera: Bands read from camera frames (shifted together by a draw).
        tube: Bands that follow the wall thermocouple.
        t_wall_nominal_k: Wall temperature the table was made with, K.
        covered: Rows where the bands were measured.
        meta: The table's own description.
        per_row: Coverage is each row's own (a frame takes its nearest row's), not the
            span from the first to the last covered row.
    """

    t_s: Array
    t_band_k: Array
    weights: Array
    band_names: tuple[str, ...]
    camera: NDArray[np.bool_]
    tube: NDArray[np.bool_]
    t_wall_nominal_k: Array
    covered: NDArray[np.bool_]
    meta: Mapping[str, object] = field(default_factory=dict)
    per_row: bool = False

    def on(self, t_s: Array) -> tuple[Array, Array, NDArray[np.bool_]]:
        """Band temperatures, nominal wall and coverage at times ``t_s``."""
        t = np.asarray(t_s, dtype=float)
        tj = np.column_stack(
            [np.interp(t, self.t_s, self.t_band_k[:, j]) for j in range(self.t_band_k.shape[1])]
        )
        tw = np.interp(t, self.t_s, self.t_wall_nominal_k)
        tc = self.t_s[self.covered]
        cov = (t >= tc.min()) & (t <= tc.max()) if len(tc) else np.zeros_like(t, bool)
        if self.per_row and len(tc):
            if len(self.t_s) == 1:
                nearest = np.zeros(t.shape, dtype=np.intp)
            else:
                i = np.clip(np.searchsorted(self.t_s, t), 1, len(self.t_s) - 1)
                near_left = np.abs(t - self.t_s[i - 1]) <= np.abs(self.t_s[i] - t)
                nearest = np.where(near_left, i - 1, i)
            cov &= self.covered[nearest]
        return tj, tw, np.asarray(cov, dtype=np.bool_)

    def group_view(self) -> dict[str, float]:
        """Weights summed over named groups of bands."""
        groups = {
            "bore": ("bore_",),
            "ring underside": ("ringunder_",),
            "cup floor": ("cupfloor_edge",),
            "holder bore": ("holderbore_",),
            "holder underside": ("holderunder_",),
            "tube": ("cooledwall", "gap_mouth"),
            "open": ("aperture",),
        }
        return {
            k: float(sum(self.weights[i] for i, n in enumerate(self.band_names) if n.startswith(p)))
            for k, p in groups.items()
        }


def band_blend(
    t_band_k: Array,
    weights: Array,
    camera: NDArray[np.bool_],
    tube: NDArray[np.bool_],
    response: Response,
    d_band_k: float = 0.0,
    wall_shift_k: Array | None = None,
) -> Array:
    """Effective background of a signal-weighted band blend, per frame, K."""
    t = np.array(t_band_k, float, copy=True)
    if d_band_k:
        t[:, camera] += d_band_k
    if wall_shift_k is not None:
        t[:, tube] += np.asarray(wall_shift_k, float)[:, None]
    s = (np.asarray(planck.signal(t, response), float) * weights).sum(axis=1) / weights.sum()
    with np.errstate(invalid="ignore"):
        return np.asarray(planck.temperature(s, response), float)


class BandTableBackground:
    """An imported band table on its coverage, a fallback elsewhere.

    The blend does not depend on the sample temperature, so it is computed
    once per (response, band shift, wall) and reused within a solve.

    Args:
        table: The band table.
        t_s: Frame times, seconds from exposure start.
        fallback: Background for frames outside the table's coverage.
    """

    source = "band_table"

    def __init__(self, table: BandTable, t_s: Array, fallback: BackgroundProvider) -> None:
        self.table = table
        self.t_band_k, self.t_wall_nominal_k, self._covered = table.on(t_s)
        self.fallback = fallback
        self._memo: tuple[object, Array, Array] | None = None

    @property
    def covered(self) -> NDArray[np.bool_]:
        """Frames inside the table's coverage."""
        return self._covered

    def _blend(self, t_wall_k: Array, response: Response, d_band_k: float) -> Array:
        key = (tuple(sorted(response.items())), float(d_band_k))
        if self._memo is not None and self._memo[0] == key and self._memo[1] is t_wall_k:
            return self._memo[2]
        shift = (
            np.broadcast_to(np.asarray(t_wall_k, float), self.t_wall_nominal_k.shape)
            - self.t_wall_nominal_k
        )
        out = band_blend(
            self.t_band_k,
            self.table.weights,
            self.table.camera,
            self.table.tube,
            response,
            d_band_k=d_band_k,
            wall_shift_k=shift,
        )
        self._memo = (key, t_wall_k, out)
        return out

    def __call__(
        self,
        t_sample_k: Array,
        t_wall_k: Array,
        response: Response,
        t_open_k: float,
        d_band_k: float = 0.0,
    ) -> Array:
        """Effective background per frame, K."""
        out = self._blend(t_wall_k, response, d_band_k)
        if not self._covered.all():
            other = self.fallback(t_sample_k, t_wall_k, response, t_open_k)
            out = np.where(self._covered, out, np.asarray(other, dtype=float))
        return out


__all__ = [
    "BackgroundProvider",
    "BandTable",
    "BandTableBackground",
    "ChannelBackground",
    "ConstantBackground",
    "FractionTableBackground",
    "band_blend",
]
