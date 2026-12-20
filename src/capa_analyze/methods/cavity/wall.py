"""The insulation ring's bore wall, modelled: its temperature by depth through a run.

The camera reads the wall's level well and its shape poorly (it sees the wall
nearly edge-on). The back boundary of a coupon needs the wall's total radiosity
by depth, so a model gives the shape and the camera ties its level
(:func:`tie`).

**Conduction.** The lower insulation ring, axisymmetric, with the recorded Kaowool
board's conductivity and the common heat-storage inputs (262 kg/m³ and 1070 J/kg K), from the bore out to 41 mm and from the
bore's top down to the ring's underside, backward Euler in time with the
radiation linearised each step.

**Radiation in the bore**, gray in each band and diffuse: one cylinder of the
bore's radius from its top to the holder's underside. Its rings are the
wall's (unknown) above the ring's underside, then the cup floor's edge and the
holder bore (known: the camera's holder bore, top to bottom); it is closed above
by the face (its radiosity known) and below by the cavity deeper down (the
cooled tube and the open end, known). The wall's view of what lies below the
ring is split between the holder bore and the deeper cavity as the cavity's
real radii give it (a Monte Carlo per wall ring), not as the bore's cylinder
continued. Two bands: all wavelengths (the energy balance; the wall's total
emissivity 0.90) and the camera's (to compare with the camera; the ring's
in-band emissivity by temperature, its MDH_5 calibration).

**Boundaries.** Top: on a coupon run the copper anchor ring (lumped), held by
the foil through their folded contact and resting on the ring's top out to its
outer edge, the ring's top beyond it adiabatic; on a slug run the slug's face
through a contact. Outside: the cup's side wall at the cup's temperature. The
underside: inside the cup floor's opening it radiates to the cavity below
(the holder bore's share of its downward view 0.52 at the opening's inner edge
to 0.60 at the cup floor's lip, the rest the deeper cavity); beyond, the cup
floor. The bore's stagnant gas, linear from the face's temperature at the
bore's top to the cup's at its bottom, takes 5 W/m²K from the wall.

Lengths are metres, temperatures kelvin, radiosities W/m² (all wavelengths)
or the camera's signal (its band, ``band(T)`` the in-band radiance of a black
body). No file access: the run's inputs come as a :class:`Drive` per time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from capa_analyze.core.errors import JobCancelledError
from capa_analyze.methods.cavity.geometry import CavityDims

Array = NDArray[np.float64]
Band = Callable[[Array], Array]
"""In-band radiance of a black body at temperatures ``T`` (K), the camera's signal."""

SIGMA_SB = 5.670374419e-8
"""Stefan-Boltzmann constant, W/m² K⁴."""
KAOWOOL_DENSITY = 262.0
"""Kaowool PM, kg/m³ (manufacturer)."""
KAOWOOL_CP = 1070.0
"""Kaowool PM, J/kg K (manufacturer)."""
Board = Literal["M", "PM"]
KAOWOOL_K: dict[Board, tuple[float, float, float]] = {
    "PM": (9.81778674e-08, -3.64173058e-05, 4.94240460e-02),
    "M": (1.12845823e-07, -3.35673551e-05, 5.40659581e-02),
}
"""Conductivity of each Kaowool board, W/m K, fitted to the datasheet points in kelvin."""
RING_OUTER_RADIUS = 41.0e-3
"""The lower insulation ring's outer radius, m: it fills the cup."""
EPS_TOTAL = 0.90
"""The wall's total emissivity (the research's thermal model's)."""
EPS_BAND_450K = 0.756
"""The ring's in-band emissivity at 450 K (MDH_5's ring-underside calibration)..."""
EPS_BAND_SLOPE = -0.000685
"""...falling this much per kelvin; valid 354 to 499 K, clipped to :data:`EPS_BAND_RANGE`."""
EPS_BAND_MAX_MEASURED_K = 499.0
EPS_BAND_RANGE = (0.6, 0.85)
H_CUP = 200.0
"""Contact of the ring with the cup's side wall and floor, W/m² K."""
H_GAS = 5.0
"""The bore's stagnant gas against the wall, W/m² K (the research's stratified-gas level)."""
UNDER_VIEW = (0.52, 0.60)
"""The holder bore's share of the underside's downward view, at the bore's edge and
at the cup floor's lip (a Monte Carlo of the cavity's radii); the rest is the deeper
cavity."""
ANCHOR_HEAT_CAPACITY = 0.00639 * 385.0
"""The copper anchor ring: 6.39 g of copper, J/K."""
ANCHOR_OUTER_RADIUS = 0.5 * 74.9e-3
"""The anchor ring's outer radius, m: it rests on the ring's top out to here."""
FOIL_ANCHOR_H = 2000.0
"""The folded foil's contact with the anchor, W/m² K..."""
FOIL_ANCHOR_AREA = np.pi / 4 * (0.070**2 - 0.065**2)
"""...over its 65 to 70 mm overlap, m²."""
ANCHOR_RING_H = 110.0
"""The anchor's contact with the ring's top, W/m² K (the research ledger's
``[contacts.h_anchor_ring]``, range 30 to 400)."""


def eps_band(t_k: Array | float) -> Array:
    """The ring's in-band emissivity at ``t_k``."""
    t = np.asarray(t_k, dtype=float)
    return np.asarray(
        np.clip(EPS_BAND_450K + EPS_BAND_SLOPE * (t - 450.0), *EPS_BAND_RANGE),
        dtype=np.float64,
    )


def conductivity(t_k: Array, scale: float = 1.0, board: Board = "PM") -> Array:
    """Conductivity of the selected Kaowool board, W/m K."""
    return scale * np.polyval(KAOWOOL_K[board], np.asarray(t_k, dtype=float))


def disc_share(s: Array | float, radius: float) -> Array:
    """The share of a ring element on a cylinder's inside (``radius``) that reaches
    the disc closing it at distance ``s``."""
    x = np.asarray(s, dtype=float) / radius
    return np.asarray((x**2 + 2) / (2 * np.sqrt(x**2 + 4)) - x / 2, dtype=float)


def ring_view_factors(z_edges: Array, radius: float, n_sub: int = 40) -> Array:
    """Rings of a cylinder (between ``z_edges``) to each other and to its two end
    discs: ``(rings, rings + 2)``, the last two columns the top and the bottom."""
    n = len(z_edges) - 1
    z0, z1 = z_edges[0], z_edges[-1]
    out = np.zeros((n, n + 2))
    for i in range(n):
        zs = np.linspace(z_edges[i], z_edges[i + 1], n_sub + 1)
        zs = 0.5 * (zs[1:] + zs[:-1])
        out[i, n] = disc_share(zs - z0, radius).mean()
        out[i, n + 1] = disc_share(z1 - zs, radius).mean()
        for j in range(n):
            if j == i:
                continue
            if j < i:
                near, far = zs - z_edges[j + 1], zs - z_edges[j]
            else:
                near, far = z_edges[j] - zs, z_edges[j + 1] - zs
            out[i, j] = (disc_share(near, radius) - disc_share(far, radius)).mean()
        out[i, i] = 1.0 - out[i].sum()
    return out


@dataclass(frozen=True)
class WallSettings:
    """The model's uncertain choices; the defaults are its nominal.

    Attributes:
        eps_total: The wall's total emissivity.
        k_scale: Kaowool's conductivity, times.
        board: The ring's Kaowool grade, selecting the conductivity curve.
        h_cup: Contact with the cup's side wall and floor, W/m² K.
        h_outer: Contact of the ring's outer side; None for ``h_cup``, 0 for none.
        cup_rise: The cup's rise above the room, times the holder bore's.
        cup_top_rise: The side wall's rise at the cup's flange, times its rise at the
            ring's underside (linear between): above 1 the cup is heated from its flange.
        h_gas: The bore's gas against the wall, W/m² K.
        anchor_contacts: Coupon runs: the anchor's two contacts, times; None on a
            slug run (the face's contact is then ``h_top``).
        h_anchor_ring: The anchor's contact with the ring's top, W/m² K.
        h_top: Slug runs: the face's contact with the ring's top, W/m² K.
    """

    eps_total: float = EPS_TOTAL
    k_scale: float = 1.0
    h_cup: float = H_CUP
    h_outer: float | None = None
    cup_rise: float = 1.0
    cup_top_rise: float = 1.0
    h_gas: float = H_GAS
    anchor_contacts: float | None = 1.0
    h_anchor_ring: float = ANCHOR_RING_H
    h_top: float = np.inf
    board: Board = "PM"


@dataclass(frozen=True)
class Drive:
    """The run at one time: what the model's boundaries see.

    Attributes:
        t_top: The face (slug) or the foil holding the anchor (coupon), K.
        j_face: The face's radiosity, all wavelengths, W/m².
        j_face_band: ...in the camera's band.
        hb_top: The holder bore's top, the camera's radiosity temperature, K.
        hb_bottom: ...its bottom.
        j_deep: The cavity below the holder (cooled tube and open end), all wavelengths.
        j_deep_band: ...in the camera's band.
        t_cup: The cup, K.
        t_room: The room, K.
    """

    t_top: float
    j_face: float
    j_face_band: float
    hb_top: float
    hb_bottom: float
    j_deep: float
    j_deep_band: float
    t_cup: float
    t_room: float


@dataclass
class WallModel:
    """The bore wall's model for one run's cavity.

    Args:
        dims: The cavity's dimensions.
        bore_radius: The bore's radius, m (the run's fitted one).
        z_top: Depth of the bore's top, m (the face's, or the anchor's underside).
        band: In-band radiance of a black body (:data:`Band`).
        nr: Radial cells.
        dz: Axial cell size, m (about).
        n_holder: Rings of the holder bore in the enclosure.
        rays: Rays per wall ring for the view of the cavity below.
        seed: Their seed.
    """

    dims: CavityDims
    bore_radius: float
    z_top: float
    band: Band
    nr: int = 24
    dz: float = 0.5e-3
    n_holder: int = 8
    rays: int = 100_000
    seed: int = 3
    t_anchor: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        d = self.dims
        r_in = self.bore_radius
        self.z_bottom = d.cup_depth
        self.z_hb_top, self.z_hb_bottom = d.holder_top, d.holder_underside
        self.r_lip = 0.5 * d.cup_floor_bore
        nz = max(round((self.z_bottom - self.z_top) / self.dz), 10)
        g = np.geomspace(0.03e-3, 1.0, self.nr)
        self.r_e = r_in + (RING_OUTER_RADIUS - r_in) * np.r_[0.0, np.cumsum(g) / g.sum()]
        self.z_e = np.linspace(self.z_top, self.z_bottom, nz + 1)
        self.rc = 0.5 * (self.r_e[1:] + self.r_e[:-1])
        self.zc = 0.5 * (self.z_e[1:] + self.z_e[:-1])
        self.nz = nz
        self.dzs = np.diff(self.z_e)
        self.volume = (np.pi * np.diff(self.r_e**2))[:, None] * self.dzs[None, :]
        self.area_z = np.pi * np.diff(self.r_e**2)
        self.area_bore = 2 * np.pi * r_in * self.dzs
        r2 = self.r_e**2
        self.under_open = np.clip((self.r_lip**2 - r2[:-1]) / (r2[1:] - r2[:-1]), 0.0, 1.0)
        self.under_anchor = np.clip((ANCHOR_OUTER_RADIUS**2 - r2[:-1]) / (r2[1:] - r2[:-1]), 0, 1)
        self.view_down = np.interp(self.rc, [r_in, self.r_lip], UNDER_VIEW)
        zk = np.r_[
            np.linspace(self.z_bottom, self.z_hb_top, 2),
            np.linspace(self.z_hb_top, self.z_hb_bottom, self.n_holder + 1)[1:],
        ]
        self.zk_c = 0.5 * (zk[1:] + zk[:-1])
        f = ring_view_factors(np.r_[self.z_e[:-1], zk], r_in)
        n, m = nz, len(zk) - 1
        self.f_ww, self.f_wk = f[:n, :n], f[:n, n : n + m]
        self.f_wt, self.f_wb = f[:n, n + m], f[:n, n + m + 1]
        # What leaves through the ring's underside is the cylinder's own share; the
        # cavity's real radii decide only how it splits between the holder bore and
        # the cavity deeper down, so the enclosure still closes.
        holder, deeper = self._below(d)
        through = self.f_wk.sum(axis=1) + self.f_wb
        share = holder / np.maximum(holder + deeper, 1e-12)
        self.f_wk = self.f_wk * (through * share / self.f_wk.sum(axis=1))[:, None]
        self.f_wb = through * (1.0 - share)

    def _below(self, d: CavityDims) -> tuple[Array, Array]:
        """Each wall ring's view of the cavity below the ring, at its real radii: the
        shares that meet the holder bore (with the cup floor's edge) and that pass
        the holder's underside (a Monte Carlo, cosine-weighted)."""
        rng = np.random.default_rng(self.seed)
        r_in = self.bore_radius
        r_low = 0.5 * (self.r_lip + 0.5 * d.holder_bore)
        holder, deeper = [], []
        for z0 in self.zc:
            u1, u2 = rng.random(self.rays), rng.random(self.rays)
            st, phi = np.sqrt(u1), 2 * np.pi * u2
            ct = np.sqrt(1 - st**2)
            dx, dy, dz = -ct, st * np.cos(phi), st * np.sin(phi)
            down = dz > 0
            s = (self.z_bottom - z0) / np.where(down, dz, np.inf)
            x, y = r_in + s * dx, s * dy
            through = down & (x**2 + y**2 < r_in**2)
            xi, yi, dxi, dyi, dzi = x[through], y[through], dx[through], dy[through], dz[through]
            a = dxi**2 + dyi**2
            b = xi * dxi + yi * dyi
            c = xi**2 + yi**2 - r_low**2
            t_wall = (-b + np.sqrt(b**2 - a * c)) / a
            hits = np.zeros(self.rays, dtype=bool)
            hits[np.flatnonzero(through)] = t_wall * dzi < (self.z_hb_bottom - self.z_bottom)
            holder.append(float(np.mean(hits)))
            deeper.append(float(np.mean(through & ~hits)))
        return np.array(holder), np.array(deeper)

    @property
    def depth_fraction(self) -> Array:
        """Each wall ring's depth as a fraction of the wall's, top 0 to bottom 1."""
        return np.asarray((self.zc - self.z_e[0]) / (self.z_e[-1] - self.z_e[0]), dtype=float)

    def known(self, d: Drive, band: bool) -> Array:
        """Radiosities of the known rings below the wall: the cup floor's edge at the
        holder bore's top value, the holder bore linear in depth."""
        f = np.clip((self.zk_c - self.z_hb_top) / (self.z_hb_bottom - self.z_hb_top), 0.0, 1.0)
        t = d.hb_top + (d.hb_bottom - d.hb_top) * f
        return self.band(t) if band else SIGMA_SB * t**4

    def _outside(self, d: Drive, band: bool) -> Array:
        """What each wall ring sees of the known surfaces, radiosity times view."""
        face = d.j_face_band if band else d.j_face
        deep = d.j_deep_band if band else d.j_deep
        return np.asarray(
            self.f_wk @ self.known(d, band) + self.f_wt * face + self.f_wb * deep, dtype=float
        )

    def wall_radiosity(self, t_wall: Array, d: Drive, eps: Array | float) -> tuple[Array, Array]:
        """All wavelengths: each wall ring's radiosity ``εE + (1 − ε)G`` and its
        irradiation, the rest of the enclosure known."""
        e = np.broadcast_to(np.asarray(eps, dtype=float), t_wall.shape)
        ext = self._outside(d, band=False)
        j = np.linalg.solve(
            np.eye(self.nz) - (1 - e)[:, None] * self.f_ww,
            e * SIGMA_SB * t_wall**4 + (1 - e) * ext,
        )
        return j, self.f_ww @ j + ext

    def band_radiosity(self, t_wall: Array, d: Drive) -> Array:
        """In the camera's band: each wall ring's radiosity, with the ring's in-band
        emissivity by temperature."""
        e = eps_band(t_wall)
        ext = self._outside(d, band=True)
        return np.asarray(
            np.linalg.solve(
                np.eye(self.nz) - (1 - e)[:, None] * self.f_ww,
                e * self.band(t_wall) + (1 - e) * ext,
            ),
            dtype=float,
        )

    def underside_view(self, d: Drive, band: bool) -> Array:
        """What each radial cell of the underside sees below it, radiosity."""
        deep = d.j_deep_band if band else d.j_deep
        return np.asarray(
            self.view_down * self.known(d, band).mean() + (1 - self.view_down) * deep, dtype=float
        )

    def underside_band(self, t: Array, d: Drive) -> tuple[Array, Array, Array]:
        """The underside's exposed cells in the camera's band: their radii, radiosities
        and image weights (area inside the cup floor's opening)."""
        m = self.under_open > 0
        tu = t[m, -1]
        e = eps_band(tu)
        j = e * self.band(tu) + (1 - e) * self.underside_view(d, band=True)[m]
        return self.rc[m], j, (self.under_open * self.area_z)[m]

    def underside_line(self, t: Array, d: Drive) -> float:
        """The underside's in-band radiosity at its inner edge, from a straight line in
        radius over its exposed cells weighted by their image area, as the image model
        takes it."""
        r, j, w = self.underside_band(t, d)
        a = np.column_stack([np.ones_like(r), r - self.bore_radius])
        sw = np.sqrt(w)
        c = np.linalg.lstsq(a * sw[:, None], j * sw, rcond=None)[0]
        return float(c[0])

    def step(self, t: Array, dt: float, d: Drive, s: WallSettings) -> Array:
        """The ring's temperatures ``(nr, nz)`` one step of ``dt`` s later."""
        nr, nz = self.nr, self.nz
        coupon = s.anchor_contacts is not None
        n = nr * nz + (1 if coupon else 0)
        k = conductivity(t, s.k_scale, s.board)
        cap = KAOWOOL_DENSITY * KAOWOOL_CP * self.volume.ravel() / dt
        b = np.r_[cap * t.ravel(), np.zeros(n - nr * nz)]
        diag = np.r_[cap, np.zeros(n - nr * nz)]
        rows: list[NDArray[np.int64]] = []
        cols: list[NDArray[np.int64]] = []
        vals: list[Array] = []
        index = np.arange(nr * nz).reshape(nr, nz)

        def edge(p: NDArray[np.int64], q: NDArray[np.int64], c: Array) -> None:
            np.add.at(diag, p, c)
            np.add.at(diag, q, c)
            rows.extend([p, q])
            cols.extend([q, p])
            vals.extend([-c, -c])

        kr = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])
        cr = kr * (2 * np.pi * self.r_e[1:-1])[:, None] * self.dzs[None, :]
        cr /= (self.rc[1:] - self.rc[:-1])[:, None]
        edge(index[:-1].ravel(), index[1:].ravel(), cr.ravel())
        kz = 2 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])
        cz = kz * self.area_z[:, None] / (self.zc[1:] - self.zc[:-1])[None, :]
        edge(index[:, :-1].ravel(), index[:, 1:].ravel(), cz.ravel())
        half = 0.5 * self.dzs[0]
        top = index[:, 0]
        if not coupon:
            c = self.area_z / (half / k[:, 0] + (0.0 if np.isinf(s.h_top) else 1.0 / s.h_top))
            diag[top] += c
            b[top] += c * d.t_top
        else:
            assert s.anchor_contacts is not None
            a = n - 1
            if self.t_anchor is None:
                self.t_anchor = d.t_top
            g = s.anchor_contacts * FOIL_ANCHOR_H * FOIL_ANCHOR_AREA
            diag[a] += ANCHOR_HEAT_CAPACITY / dt + g
            b[a] += ANCHOR_HEAT_CAPACITY / dt * self.t_anchor + g * d.t_top
            on = self.under_anchor > 0
            c = (
                self.under_anchor[on]
                * self.area_z[on]
                / (half / k[on, 0] + 1.0 / (s.anchor_contacts * s.h_anchor_ring))
            )
            edge(top[on], np.full(int(on.sum()), a), c)
        rise = s.cup_rise * (d.t_cup - d.t_room)
        t_floor = d.t_room + rise
        h_outer = s.h_cup if s.h_outer is None else s.h_outer
        if h_outer > 0:
            side = 1.0 + (s.cup_top_rise - 1.0) * (1.0 - self.zc / self.z_bottom)
            c = (
                2
                * np.pi
                * RING_OUTER_RADIUS
                * self.dzs
                / ((RING_OUTER_RADIUS - self.rc[-1]) / k[-1] + 1.0 / h_outer)
            )
            outer = index[-1]
            diag[outer] += c
            b[outer] += c * (d.t_room + side * rise)
        g_env = self.underside_view(d, band=False)
        under = index[:, -1]
        fo = self.under_open
        hr = 4 * s.eps_total * SIGMA_SB * t[:, -1] ** 3
        diag[under] += fo * hr * self.area_z
        b[under] += (
            fo * self.area_z * (s.eps_total * g_env + 3 * s.eps_total * SIGMA_SB * t[:, -1] ** 4)
        )
        c = (1 - fo) * self.area_z / (half / k[:, -1] + 1.0 / s.h_cup)
        diag[under] += c
        b[under] += c * t_floor
        ts = t[0, :]
        _, g_wall = self.wall_radiosity(ts, d, s.eps_total)
        t_gas = d.t_top + (d.t_cup - d.t_top) * (self.zc - self.z_top) / (
            self.z_bottom - self.z_top
        )
        hr = 4 * s.eps_total * SIGMA_SB * ts**3
        bore = index[0]
        diag[bore] += (hr + s.h_gas) * self.area_bore
        b[bore] += self.area_bore * (
            s.eps_total * g_wall + 3 * s.eps_total * SIGMA_SB * ts**4 + s.h_gas * t_gas
        )
        r = np.concatenate([*rows, np.arange(n)])
        q = np.concatenate([*cols, np.arange(n)])
        v = np.concatenate([*vals, diag])
        x = np.asarray(spla.spsolve(sp.csr_matrix((v, (r, q)), shape=(n, n)), b), dtype=np.float64)
        if coupon:
            self.t_anchor = float(x[-1])
        return np.asarray(x[: nr * nz].reshape(nr, nz), dtype=float)


def tie(model: WallModel, t_wall: Array, d: Drive, target: float, tol: float = 0.01) -> float:
    """The one shift, K, of the wall's temperatures over its whole depth (its shape
    kept) that brings the mean of its in-band radiosity over depth to ``target``
    (the camera's one-level wall, as a signal), by secant."""

    def miss(shift: float) -> float:
        return float(model.band_radiosity(t_wall + shift, d).mean() - target)

    a, fa = 0.0, miss(0.0)
    b, fb = 10.0, miss(10.0)
    for _ in range(20):
        if abs(fb - fa) < 1e-12:
            break
        c = b - fb * (b - a) / (fb - fa)
        a, fa, b, fb = b, fb, c, miss(c)
        if abs(b - a) < tol:
            break
    return b


@dataclass
class WallRecord:
    """A run through the model, every ``every`` s.

    Attributes:
        t_s: Output times, s.
        j_total: The wall's total radiosity by depth ``(times, rings)``, W/m², as the
            model gives it (untied).
        tied: For each tie target's name, the tied wall's total radiosity
            ``(times, rings)`` (NaN where the target is missing).
        shift: For each target, the tie's shift of the wall, K.
        underside: The underside's in-band radiosity at its inner edge, the
            camera's signal (a straight line in radius over its cells).
        depth_fraction: The rings' depths, top 0 to bottom 1.
        peak_surface_k: The hottest exposed ring surface at each output, including
            the wall tied to the camera, K.
    """

    t_s: Array
    j_total: Array
    tied: dict[str, Array]
    shift: dict[str, Array]
    underside: Array
    depth_fraction: Array
    peak_surface_k: Array


def simulate(
    model: WallModel,
    times: Array,
    drive_at: Callable[[float], Drive],
    settings: WallSettings,
    targets: dict[str, Callable[[float], float]] | None = None,
    *,
    every: float = 10.0,
    dt_fine: float = 0.5,
    fine_s: float = 1500.0,
    dt_coarse: float = 5.0,
    cancelled: Callable[[], bool] | None = None,
) -> WallRecord:
    """Run the model through ``times`` (s), from the ring's steady state at the first.

    ``targets`` gives, by name, the camera's one-level wall at a time as an in-band
    signal (NaN where there is none); each output is tied to each (:func:`tie`).
    Steps are ``dt_fine`` for the first ``fine_s`` seconds, then ``dt_coarse``.
    """
    model.t_anchor = None
    targets = targets or {}
    d0 = drive_at(float(times[0]))
    t = np.full((model.nr, model.nz), d0.t_top)
    for _ in range(60):
        t = model.step(t, 200.0, d0, settings)
    out_t: list[float] = []
    j_tot: list[Array] = []
    under: list[float] = []
    peak_surface: list[float] = []
    tied: dict[str, list[Array]] = {k: [] for k in targets}
    shifts: dict[str, list[float]] = {k: [] for k in targets}
    x, nxt = float(times[0]), float(times[0])
    while x < times[-1]:
        if cancelled is not None and cancelled():
            raise JobCancelledError("wall model cancelled")
        dt = dt_fine if x - times[0] < fine_s else dt_coarse
        d = drive_at(x + dt)
        t = model.step(t, dt, d, settings)
        x += dt
        if x < nxt:
            continue
        nxt += every
        ts = t[0, :]
        j0, _ = model.wall_radiosity(ts, d, settings.eps_total)
        out_t.append(x)
        j_tot.append(j0)
        under.append(model.underside_line(t, d))
        peak_surface.append(float(t[model.under_open > 0, -1].max(initial=ts.max())))
        for name, target in targets.items():
            goal = target(x)
            if not np.isfinite(goal):
                tied[name].append(np.full(model.nz, np.nan))
                shifts[name].append(np.nan)
                continue
            shift = tie(model, ts, d, goal)
            j1, _ = model.wall_radiosity(ts + shift, d, settings.eps_total)
            tied[name].append(j1)
            shifts[name].append(shift)
            if name == "camera":
                peak_surface[-1] = max(peak_surface[-1], float(ts.max()) + shift)
    return WallRecord(
        t_s=np.asarray(out_t),
        j_total=np.asarray(j_tot),
        tied={k: np.asarray(v) for k, v in tied.items()},
        shift={k: np.asarray(v) for k, v in shifts.items()},
        underside=np.asarray(under),
        depth_fraction=model.depth_fraction,
        peak_surface_k=np.array(peak_surface),
    )


__all__ = [
    "ANCHOR_RING_H",
    "EPS_TOTAL",
    "H_GAS",
    "SIGMA_SB",
    "Band",
    "Drive",
    "WallModel",
    "WallRecord",
    "WallSettings",
    "conductivity",
    "disc_share",
    "eps_band",
    "ring_view_factors",
    "simulate",
    "tie",
]
