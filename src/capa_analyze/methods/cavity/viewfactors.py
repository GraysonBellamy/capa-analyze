"""The cavity under the painted face, and how much of it each part of the face sees.

The cavity is axisymmetric. Going down from the face: the insulation ring's
bore (a cylinder from the face, or from the anchor ring under a coupon's foil,
to the ring's underside), the ring's underside, the edge of the cup floor, the
holder's bore and its underside, the gap to the cooled tube, the tube, and the
open end. :func:`cavity_bands` cuts these into the 43 bands the research's band
tables use, with the same names, so a table's band temperatures line up with
them.

:func:`receiver_rows` traces rays from annuli of the face, each ray leaving in a
direction weighted by the cosine to the normal, to the first band it meets.
The share of an annulus's rays that land on a band is the view factor from that
annulus to the band. They are first-hit view factors: reflections inside the
cavity are already in the radiosities a band holds. They change strongly across
the face: near the edge it sees much more of the bore, near the centre more of
the open end and the tube.

The rays are drawn as the research's cavity network draws them
(``capa_thermal`` ``viewfactors._emit_points_dirs`` and ``_hit_t``, the receiver
zones of ``capa_cavity_field.annulus_rows``), so the same dimensions give the
same rows.

Lengths are metres; ``z`` runs down from the face.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from capa_analyze.methods.cavity.geometry import CavityDims

Array = NDArray[np.float64]

ZONES = 48
"""Annuli of the face, equal in width out to the bore's radius."""
RAYS = 30_000
"""Rays traced from each annulus."""
SEED = 711
"""Annulus ``j`` draws its rays from ``default_rng(SEED + j)``."""
MAX_ESCAPE = 1e-3
"""Largest share of an annulus's rays that may meet no band (through a seam)."""
MIN_BORE_DEPTH = 0.005
"""A face this close to the ring's underside, m, is a thickness typed wrong."""

BAND_COUNTS = {
    "bore": 20,
    "ringunder": 2,
    "holderbore": 6,
    "holderunder": 3,
    "cooledwall": 6,
    "ceiling": 3,
}


@dataclass(frozen=True, slots=True)
class Band:
    """One band of the cavity: an annulus (horizontal) or a cylinder (vertical).

    ``z`` runs down from the face. An annulus lies at ``z`` between ``r_in`` and
    ``r_out``; a cylinder of radius ``r`` runs from ``z_top`` to ``z_bot``.
    """

    name: str
    kind: Literal["annulus", "cylinder"]
    r_in: float = 0.0
    r_out: float = 0.0
    z: float = 0.0
    r: float = 0.0
    z_top: float = 0.0
    z_bot: float = 0.0


def cavity_bands(
    dims: CavityDims, face_depth: float, bore: float, *, anchor: bool
) -> tuple[Band, ...]:
    """The cavity's bands under a face ``face_depth`` m below the cup's top.

    Args:
        dims: The cavity's dimensions.
        face_depth: Depth of the painted face: a coupon's thickness and the
            adhesive and foil under it, or a slug's thickness.
        bore: The insulation ring's bore diameter, m: the run's fitted one.
        anchor: Whether the copper anchor ring sits between the face and the
            ring (coupon runs); the bore wall then starts below it.

    Raises:
        ValueError: The ring's bore would be under 5 mm deep.
    """
    z_bore_bot = dims.cup_depth - face_depth
    t_anchor = dims.anchor_thickness if anchor else 0.0
    if z_bore_bot - t_anchor <= MIN_BORE_DEPTH:
        raise ValueError(
            f"a face {face_depth * 1e3:.2f} mm below the cup's top leaves a "
            f"{(z_bore_bot - t_anchor) * 1e3:.2f} mm ring bore; check the sample's thickness"
        )
    r_bore = bore / 2
    z_holder_top = z_bore_bot + dims.cup_floor_thickness
    z_holder_bot = z_holder_top + dims.holder_bore_depth
    z_open = z_holder_bot + dims.tube_length
    r_floor = dims.cup_floor_bore / 2
    r_holder = dims.holder_bore / 2
    r_holder_od = dims.holder_od / 2
    r_tube = dims.tube_bore / 2
    n = BAND_COUNTS

    out: list[Band] = []
    ce = r_bore * np.sqrt(np.linspace(0.0, 1.0, n["ceiling"] + 1))
    for i in range(n["ceiling"]):
        out.append(Band(f"ceiling_{i}", "annulus", r_in=float(ce[i]), r_out=float(ce[i + 1])))
    zb = np.linspace(t_anchor, z_bore_bot, n["bore"] + 1)
    for i in range(n["bore"]):
        top = float(zb[i]) if i > 0 else 0.0  # the top band reaches up past the anchor
        out.append(Band(f"bore_{i}", "cylinder", r=r_bore, z_top=top, z_bot=float(zb[i + 1])))
    ru = np.linspace(r_bore, r_floor, n["ringunder"] + 1)
    for i in range(n["ringunder"]):
        out.append(
            Band(
                f"ringunder_{i}", "annulus", r_in=float(ru[i]), r_out=float(ru[i + 1]), z=z_bore_bot
            )
        )
    out.append(Band("cupfloor_edge", "cylinder", r=r_floor, z_top=z_bore_bot, z_bot=z_holder_top))
    zh = np.linspace(z_holder_top, z_holder_bot, n["holderbore"] + 1)
    for i in range(n["holderbore"]):
        out.append(
            Band(
                f"holderbore_{i}",
                "cylinder",
                r=r_holder,
                z_top=float(zh[i]),
                z_bot=float(zh[i + 1]),
            )
        )
    hu = np.linspace(r_holder, r_holder_od, n["holderunder"] + 1)
    for i in range(n["holderunder"]):
        out.append(
            Band(
                f"holderunder_{i}",
                "annulus",
                r_in=float(hu[i]),
                r_out=float(hu[i + 1]),
                z=z_holder_bot,
            )
        )
    out.append(Band("gap_mouth", "annulus", r_in=r_holder_od, r_out=r_tube, z=z_holder_bot))
    zc = np.linspace(z_holder_bot, z_open, n["cooledwall"] + 1)
    for i in range(n["cooledwall"]):
        out.append(
            Band(
                f"cooledwall_{i}", "cylinder", r=r_tube, z_top=float(zc[i]), z_bot=float(zc[i + 1])
            )
        )
    out.append(Band("aperture", "annulus", r_in=0.0, r_out=r_tube, z=z_open))
    return tuple(out)


def _emit_down(r_in: float, r_out: float, n: int, rng: np.random.Generator) -> tuple[Array, Array]:
    """Ray origins on an annulus of the face and cosine-weighted directions into the cavity."""
    u1, u2, u3 = rng.random(n), rng.random(n), rng.random(n)
    mu = np.sqrt(u1)
    s_t = np.sqrt(1 - mu**2)
    phi = 2 * math.pi * u2
    r = np.sqrt(r_in**2 + (r_out**2 - r_in**2) * u3)
    x = np.stack([r, np.zeros(n), np.zeros(n)], axis=1)
    d = np.stack([s_t * np.cos(phi), s_t * np.sin(phi), mu], axis=1)
    return x, d


def _hit(band: Band, x: Array, d: Array) -> Array:
    """Distance along each ray to ``band``, inf where it misses."""
    n = len(x)
    t = np.full(n, np.inf)
    if band.kind == "annulus":
        dz = d[:, 2]
        ok = np.abs(dz) > 1e-14
        tt = np.where(ok, (band.z - x[:, 2]) / np.where(ok, dz, 1.0), np.inf)
        px = x[:, 0] + tt * d[:, 0]
        py = x[:, 1] + tt * d[:, 1]
        rr = np.hypot(px, py)
        good = ok & (tt > 1e-9) & (rr >= band.r_in - 1e-12) & (rr <= band.r_out + 1e-12)
        t[good] = tt[good]
        return t
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2 * (x[:, 0] * d[:, 0] + x[:, 1] * d[:, 1])
    c = x[:, 0] ** 2 + x[:, 1] ** 2 - band.r**2
    disc = b**2 - 4 * a * c
    ok = (disc >= 0) & (a > 1e-16)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    zlo, zhi = sorted((band.z_top, band.z_bot))
    for sign in (-1.0, 1.0):
        tt = np.where(ok, (-b + sign * sq) / (2 * np.where(ok, a, 1.0)), np.inf)
        pz = x[:, 2] + tt * d[:, 2]
        good = ok & (tt > 1e-9) & (pz >= zlo - 1e-12) & (pz <= zhi + 1e-12)
        t = np.where(good & (tt < t), tt, t)
    return t


@dataclass(frozen=True, eq=False)
class ReceiverRows:
    """View factors from annuli of the face to the cavity's bands.

    Attributes:
        edges: Annulus edges, m (``zones + 1``, from the axis out).
        rows: View factor from each annulus to each band ``(zones, bands)``; each
            row sums to one.
        names: Band names, in the order of the columns.
        escaped: Largest share of an annulus's rays that met no band.
    """

    edges: Array
    rows: Array
    names: tuple[str, ...]
    escaped: float

    def zone(self, radius: ArrayLike) -> NDArray[np.intp]:
        """The annulus each radius (m) lies in; at or beyond the last edge, the last."""
        idx = np.searchsorted(self.edges, np.asarray(radius, dtype=float), side="right") - 1
        return np.asarray(np.clip(idx, 0, len(self.rows) - 1), dtype=np.intp)


def receiver_rows(
    bands: Sequence[Band],
    radius: float,
    *,
    zones: int = ZONES,
    rays: int = RAYS,
    seed: int = SEED,
    max_escape: float = MAX_ESCAPE,
) -> ReceiverRows:
    """View factors from ``zones`` annuli of the face, out to ``radius`` m, to ``bands``.

    A ray that meets no band (through a seam between bands) is dropped and the
    row renormalised.

    Raises:
        ValueError: More than ``max_escape`` of an annulus's rays met no band.
    """
    edges = np.linspace(0.0, radius, zones + 1)
    rows = np.empty((zones, len(bands)))
    worst = 0.0
    for j in range(zones):
        x, d = _emit_down(
            float(edges[j]), float(edges[j + 1]), rays, np.random.default_rng(seed + j)
        )
        nearest = np.full(rays, np.inf)
        hit = np.full(rays, -1, dtype=int)
        for k, band in enumerate(bands):
            tt = _hit(band, x, d)
            take = tt < nearest
            nearest[take], hit[take] = tt[take], k
        found = hit >= 0
        escaped = float(np.mean(~found))
        worst = max(worst, escaped)
        if escaped > max_escape:
            raise ValueError(f"annulus {j}: {escaped:.2%} of the rays met no band")
        rows[j] = np.bincount(hit[found], minlength=len(bands)) / found.sum()
    return ReceiverRows(edges, rows, tuple(b.name for b in bands), worst)


def region_weights(rows: ReceiverRows, radius: ArrayLike) -> tuple[Array, int]:
    """View factors of a region of the face to each band, and how many of its
    pixels lie beyond the bore's radius.

    Every pixel counts equally, so this is the region's area-weighted view
    factor. ``radius`` is each pixel's distance from the cavity's axis on the
    face, m. A pixel beyond the bore's radius is counted in the last annulus.
    """
    r = np.asarray(radius, dtype=float).ravel()
    if r.size == 0:
        raise ValueError("the region has no pixels")
    counts = np.bincount(rows.zone(r), minlength=len(rows.rows)).astype(float)
    beyond = int(np.count_nonzero(r > rows.edges[-1] + 1e-12))
    return np.asarray(counts @ rows.rows / counts.sum(), dtype=np.float64), beyond


__all__ = [
    "BAND_COUNTS",
    "MAX_ESCAPE",
    "RAYS",
    "SEED",
    "ZONES",
    "Band",
    "ReceiverRows",
    "cavity_bands",
    "receiver_rows",
    "region_weights",
]
