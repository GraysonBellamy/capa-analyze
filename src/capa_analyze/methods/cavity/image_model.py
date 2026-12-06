"""The image model: the IR image round the painted face, drawn from the cavity's
geometry, blurred by the camera, with each surface's radiance as linear terms.

Surfaces, from the axis outward in the image (depths below the cup's top):

- ``face``: the painted face (foil, slug or target), inside the opening ``r0``
  about the face centre;
- ``bore``: the insulation ring's bore wall, from its top edge (the opening, at
  the face's depth) to its bottom edge (the same radius in m unless tapered, at
  the ring's underside);
- ``ringunder``: the ring's underside, out to the cup floor's opening;
- ``holderbore``: the cup floor's edge and the holder's bore wall, down to the
  corner where the camera sees the bore end;
- ``holderunder``: the holder's underside, out to its outer edge;
- ``beyond``: past the holder's outer edge;
- ``anchor`` (coupon runs, ``r_anchor`` set): the copper anchor ring's
  underside, a narrow annulus from its inner edge out to the bore's top edge,
  which then sits the anchor's thickness below the face. The face ends at the
  anchor.

Each surface has two terms per sector, ``a = 1 − f`` and ``b = f``, ``f`` its
depth fraction (walls) or radial fraction (undersides), so a linear gradient is
allowed; ``c`` is one level. The face's ``a`` and ``b`` are a constant and
``(r / r_face)²``, and ``e`` is a ramp over its last ``edge_px`` for a foil
cooler toward its edge.

Edges are drawn with partial-pixel coverage: each subpixel takes the share of
itself that lies inside an edge, from its distance to the edge, and
neighbouring sectors share the subpixels on their boundary the same way. The
image then changes smoothly as the opening's radius or a centre moves, so a fit
can follow its slope instead of stopping on the steps of a hard-edged drawing.
Each term is blurred only over its own area plus the blur's reach, which gives
the same result as blurring the whole window. The window is drawn with a margin
and cropped after the blur, so its edge pixels get the light blurred in from
outside it.

Centres move with depth. With ``slant`` set (px per m of depth), the ring's
circles follow the face centre along the slant and the cup's and holder's
follow the holder's centre, so the ring can sit off the holder's axis; without
it they are interpolated linearly from the face centre to the holder's.
``taper`` and ``psf2`` are for drawing test images only.

Image positions are displayed pixels, x right and y down; azimuths are degrees
about the face centre; lengths are metres; images are camera counts.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import gaussian_filter

from capa_analyze.methods.cavity.geometry import CavitySetup

Array = NDArray[np.float64]
Term = Literal["a", "b", "c", "e"]
Window = tuple[int, int, int, int]
"""``(x0, y0, width, height)`` of an image window, px."""

SURFACES = ("face", "bore", "ringunder", "holderbore", "holderunder", "beyond", "anchor")
EDGE_PX = 4.0
"""Width of the face's edge term ``e``, px: the foil's last 2 mm read 50 to 60 K
below the rest on wood runs."""
WALL_DEPTH_ITERATIONS = 30


@dataclass(frozen=True, slots=True)
class Geometry:
    """The cavity as one image shows it.

    Attributes:
        setup: The cavity's dimensions and the camera.
        r0: The opening's radius (the bore's top edge), px.
        c_face: ``(x, y)`` of the opening's centre, px.
        c_holder: ``(x, y)`` of the holder's outer edge's centre, px.
        z_face: The face's depth below the cup's top, m.
        sigma: The blur, px.
        shape: Out-of-round terms of the opening ``(a2, b2, a3, b3, ...)``, px.
        slant: Centre shift per m of depth ``(x, y)``, px; None interpolates
            between the face's and the holder's centres.
        taper: The bore's diameter at its bottom minus at its top, m (test images).
        psf2: ``(weight, sigma px)`` of a wider second Gaussian (test images).
        r_anchor: The anchor ring's inner edge about the face centre, px;
            None without an anchor.
        edge_px: Width of the face's edge term, px.
    """

    setup: CavitySetup
    r0: float
    c_face: tuple[float, float]
    c_holder: tuple[float, float]
    z_face: float
    sigma: float
    shape: tuple[float, ...] = ()
    slant: tuple[float, float] | None = None
    taper: float = 0.0
    psf2: tuple[float, float] | None = None
    r_anchor: float | None = None
    edge_px: float = EDGE_PX

    @property
    def z_bore_top(self) -> float:
        """Depth of the bore's top edge: the face's, or the anchor ring's underside, m."""
        anchor = self.setup.dims.anchor_thickness if self.r_anchor is not None else 0.0
        return self.z_face + anchor

    def r_open(self, theta: ArrayLike) -> Array:
        """The opening's radius at azimuth ``theta`` (rad, about the face centre), px."""
        th = np.asarray(theta, dtype=float)
        r = np.full(th.shape, self.r0, dtype=float)
        for k in range(0, len(self.shape), 2):
            n = 2 + k // 2
            r = r + self.shape[k] * np.cos(n * th) + self.shape[k + 1] * np.sin(n * th)
        return r

    def centre(self, z: ArrayLike) -> tuple[Array, Array]:
        """Centre at depth ``z`` m, interpolated from the face centre to the holder's."""
        zh = self.setup.dims.holder_centre_depth
        f = (np.asarray(z, dtype=float) - self.z_face) / (zh - self.z_face)
        cx = self.c_face[0] + f * (self.c_holder[0] - self.c_face[0])
        cy = self.c_face[1] + f * (self.c_holder[1] - self.c_face[1])
        return cx, cy

    def centre_ring(self, z: ArrayLike) -> tuple[Array, Array]:
        """Centre of the insulation ring's circles at depth ``z`` m."""
        if self.slant is None:
            return self.centre(z)
        dz = np.asarray(z, dtype=float) - self.z_face
        return self.c_face[0] + self.slant[0] * dz, self.c_face[1] + self.slant[1] * dz

    def centre_cup(self, z: ArrayLike) -> tuple[Array, Array]:
        """Centre of the cup's and the holder's circles at depth ``z`` m."""
        if self.slant is None:
            return self.centre(z)
        dz = np.asarray(z, dtype=float) - self.setup.dims.holder_centre_depth
        return self.c_holder[0] + self.slant[0] * dz, self.c_holder[1] + self.slant[1] * dz

    @property
    def bore_radius(self) -> float:
        """The bore's radius at its top, m, from ``r0``."""
        cam = self.setup.camera
        return self.r0 * cam.ifov * (cam.distance - self.z_bore_top)

    @property
    def blur_reach(self) -> float:
        """How far the blur reaches, px (each Gaussian is truncated at 4 sigma)."""
        return 4.0 * max(self.sigma, self.psf2[1] if self.psf2 else 0.0)

    def blur(self, img: Array, ss: int) -> Array:
        """Blur a subpixel image with ``ss`` subpixels per pixel."""
        out: Array = gaussian_filter(img, self.sigma * ss, mode="constant")
        if self.psf2:
            w, s2 = self.psf2
            out = (1 - w) * out + w * gaussian_filter(img, s2 * ss, mode="constant")
        return out


def _wall_depth(
    x: Array,
    y: Array,
    geo: Geometry,
    centre: Any,
    radius_of_z: Any,
    z_lo: float,
    z_hi: float,
) -> Array:
    """Depth in ``[z_lo, z_hi]`` at which a wall (radius ``radius_of_z(z)`` m,
    centred at ``centre(z)``) passes through each subpixel, by bisection."""
    cam = geo.setup.camera
    lo = np.full(x.shape, z_lo)
    hi = np.full(x.shape, z_hi)
    for _ in range(WALL_DEPTH_ITERATIONS):
        mid = 0.5 * (lo + hi)
        cx, cy = centre(mid)
        rho = np.hypot(x - cx, y - cy)
        # Deeper, the wall images larger: a subpixel outside the wall's circle at
        # mid is seen deeper.
        deeper = rho > radius_of_z(mid) / (cam.ifov * (cam.distance - mid))
        lo = np.where(deeper, mid, lo)
        hi = np.where(deeper, hi, mid)
    return np.asarray(0.5 * (lo + hi), dtype=np.float64)


def regions(geo: Geometry, x0: int, y0: int, w: int, h: int, ss: int = 4) -> dict[str, Array]:
    """Each surface's coverage of every subpixel of a window.

    Args:
        geo: The geometry.
        x0, y0, w, h: The window, px.
        ss: Subpixels per pixel along each axis.

    Returns:
        ``W`` (7, h·ss, w·ss): each surface's share of each subpixel, in the order
        of :data:`SURFACES`; ``f``: its gradient fraction; ``az`` and ``rho``: each
        subpixel's azimuth (deg) and radius (px) about the face centre;
        ``r_open``: the opening's radius there; ``ramp``: the face's edge ramp.
    """
    d = geo.setup.dims
    cam = geo.setup.camera
    xs = x0 - 0.5 + (np.arange(w * ss) + 0.5) / ss
    ys = y0 - 0.5 + (np.arange(h * ss) + 0.5) / ss
    xx, yy = np.meshgrid(xs, ys)

    def inside(dist: Array) -> Array:
        # The share of a subpixel inside an edge, from its centre's distance inside it, px.
        return np.asarray(np.clip(0.5 + dist * ss, 0.0, 1.0), dtype=np.float64)

    def r_px(radius: float, z: float) -> float:
        return cam.image_radius(radius, z)

    cfx, cfy = geo.c_face
    rho_f = np.hypot(xx - cfx, yy - cfy)
    th_f = np.arctan2(yy - cfy, xx - cfx)
    r_open = geo.r_open(th_f)
    zt = geo.z_bore_top
    r_top = r_open * cam.ifov * (cam.distance - zt)  # the punched bore's radius by azimuth, m
    r_bot = r_top + 0.5 * geo.taper
    z25 = d.cup_depth
    cr = geo.centre_ring(z25)
    rho_r25 = np.hypot(xx - cr[0], yy - cr[1])
    r_bot_px = r_bot / (cam.ifov * (cam.distance - z25))
    cl = geo.centre_cup(z25)
    rho_l25 = np.hypot(xx - cl[0], yy - cl[1])
    r_lip = r_px(0.5 * d.cup_floor_bore, z25)
    cc = geo.centre_cup(d.holder_underside)
    rho_c = np.hypot(xx - cc[0], yy - cc[1])
    zo = d.holder_edge_depth
    co = geo.centre_cup(zo)
    rho_o = np.hypot(xx - co[0], yy - co[1])
    r_out = r_px(0.5 * d.holder_od, zo)
    r_corner = geo.setup.corner_px
    # From the axis outward each surface hides what lies behind it; the anchor
    # (index 6) sits between the face and the bore wall.
    r_face = r_open if geo.r_anchor is None else np.minimum(geo.r_anchor, r_open)
    order = [(0, inside(r_face - rho_f))]
    if geo.r_anchor is not None:
        order.append((6, inside(r_open - rho_f)))
    order += [
        (1, inside(r_bot_px - rho_r25)),
        (2, inside(r_lip - rho_l25)),
        (3, inside(r_corner - rho_c)),
        (4, inside(r_out - rho_o)),
    ]
    cover = np.zeros((7, *xx.shape))
    rest = np.ones(xx.shape)
    for k, e in order:
        cover[k] = rest * e
        rest = rest * (1 - e)
    cover[5] = rest
    f = np.zeros((7, *xx.shape))
    f[0] = (rho_f / r_face) ** 2
    ramp = np.clip((rho_f - (r_face - geo.edge_px)) / geo.edge_px, 0.0, 1.0)
    m = cover[1] > 0
    if m.any():
        rt, rb, zf = r_top[m], r_bot[m], zt
        zz = _wall_depth(
            xx[m],
            yy[m],
            geo,
            geo.centre_ring,
            lambda z: rt + (rb - rt) * (z - zf) / (z25 - zf),
            zf,
            z25,
        )
        f[1][m] = (zz - zf) / (z25 - zf)
    f[2] = np.clip((rho_r25 - r_bot_px) / (r_lip - r_bot_px), 0, 1)
    m = cover[3] > 0
    if m.any():
        r_hb = 0.5 * d.holder_bore
        zz = _wall_depth(
            xx[m], yy[m], geo, geo.centre_cup, lambda z: r_hb, d.holder_top, d.holder_underside
        )
        f[3][m] = (zz - d.holder_top) / (d.holder_underside - d.holder_top)
    f[4] = np.clip((rho_c - r_corner) / (r_out - r_corner), 0, 1)
    return {
        "W": cover,
        "f": f,
        "az": np.degrees(th_f) % 360,
        "rho": rho_f,
        "r_open": r_open,
        "ramp": ramp,
    }


def sector_weights(az: Array, rho: Array, sectors: ArrayLike, ss: int) -> list[Array]:
    """Each subpixel's share in each sector ``[a, b)`` (deg) of consecutive edges;
    neighbouring sectors split the subpixels on their boundary."""
    edges = np.asarray(sectors, dtype=float)
    per_deg = np.deg2rad(1.0) * np.maximum(rho, 1.0) * ss  # subpixels per degree at each radius
    out: list[Array] = []
    for a, b in itertools.pairwise(edges):
        if b - a >= 360:
            out.append(np.ones(az.shape))
            continue
        da = (az - a + 180) % 360 - 180
        db = (b - az + 180) % 360 - 180
        out.append(np.clip(0.5 + da * per_deg, 0, 1) * np.clip(0.5 + db * per_deg, 0, 1))
    return out


def blur_bin(img: Array, geo: Geometry, ss: int, out_shape: tuple[int, int]) -> Array:
    """Blur a subpixel image and average it to pixels, only over its support plus
    the blur's reach."""
    rows = np.flatnonzero(img.any(axis=1))
    cols = np.flatnonzero(img.any(axis=0))
    out = np.zeros(out_shape)
    if rows.size == 0:
        return out
    pad = int(np.ceil(geo.blur_reach * ss)) + ss
    hh, ww = img.shape
    r0 = max(0, (rows[0] - pad) // ss * ss)
    r1 = min(hh, -(-(rows[-1] + 1 + pad) // ss) * ss)
    c0 = max(0, (cols[0] - pad) // ss * ss)
    c1 = min(ww, -(-(cols[-1] + 1 + pad) // ss) * ss)
    bl = geo.blur(img[r0:r1, c0:c1], ss)
    out[r0 // ss : r1 // ss, c0 // ss : c1 // ss] = bl.reshape(
        (r1 - r0) // ss, ss, (c1 - c0) // ss, ss
    ).mean(axis=(1, 3))
    return out


def margin(geo: Geometry) -> int:
    """Pixels drawn round a window so that light blurred in from just outside it counts."""
    return int(np.ceil(geo.blur_reach)) + 1


def default_terms(name: str) -> tuple[Term, ...]:
    """The terms a surface takes unless asked otherwise: one level beyond the
    holder and on the anchor, top and bottom (or inner and outer) elsewhere."""
    return ("c",) if name in ("beyond", "anchor") else ("a", "b")


def basis(
    geo: Geometry,
    window: Window,
    sectors: ArrayLike,
    ss: int = 4,
    terms_of: Mapping[str, Sequence[Term]] | None = None,
    reg: Mapping[str, Array] | None = None,
) -> tuple[Array, list[tuple[str, int, Term]]]:
    """Blurred basis images per surface, sector and term.

    Args:
        geo: The geometry.
        window: The image window.
        sectors: Sector edges, degrees (for example 0, 45, ..., 360).
        ss: Subpixels per pixel.
        terms_of: Terms by surface, from ``a`` (1 − f), ``b`` (f), ``c`` (one level)
            and ``e`` (the face's edge ramp); others take :func:`default_terms`.
        reg: :func:`regions` of the window plus :func:`margin`, if already drawn.

    Returns:
        The images ``(n, h, w)`` in counts per unit level, and their names
        ``(surface, sector, term)``.
    """
    x0, y0, w, h = window
    mg = margin(geo)
    reg = reg or regions(geo, x0 - mg, y0 - mg, w + 2 * mg, h + 2 * mg, ss)
    cover, f = reg["W"], reg["f"]
    terms_of = terms_of or {}
    names: list[tuple[str, int, Term]] = []
    out: list[Array] = []
    for s, sw in enumerate(sector_weights(reg["az"], reg["rho"], sectors, ss)):
        for k, name in enumerate(SURFACES):
            m = cover[k] * sw
            if not m.any():
                continue
            for t in terms_of.get(name, default_terms(name)):
                if t == "a":
                    img = m * (1 - f[k])
                elif t == "b":
                    img = m * f[k]
                elif t == "e":
                    img = m * reg["ramp"]
                else:
                    img = m
                out.append(
                    blur_bin(img, geo, ss, (h + 2 * mg, w + 2 * mg))[mg : mg + h, mg : mg + w]
                )
                names.append((name, s, t))
    return np.array(out), names


def render(
    geo: Geometry,
    window: Window,
    levels: Mapping[tuple[str, Term], float],
    ss: int = 8,
) -> Array:
    """A made-up image: each surface's terms at the given levels, counts.

    For tests and recovery checks. ``levels`` maps ``(surface, term)`` to counts
    per unit term; terms not named are left out (zero).
    """
    terms: dict[str, tuple[Term, ...]] = {name: () for name in SURFACES}
    for name, t in levels:
        terms[name] = (*terms.get(name, ()), t)
    images, names = basis(geo, window, [0.0, 360.0], ss, terms)
    img = np.zeros(images.shape[1:])
    for a, (name, _, t) in zip(images, names, strict=True):
        img += a * levels[(name, t)]
    return img


__all__ = [
    "EDGE_PX",
    "SURFACES",
    "Geometry",
    "Term",
    "Window",
    "basis",
    "blur_bin",
    "default_terms",
    "margin",
    "regions",
    "render",
    "sector_weights",
]
