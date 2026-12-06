"""The recovery cases: the made-up scenes and how each is fitted.

Both sets use the image model's original constants (cup floor 1.0 mm, holder
bore 14.9 mm deep, the camera 409 mm from the cup's top at 0.4912 / 397 rad per
pixel, the holder bore's corner at 79.5 px), and counts from blackbody
radiosity through the mirror and half the air path at 22 % humidity, so the
expected values hold as they were made. Each case changes one thing the
extraction does not know about.

- ``slug``: SLUG_r1 hold 5's levels with the ring off the holder's axis, a flat
  wall (360 to 378 °C) and a steep one (470 to 290 °C); fitted with the wall one
  level and top/bottom, from 0.25 px inside the opening and 0.4 px off its
  centre, and solved with the true opening (``known``).
- ``wood``: DF-72's late levels under a 7.17 mm face, the anchor ring held at
  its edge, the foil cooler over its last 4 px; walls flat (270 to 250 °C) and
  steep (355 to 192 °C).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.instrument import Registry
from capa_analyze.methods.cavity.fit import SCRIPTS, TIES, FitResult, GeometryFit, Ties
from capa_analyze.methods.cavity.geometry import CameraGeometry, CavityDims, CavitySetup
from capa_analyze.methods.cavity.image_model import (
    SURFACES,
    Array,
    Geometry,
    Term,
    Window,
    basis,
    blur_bin,
    margin,
    regions,
)
from capa_analyze.methods.radiometry import atmosphere, planck

MM = 1e-3
IFOV = 0.4912 / 397.0
CAM = 409.0 * MM
SETUP = CavitySetup(
    CavityDims(
        cup_depth=25.0 * MM,
        cup_floor_thickness=1.0 * MM,
        cup_floor_bore=71.9 * MM,
        holder_bore=71.8 * MM,
        holder_bore_depth=14.9 * MM,
        holder_od=87.2 * MM,
        holder_outer_chamfer=0.5 * MM,
        holder_corner_visible=79.5 * IFOV * (CAM - 40.9 * MM),
        ring_bore_nominal=65.0 * MM,
        tube_bore=90.0 * MM,
        tube_length=44.0 * MM,
        anchor_bore=64.6 * MM,
        anchor_thickness=0.66 * MM,
    ),
    CameraGeometry(CAM, IFOV, 1.05, (0.0, 1.5 / 33.4 / MM), ((145.0, 210.0), (335.0, 20.0))),
)
SLANT = SETUP.camera.slant_px_per_m
Z_H = SETUP.dims.holder_centre_depth
NOISE = 10.0


class Converter:
    """Counts against radiosity temperature (°C) through the mirror and the air."""

    def __init__(self, date: dt.date, t_room_k: float) -> None:
        ins = Registry.builtin().resolve(date)
        self.resp = dict(ins.camera.response)
        rho = float(ins.mirror.rho)
        path = float(ins.rig.optical_path.distance_m)
        tau = atmosphere.transmission(
            path / 2, atmosphere.absolute_humidity(22.0, t_room_k), self.resp
        )
        s_room = float(planck.signal(t_room_k, self.resp))
        self.offset = s_room * (1 - tau + tau * (1 - tau) * rho) + tau * (1 - rho) * s_room
        self.gain = tau**2 * rho

    def __call__(self, c: Any) -> float:
        s = (np.asarray(c, float) - self.offset) / self.gain
        return float(np.asarray(planck.temperature(s, self.resp), float)) - 273.15

    def counts(self, t_c: Any) -> Any:
        """°C to counts, for one temperature or an array of them."""
        out = np.asarray(planck.signal(np.asarray(t_c, float) + 273.15, self.resp)) * self.gain
        return float(out + self.offset) if out.ndim == 0 else out + self.offset


def fit_mask(window: Window, c_face: tuple[float, float], r0: float) -> NDArray[np.bool_]:
    """The fit's mask as the cases were run: from 6 px inside the opening to 79 px
    all round and to 100 px in the mirror's clean sectors."""
    x0, y0, w, h = window
    xx, yy = np.meshgrid(np.arange(x0, x0 + w), np.arange(y0, y0 + h))
    rho = np.hypot(xx - c_face[0], yy - c_face[1])
    az = np.degrees(np.arctan2(yy - c_face[1], xx - c_face[0])) % 360
    side = ((az >= 145) & (az <= 210)) | (az >= 335) | (az <= 20)
    return np.asarray((rho > r0 - 6) & ((rho < 79) | (side & (rho < 100))))


def medians(res: FitResult, conv: Converter, edge_as_level: bool = False) -> dict[str, float]:
    vals = res.values()
    out = {}
    for (n, t), c in vals.items():
        level = vals[("face", "b")] + c if edge_as_level and (n, t) == ("face", "e") else c
        out[f"{n}:{t}"] = conv(np.median(level))
    return out


# --- SLUG_r1, hold 5 -------------------------------------------------------------------------

SLUG_CONV = Converter(dt.date(2026, 11, 27), 298.15)
SLUG_WIN: Window = (50, 20, 200, 220)
SLUG_TRUE = Geometry(
    SETUP,
    66.85,
    (150.82, 128.95),
    (149.85, 130.35),
    12.0 * MM,
    1.05,
    (-0.10, -0.13, -0.08, -0.09),
    slant=SLANT,
)
SLUG_LEVELS = {
    "face": (485.0, 485.0),
    "ringunder": (275.0, 201.0),
    "holderbore": (210.0, 200.0),
    "holderunder": (195.0, 159.0),
    "beyond": (93.0, 93.0),
}
SLUG_WALLS = {"flat": (360.0, 378.0), "steep": (470.0, 290.0)}
RAGGED = tuple(0.08 * float(v) for v in np.random.default_rng(1).normal(size=10))
SLUG_CASES: dict[str, dict[str, Any]] = {
    "nothing": {},
    "blur σ 0.95": dict(sigma=0.95),
    "blur σ 1.15": dict(sigma=1.15),
    "blur + 5 % at σ 2.5": dict(psf2=(0.05, 2.5)),
    "blur + 12 % at σ 2.5": dict(psf2=(0.12, 2.5)),
    "slant off 0.3 px in x": dict(slant=(0.3 / (Z_H - 12.0 * MM), SLANT[1])),
    "slant off 0.3 px in y": dict(slant=(0.0, SLANT[1] + 0.3 / (Z_H - 12.0 * MM))),
    "bore 0.2 mm wider at bottom": dict(taper=0.2 * MM),
    "bore 0.2 mm narrower at bottom": dict(taper=-0.2 * MM),
    "face 1 % dimmer at its edge": dict(face_drop=0.01),
    "face 3 % dimmer at its edge": dict(face_drop=0.03),
    "ragged opening (4θ to 8θ)": dict(shape=SLUG_TRUE.shape + RAGGED),
}


def _all_terms(extra: Mapping[str, tuple[Term, ...]] | None = None) -> dict[str, tuple[Term, ...]]:
    terms: dict[str, tuple[Term, ...]] = {k: ("a", "b") for k in SURFACES}
    terms.update(extra or {})
    return terms


def slug_render(geo: Geometry, wall: tuple[float, float], face_drop: float = 0.0) -> Array:
    lv = dict(SLUG_LEVELS, bore=wall)
    x0, y0, w, h = SLUG_WIN
    ss = 8
    mg = margin(geo)
    reg = regions(geo, x0 - mg, y0 - mg, w + 2 * mg, h + 2 * mg, ss)
    images, names = basis(geo, SLUG_WIN, [0.0, 360.0], ss, _all_terms(), reg=reg)
    img = np.zeros(images.shape[1:])
    for a, (name, _, t) in zip(images, names, strict=True):
        img += a * SLUG_CONV.counts(lv[name][0 if t == "a" else 1])
    if face_drop:
        ramp = np.clip((reg["rho"] - (reg["r_open"] - 3.0)) / 3.0, 0, 1) ** 2
        term = blur_bin(reg["W"][0] * ramp, geo, ss, (h + 2 * mg, w + 2 * mg))[
            mg : mg + h, mg : mg + w
        ]
        drop = SLUG_CONV.counts(lv["face"][1]) - SLUG_CONV.counts(25.0)
        img -= face_drop * drop * term
    return img + np.random.default_rng(7).normal(0, NOISE, img.shape)


RULES: dict[str, Ties] = {"tied": TIES, "scripts": SCRIPTS}
"""How each run of the set holds weakly seen terms: the fit's ties, or the scripts'
rule that the logged values were made with."""


def slug_case(job: tuple[str, str], ties: Ties = TIES) -> dict[str, Any]:
    case, wall = job
    kw = dict(SLUG_CASES[case])
    face_drop = kw.pop("face_drop", 0.0)
    img = slug_render(dataclasses.replace(SLUG_TRUE, **kw), SLUG_WALLS[wall], face_drop)
    t = SLUG_TRUE
    start = dataclasses.replace(t, r0=t.r0 - 0.25, c_face=(t.c_face[0] + 0.3, t.c_face[1] - 0.25))
    mask = fit_mask(SLUG_WIN, t.c_face, t.r0)
    out: dict[str, Any] = {"case": case, "wall": wall}
    one: tuple[Term, ...] = ("c",)
    two: tuple[Term, ...] = ("a", "b")
    for label, bore in (("2D one level", one), ("2D top/bottom", two)):
        fit = GeometryFit(img, SLUG_WIN, start, {"bore": bore, "face": ("a", "b")}, mask, ties=ties)
        res = fit.run()
        _, _, r_min = fit.scan_r0(res.geometry, half=0.1, step=0.05)
        g = res.geometry
        out[label] = dict(
            medians(res, SLUG_CONV),
            r0=g.r0 - t.r0,
            r0_scan_min=r_min - t.r0,
            cx=g.c_face[0] - t.c_face[0],
            cy=g.c_face[1] - t.c_face[1],
            rms=res.rms,
        )
    for label, bore in (("known, one level", one), ("known, top/bottom", two)):
        fit = GeometryFit(img, SLUG_WIN, t, {"bore": bore, "face": ("a", "b")}, mask, ties=ties)
        images, names, lv = fit.solve(t)
        known = FitResult(
            t, images, names, lv.coef, lv.keep, lv.residual, np.zeros(0), 0, np.zeros((0, 0))
        )
        out[label] = medians(known, SLUG_CONV)
    return out


# --- DF-72, the steady end ------------------------------------------------------------------

WOOD_CONV = Converter(dt.date(2026, 11, 13), 300.15)
WOOD_WIN: Window = (54, 15, 200, 220)
R_ANCHOR = 64.97
WOOD_TRUE = Geometry(
    SETUP,
    65.90,
    (155.40, 124.10),
    (154.40, 125.25),
    7.17 * MM,
    1.05,
    (0.04, -0.02, 0.03, -0.03),
    slant=SLANT,
    r_anchor=R_ANCHOR,
)
WOOD_LEVELS = {
    "face": (390.0, 387.0),
    "anchor": (330.0, 330.0),
    "ringunder": (190.0, 155.0),
    "holderbore": (158.0, 150.0),
    "holderunder": (140.0, 120.0),
    "beyond": (60.0, 60.0),
}
EDGE_DROP_K = 20.0
WOOD_WALLS = {"flat": (270.0, 250.0), "steep": (355.0, 192.0)}
WOOD_CASES: dict[str, dict[str, Any]] = {
    "nothing": {},
    "blur σ 0.95": dict(sigma=0.95),
    "blur σ 1.15": dict(sigma=1.15),
    "blur + 12 % at σ 2.5": dict(psf2=(0.12, 2.5)),
    "bore 0.2 mm wider at bottom": dict(taper=0.2 * MM),
    "bore 0.2 mm narrower at bottom": dict(taper=-0.2 * MM),
    "anchor edge 0.3 px out": dict(r_anchor=R_ANCHOR + 0.3),
    "foil cools over 6 px, not 4": dict(edge_px=6.0),
    "foil cools 40 K at its edge": dict(edge_drop=40.0),
    "anchor as hot as the foil's edge": dict(anchor_t=367.0),
}
WOOD_TERMS: dict[str, tuple[Term, ...]] = {"face": ("a", "b", "e"), "anchor": ("c",)}


def wood_render(
    geo: Geometry,
    wall: tuple[float, float],
    edge_drop: float = EDGE_DROP_K,
    anchor_t: float | None = None,
) -> Array:
    lv = dict(WOOD_LEVELS, bore=wall)
    if anchor_t is not None:
        lv["anchor"] = (anchor_t, anchor_t)
    terms = _all_terms({**WOOD_TERMS, "beyond": ("c",)})
    images, names = basis(geo, WOOD_WIN, [0.0, 360.0], 8, terms)
    img = np.zeros(images.shape[1:])
    edge_c = WOOD_CONV.counts(lv["face"][1])
    for a, (name, _, t) in zip(images, names, strict=True):
        if (name, t) == ("face", "e"):
            img += a * (WOOD_CONV.counts(lv["face"][1] - edge_drop) - edge_c)
        else:
            img += a * WOOD_CONV.counts(lv[name][0 if t in ("a", "c") else 1])
    return img + np.random.default_rng(7).normal(0, NOISE, img.shape)


def wood_case(job: tuple[str, str], ties: Ties = TIES) -> dict[str, Any]:
    case, wall = job
    kw = dict(WOOD_CASES[case])
    extra = {k: kw.pop(k) for k in ("edge_drop", "anchor_t") if k in kw}
    img = wood_render(dataclasses.replace(WOOD_TRUE, **kw), WOOD_WALLS[wall], **extra)
    t = WOOD_TRUE
    start = dataclasses.replace(t, r0=t.r0 - 0.25, c_face=(t.c_face[0] + 0.3, t.c_face[1] - 0.25))
    mask = fit_mask(WOOD_WIN, t.c_face, t.r0)
    out: dict[str, Any] = {"case": case, "wall": wall}
    one: tuple[Term, ...] = ("c",)
    two: tuple[Term, ...] = ("a", "b")
    for label, bore in (("one level", one), ("top/bottom", two)):
        terms: dict[str, tuple[Term, ...]] = {"bore": bore, **WOOD_TERMS}
        res = GeometryFit(img, WOOD_WIN, start, terms, mask, fit_anchor=False, ties=ties).run()
        out[label] = dict(
            medians(res, WOOD_CONV, edge_as_level=True), r0=res.geometry.r0 - t.r0, rms=res.rms
        )
    return out


def run_job(job: tuple[str, str, str, str]) -> dict[str, Any]:
    """One case in a worker process: ``(rule, kind, case, wall)``."""
    from . import corners

    rule, kind, case, wall = job
    ties = RULES[rule]
    if kind == "corner_slug":
        hold, _, name = case.partition("|")
        return corners.slug_corner(int(hold), name, ties)
    if kind == "corner_wood":
        return corners.wood_corner(case, ties)
    return slug_case((case, wall), ties) if kind == "slug" else wood_case((case, wall), ties)
