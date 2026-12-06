"""The corner cases: made-up images whose bore wall and ring underside are the wall
model's own (its wall by depth and its underside by radius, curved as the model
has them), drawn as the camera might see them, and fitted as a run's image is.

How the wall and the corner are drawn, one change per case: ``as drawn`` (each
pixel sees the wall at the depth its ray meets), ``depth average`` (every wall
pixel sees the wall's average over depth), ``mixed 3 mm`` (an average over its
depth and below, weight exp(−d / 3 mm)), and ``bevel`` (the bore's bottom corner
broken out at 45° over 0.5 or 1 mm, grading from the wall to the underside).

SLUG_r1 at holds 3 and 5 in the geometry of the slug cases, and DF-72's late
steady state in the geometry of the wood cases, the other surfaces at the
camera's fitted values.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from capa_analyze.methods.cavity.fit import TIES, GeometryFit, Ties
from capa_analyze.methods.cavity.image_model import Array, Geometry, Term, blur_bin, margin, regions

from .cases import (
    MM,
    NOISE,
    SETUP,
    SLUG_CONV,
    SLUG_TRUE,
    SLUG_WIN,
    WOOD_CONV,
    WOOD_WIN,
    Converter,
    fit_mask,
)

DATA = json.loads((Path(__file__).parent / "corners.json").read_text(encoding="utf-8"))
SLUG_CAM: dict[int, dict[str, Any]] = {
    5: {
        "face": (481.6, 492.9),
        "holderbore": (210.1, 205.4),
        "holderunder": (194.1, 159.6),
        "beyond": 91.6,
    },
    3: {
        "face": (277.7, 290.2),
        "holderbore": (106.3, 108.4),
        "holderunder": (100.1, 82.1),
        "beyond": 47.6,
    },
}
"""The camera's fitted values of the surfaces the wall model does not draw, °C."""
WOOD_TRUE = Geometry(
    SETUP,
    66.03,
    (155.46, 123.79),
    (155.46 - 1.06, 123.79 + 1.45),
    7.17 * MM,
    1.05,
    (0.04, -0.02, 0.03, -0.03),
    slant=SETUP.camera.slant_px_per_m,
    r_anchor=64.97,
)
WOOD_FACE, WOOD_EDGE_DROP = (390.0, 387.0), 20.0
WOOD_CAM: dict[str, Any] = {
    "anchor": 338.9,
    "holderbore": (158.3, 151.0),
    "holderunder": (144.0, 118.0),
    "beyond": 64.7,
}
CASES: dict[str, dict[str, Any]] = {
    "as drawn": {},
    "depth average": {"mix": "full"},
    "mixed 3 mm": {"mix": 3.0},
    "as drawn, bevel 0.5 mm": {"bevel": 0.5},
    "as drawn, bevel 1 mm": {"bevel": 1.0},
    "depth average, bevel 0.5 mm": {"mix": "full", "bevel": 0.5},
    "depth average, bevel 1 mm": {"mix": "full", "bevel": 1.0},
    "mixed 3 mm, bevel 1 mm": {"mix": 3.0, "bevel": 1.0},
}


def _wall_counts(
    zfrac: Array, wall_t: Array, conv: Converter, mix: Any, depth_mm: float
) -> tuple[Array, Array]:
    zf = np.linspace(0, 1, 401)
    c = np.asarray(conv.counts(np.interp(zf, zfrac, wall_t)), dtype=float)
    if mix == "full":
        return zf, np.full_like(c, c.mean())
    if mix:
        dz = np.diff(zf).mean() * depth_mm
        out = np.empty_like(c)
        for i in range(len(zf)):
            wgt = np.exp(-(np.arange(len(zf) - i) * dz) / mix)
            out[i] = (wgt * c[i:]).sum() / wgt.sum()
        return zf, out
    return zf, c


def _render(
    geo: Geometry,
    window: tuple[int, int, int, int],
    conv: Converter,
    state: dict[str, Any],
    other: dict[str, Any],
    face: Any,
    mix: Any = None,
    bevel: float = 0.0,
    ss: int = 8,
) -> Array:
    d, cam = geo.setup.dims, geo.setup.camera
    x0, y0, w, h = window
    mg = margin(geo)
    big = (x0 - mg, y0 - mg, w + 2 * mg, h + 2 * mg)
    reg = regions(geo, *big, ss)
    cover, f = reg["W"], reg["f"]
    xs = big[0] - 0.5 + (np.arange(big[2] * ss) + 0.5) / ss
    ys = big[1] - 0.5 + (np.arange(big[3] * ss) + 0.5) / ss
    xx, yy = np.meshgrid(xs, ys)
    z25 = d.cup_depth
    r_top = reg["r_open"] * cam.ifov * (cam.distance - geo.z_bore_top) / MM
    cr = geo.centre_ring(z25)
    r_mm = np.hypot(xx - cr[0], yy - cr[1]) * cam.ifov * (cam.distance - z25) / MM
    zt_mm, z25_mm = geo.z_bore_top / MM, z25 / MM

    def k(t: Any) -> Any:
        return conv.counts(t)

    img = np.zeros(cover.shape[1:])
    img += cover[0] * face(reg, k)
    if geo.r_anchor is not None:
        img += cover[6] * k(other["anchor"])
    zf, wc = _wall_counts(
        np.asarray(state["zfrac"]), np.asarray(state["wall_T"]), conv, mix, z25_mm - zt_mm
    )
    wall_val = np.interp(f[1], zf, wc)
    under_r = np.asarray(state["under_r"]) * 1e3
    under_t = np.asarray(state["under_T"])
    under_val = k(np.interp(r_mm, under_r, under_t))
    if bevel > 0:
        zcut = (z25_mm - bevel - zt_mm) / (z25_mm - zt_mm)
        on_wall = cover[1] * (f[1] > zcut)
        on_under = cover[2] * (r_mm < r_top + bevel)
        top = np.interp(zcut, np.asarray(state["zfrac"]), np.asarray(state["wall_T"]))
        bot = np.interp(r_top + bevel, under_r, under_t)
        s = np.clip((r_mm - r_top) / bevel, 0, 1)
        img += (on_wall + on_under) * (k(top) * (1 - s) + k(bot) * s)
        img += (cover[1] - on_wall) * wall_val + (cover[2] - on_under) * under_val
    else:
        img += cover[1] * wall_val + cover[2] * under_val
    hb, hu = other["holderbore"], other["holderunder"]
    img += cover[3] * (k(hb[0]) * (1 - f[3]) + k(hb[1]) * f[3])
    img += cover[4] * (k(hu[0]) * (1 - f[4]) + k(hu[1]) * f[4])
    img += cover[5] * k(other["beyond"])
    out = blur_bin(img, geo, ss, (big[3], big[2]))[mg : mg + h, mg : mg + w]
    return np.asarray(out + np.random.default_rng(7).normal(0, NOISE, out.shape))


def _fit(
    img: Array,
    window: tuple[int, int, int, int],
    true: Geometry,
    conv: Converter,
    face_terms: tuple[Term, ...],
    wood: bool,
    ties: Ties,
) -> dict[str, dict[str, float]]:
    start = dataclasses.replace(
        true, r0=true.r0 - 0.25, c_face=(true.c_face[0] + 0.3, true.c_face[1] - 0.25)
    )
    mask = fit_mask(window, true.c_face, true.r0)
    out: dict[str, dict[str, float]] = {}
    one: tuple[Term, ...] = ("c",)
    two: tuple[Term, ...] = ("a", "b")
    for label, bore in (("one", one), ("ab", two)):
        terms: dict[str, tuple[Term, ...]] = {"bore": bore, "face": face_terms}
        if wood:
            terms["anchor"] = ("c",)
        res = GeometryFit(img, window, start, terms, mask, fit_anchor=False, ties=ties).run()
        v = {f"{n}:{t}": conv(np.median(c)) for (n, t), c in res.values().items()}
        row = {"r0": res.geometry.r0, "ru_a": v["ringunder:a"], "ru_b": v["ringunder:b"]}
        if not wood:
            row.update(hb_a=v["holderbore:a"], hb_b=v["holderbore:b"])
        row.update(
            {"wall": v["bore:c"]} if bore == one else {"top": v["bore:a"], "bot": v["bore:b"]}
        )
        out[label] = row
    return out


def slug_corner(hold: int, case: str, ties: Ties = TIES) -> dict[str, Any]:
    st = DATA["slug"]["state"]
    state = {
        "zfrac": st["zfrac"],
        "wall_T": st[f"wall_T_{hold}"],
        "under_r": st[f"under_r_{hold}"],
        "under_T": st[f"under_T_{hold}"],
    }
    cam = SLUG_CAM[hold]

    def face(reg: dict[str, Array], k: Any) -> Array:
        return np.asarray(k(cam["face"][0]) * (1 - reg["f"][0]) + k(cam["face"][1]) * reg["f"][0])

    img = _render(SLUG_TRUE, SLUG_WIN, SLUG_CONV, state, cam, face, **CASES[case])
    return _fit(img, SLUG_WIN, SLUG_TRUE, SLUG_CONV, ("a", "b"), wood=False, ties=ties)


def wood_corner(case: str, ties: Ties = TIES) -> dict[str, Any]:
    state = DATA["wood"]["state"]

    def face(reg: dict[str, Array], k: Any) -> Array:
        f0 = reg["f"][0]
        drop = k(WOOD_FACE[1] - WOOD_EDGE_DROP) - k(WOOD_FACE[1])
        return np.asarray(k(WOOD_FACE[0]) * (1 - f0) + k(WOOD_FACE[1]) * f0 + reg["ramp"] * drop)

    img = _render(WOOD_TRUE, WOOD_WIN, WOOD_CONV, state, WOOD_CAM, face, **CASES[case])
    return _fit(img, WOOD_WIN, WOOD_TRUE, WOOD_CONV, ("a", "b", "e"), wood=True, ties=ties)
