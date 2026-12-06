"""A made-up IR scene round the face for the cavity tests: the registry's
cavity and camera, SLUG_r1-like levels, and a counts scale.

Counts are the camera response's blackbody signal (no mirror or air), which is
enough to read temperatures back from a fit and compare them with the truth.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from capa_analyze.instrument import Registry
from capa_analyze.instrument.models import RigEntry
from capa_analyze.methods.cavity.geometry import CameraGeometry, CavityDims, CavitySetup
from capa_analyze.methods.cavity.image_model import Array, Geometry, Term
from capa_analyze.methods.radiometry import planck

MM = 1e-3
SLUG_DATE = "2026-11-27"


@cache
def instruments_rig() -> RigEntry:
    builtin = Registry.builtin()
    return builtin.resolve(builtin.entries("rig")[0].entry.applies_from).rig


@cache
def response() -> dict[str, float]:
    import datetime as dt

    return dict(Registry.builtin().resolve(dt.date.fromisoformat(SLUG_DATE)).camera.response)


@cache
def setup() -> CavitySetup:
    """The registry's cavity and camera, in the image model's units."""
    rig = instruments_rig()
    c, v, s = rig.cavity, rig.camera_view, rig.image_scale
    assert c is not None and v is not None
    dims = CavityDims(
        cup_depth=c.cup_depth_mm * MM,
        cup_floor_thickness=c.cup_floor_thickness_mm * MM,
        cup_floor_bore=c.cup_floor_bore_mm * MM,
        holder_bore=c.holder_bore_mm * MM,
        holder_bore_depth=c.holder_bore_depth_mm * MM,
        holder_od=c.holder_od_mm * MM,
        holder_outer_chamfer=c.holder_outer_chamfer_mm * MM,
        holder_corner_visible=c.holder_corner_visible_mm * MM,
        ring_bore_nominal=c.ring_bore_nominal_mm * MM,
        tube_bore=c.tube_bore_mm * MM,
        tube_length=c.tube_length_mm * MM,
        anchor_bore=c.anchor_bore_mm * MM,
        anchor_thickness=c.anchor_thickness_mm * MM,
    )
    cam = CameraGeometry(
        distance=s.camera_to_cup_top_mm * MM,
        ifov=s.ifov_rad,
        blur_sigma_px=v.blur_sigma_px,
        slant_px_per_m=(v.slant_px_per_mm[0] / MM, v.slant_px_per_mm[1] / MM),
        side_sectors_deg=v.side_sectors_deg,
    )
    return CavitySetup(dims, cam)


def counts(t_c: float) -> float:
    """Counts of a blackbody at ``t_c`` °C."""
    return float(planck.signal(t_c + 273.15, response()))


def celsius(c: float | Array) -> float:
    """°C of ``c`` counts."""
    return float(np.asarray(planck.temperature(np.asarray(c, float), response()))) - 273.15


WINDOW = (50, 20, 200, 220)


def true_geometry(**kw: object) -> Geometry:
    """SLUG_r1 hold 5's geometry with the ring off the holder's axis."""
    s = setup()
    base: dict[str, object] = dict(
        setup=s,
        r0=66.85,
        c_face=(150.82, 128.95),
        c_holder=(149.85, 130.35),
        z_face=12.0 * MM,
        sigma=1.05,
        shape=(-0.10, -0.13, -0.08, -0.09),
        slant=s.camera.slant_px_per_m,
    )
    base.update(kw)
    return Geometry(**base)  # type: ignore[arg-type]


LEVELS_C: dict[tuple[str, Term], float] = {
    ("face", "a"): 485.0,
    ("face", "b"): 485.0,
    ("ringunder", "a"): 275.0,
    ("ringunder", "b"): 201.0,
    ("holderbore", "a"): 210.0,
    ("holderbore", "b"): 200.0,
    ("holderunder", "a"): 195.0,
    ("holderunder", "b"): 159.0,
    ("beyond", "a"): 93.0,
    ("beyond", "b"): 93.0,
}
