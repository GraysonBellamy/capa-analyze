"""The camera bands' geometry inputs: each moves the geometry as it says."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from capa_analyze.methods.cavity.image_model import Geometry
from capa_analyze.pipeline.cavity import (
    SHIFT_INPUTS,
    CavityResult,
    geometry_inputs,
    shifted_geometry,
)

from .cavity_scene import MM, setup


def _geo() -> Geometry:
    s = setup()
    return Geometry(s, 66.0, (150.0, 128.0), (158.6, 121.3), 7.25 * MM, 1.05, slant=(0.0, 44.9))


def test_a_nearer_camera_keeps_the_holder_edge_and_spreads_the_depths() -> None:
    geo = _geo()
    nearer = shifted_geometry(geo, "camera_distance", -13.0)
    assert nearer.setup.holder_edge_px == pytest.approx(geo.setup.holder_edge_px, rel=1e-12)
    # The face, 33 mm further from the camera than the holder's edge, then images
    # smaller against the edge: 13 mm × 33 mm over about (380 mm)².
    anchor = geo.setup.anchor_px(geo.z_face)
    held = dataclasses.replace(geo, r_anchor=anchor)
    moved = shifted_geometry(held, "camera_distance", -13.0, held_anchor=True)
    assert moved.r_anchor == pytest.approx(nearer.setup.anchor_px(geo.z_face))
    assert shifted_geometry(held, "camera_distance", -13.0).r_anchor == anchor
    d = geo.setup.dims
    face = nearer.setup.camera.image_radius(0.5 * d.ring_bore_nominal, geo.z_face)
    before = geo.setup.camera.image_radius(0.5 * d.ring_bore_nominal, geo.z_face)
    assert face / before - 1.0 == pytest.approx(-0.0030, abs=0.0003)


def test_each_input_moves_its_own_part_of_the_geometry() -> None:
    geo = dataclasses.replace(_geo(), r_anchor=65.1)
    assert shifted_geometry(geo, "opening", 0.1).r0 == pytest.approx(66.1)
    assert shifted_geometry(geo, "blur", -0.1).sigma == pytest.approx(0.95)
    assert shifted_geometry(geo, "bore_taper", 0.2).taper == pytest.approx(0.2 * MM)
    depth = geo.setup.dims.holder_centre_depth - geo.z_face
    moved = shifted_geometry(geo, "slant_y", 0.3)
    assert moved.slant is not None and (moved.slant[1] - 44.9) * depth == pytest.approx(0.3)
    assert shifted_geometry(geo, "anchor_corner", -0.108).r_anchor == pytest.approx(64.992)
    assert set(SHIFT_INPUTS.values()) == {"normal", "uniform"}
    with pytest.raises(ValueError):
        shifted_geometry(geo, "wall_reading", 1.0)
    assert np.isfinite(geo.r0)


def test_wall_reading_allowance_is_restricted_to_coupons_and_names_its_basis() -> None:
    geo = dataclasses.replace(_geo(), r_anchor=65.1)
    scan = {"r0_px": [65.8, 66.0, 66.2], "rms": [505.0, 500.0, 505.0]}
    coupon_res = CavityResult(
        True, setup=geo.setup, geometry=geo, r0_scan=scan, settings={"kind": "pyrolysis_test"}
    )
    coupon_inputs = geometry_inputs(coupon_res, {}, True)
    assert coupon_inputs["wall_reading"]["sigma"] == 22.0
    assert coupon_inputs["wall_reading"]["kind"] == "uniform"
    basis = coupon_inputs["wall_reading"]["basis"].lower()
    assert "wood" in basis and "gypsum" in basis and "provisional" in basis

    target_res = CavityResult(
        True, setup=geo.setup, geometry=geo, r0_scan=scan, settings={"kind": "ir_scale_target"}
    )
    assert "wall_reading" not in geometry_inputs(target_res, {}, True)
    assert "wall_reading" not in geometry_inputs(target_res, {}, False)

    slug_res = CavityResult(
        True,
        setup=geo.setup,
        geometry=dataclasses.replace(geo, r_anchor=None),
        r0_scan=scan,
        settings={"kind": "emissivity_slug"},
    )
    assert "wall_reading" not in geometry_inputs(slug_res, {}, False)
