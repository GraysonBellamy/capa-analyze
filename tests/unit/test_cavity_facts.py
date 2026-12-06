"""The rig entry's cavity facts and the camera's view of the cavity."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from capa_analyze.instrument import Registry
from capa_analyze.instrument.models import CameraView, CavityFacts, RigEntry


def _rig() -> RigEntry:
    builtin = Registry.builtin()
    return builtin.resolve(builtin.entries("rig")[0].entry.applies_from).rig


def test_the_stack_is_the_calipered_one() -> None:
    cavity = _rig().cavity
    assert cavity is not None
    assert cavity.cup_depth_mm == 25.0
    assert cavity.cup_floor_thickness_mm == 0.889
    assert cavity.holder_bore_depth_mm == 14.75
    assert (cavity.cup_floor_bore_mm, cavity.holder_bore_mm, cavity.holder_od_mm) == (
        71.9,
        71.8,
        87.2,
    )
    assert (cavity.anchor_bore_mm, cavity.anchor_od_mm, cavity.anchor_thickness_mm) == (
        64.6,
        74.9,
        0.66,
    )
    assert cavity.anchor_mass_g == 6.39
    assert (cavity.tube_bore_mm, cavity.tube_length_mm) == (90.0, 44.0)
    assert cavity.ring_bore_nominal_mm == 65.0
    assert cavity.holder_underside_mm == pytest.approx(40.639)
    assert cavity.holder_edge_depth_mm == pytest.approx(40.139)


def test_every_cavity_and_camera_value_names_its_source() -> None:
    rig = _rig()
    assert rig.cavity is not None and rig.camera_view is not None
    for facts in (rig.cavity, rig.camera_view):
        keys = set(type(facts).model_fields) - {"sources", "sigmas"}
        assert keys <= set(facts.sources), keys - set(facts.sources)


def test_the_camera_view_reads_back() -> None:
    view = _rig().camera_view
    assert view is not None
    assert view.blur_sigma_px == 1.05
    assert view.slant_px_per_mm == (0.0, 0.0449)
    assert view.side_sectors_deg == ((145.0, 210.0), (335.0, 20.0))
    assert view.rod_sectors_deg == ()
    assert view.holder_edge_tolerance_px == 0.2
    assert view.sigmas == {
        "blur_px": 0.1,
        "slant_px": 0.3,
        "camera_distance_mm": 13.0,
        "bore_taper_mm": 0.2,
    }


def test_the_pixel_angle_is_derived_from_the_scale_and_the_distance() -> None:
    scale = _rig().image_scale
    assert scale.camera_distance_mm == 393.4
    assert scale.ifov_rad == pytest.approx(0.4912 / 393.4)
    assert scale.ifov_rad * 1e3 == pytest.approx(1.2486, abs=5e-5)
    assert scale.camera_to_cup_top_mm == pytest.approx(405.4)


def test_the_registry_predicts_the_holder_edge_the_runs_show() -> None:
    # The camera distance was taken from this edge, so the two agree by construction;
    # a change to the stack or the scale that broke it would show here.
    assert _rig().expected_holder_edge_px == pytest.approx(95.60, abs=0.005)


def test_the_corrected_distance_moves_a_coupon_face_scale_by_a_hundredth_of_a_percent() -> None:
    scale = _rig().image_scale
    assert scale.at_depth(7.25) == pytest.approx(0.49713, abs=5e-6)
    assert scale.at_depth(12.0) == 0.4912
    old = scale.model_copy(update={"camera_distance_mm": 397.0})
    assert old.at_depth(7.25) == pytest.approx(0.49708, abs=5e-6)


def test_a_circle_images_at_its_radius_over_the_scale_at_its_depth() -> None:
    scale = _rig().image_scale
    assert scale.radius_px(10.0, 12.0) == pytest.approx(10.0 / 0.4912)
    assert scale.radius_px(10.0, 30.0) > scale.radius_px(10.0, 12.0)


def test_a_rig_file_without_cavity_facts_has_none() -> None:
    rig = _rig().model_copy(update={"cavity": None, "camera_view": None})
    assert rig.expected_holder_edge_px is None


def test_cavity_facts_refuse_impossible_values() -> None:
    cavity = _rig().cavity
    assert cavity is not None
    with pytest.raises(ValidationError):
        CavityFacts.model_validate({**cavity.model_dump(), "holder_od_mm": -1.0})
    with pytest.raises(ValidationError):
        CameraView.model_validate({"blur_sigma_px": 1.0, "slant_px_per_mm": (0.0, 0.0)})
