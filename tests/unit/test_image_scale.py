"""The IR image's scale on the painted face, which follows the sample's thickness."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from capa_analyze.bundle import Run
from capa_analyze.instrument import Registry
from capa_analyze.instrument.models import ImageScale
from capa_analyze.pipeline.ir import face_scale

SCALE = ImageScale(
    mm_per_px=0.5, reference_depth_mm=12.0, camera_distance_mm=400.0, back_layer_mm=0.25
)


def _run(
    profile_mm: float | None = None, manifest_mm: float | None = None, nominal: Any = None
) -> Run:
    extra = {} if nominal is None else {"nominal_thickness_mm": nominal}
    sample = SimpleNamespace(thickness_mm=manifest_mm, extra=extra)
    profile = SimpleNamespace(thickness_mm=profile_mm)
    return cast(
        Run, SimpleNamespace(specimen_profile=profile, manifest=SimpleNamespace(sample=sample))
    )


def test_the_reference_face_keeps_the_measured_scale() -> None:
    assert SCALE.at_depth(12.0) == 0.5
    assert SCALE.at_depth(None) == 0.5


def test_a_higher_face_is_farther_away_and_its_pixels_larger() -> None:
    # 4 mm above the reference face, 404 mm from the camera instead of 400.
    assert SCALE.at_depth(8.0) == pytest.approx(0.5 * 404 / 400)
    assert SCALE.at_depth(16.0) == pytest.approx(0.5 * 396 / 400)


def test_a_coupon_face_sits_its_thickness_and_the_back_layer_down() -> None:
    mm_per_px, facts = face_scale(_run(profile_mm=7.75, manifest_mm=7.0, nominal=7.0), SCALE)
    assert facts["thickness_source"] == "bundle_profile"
    assert facts["face_depth_mm"] == pytest.approx(8.0)
    assert mm_per_px == pytest.approx(0.5 * 404 / 400)


def test_a_slug_has_no_back_layer() -> None:
    mm_per_px, facts = face_scale(_run(nominal=12.0), SCALE, back_layer=False)
    assert facts["thickness_source"] == "manifest_nominal"
    assert mm_per_px == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("run", "source"),
    [
        (_run(manifest_mm=7.0, nominal=6.0), "manifest"),
        (_run(nominal=7.0), "manifest_nominal"),
        (_run(profile_mm=70.0, manifest_mm=7.0), "manifest"),
        (_run(nominal="seven"), "none"),
        (_run(), "none"),
    ],
)
def test_the_thickness_falls_back_in_order(run: Run, source: str) -> None:
    mm_per_px, facts = face_scale(run, SCALE)
    assert facts["thickness_source"] == source
    if source == "none":
        assert mm_per_px == 0.5 and facts["face_depth_mm"] is None
    else:
        assert facts["thickness_mm"] == 7.0


def test_the_builtin_rig_has_the_target_scale() -> None:
    scale = (
        Registry.builtin()
        .resolve(Registry.builtin().entries("rig")[0].entry.applies_from)
        .rig.image_scale
    )
    assert scale.mm_per_px == 0.4912 and scale.reference_depth_mm == 12.0
    # A 7 mm wood coupon's face, 0.25 mm of adhesive and foil under it.
    assert scale.at_depth(7.25) == pytest.approx(0.49713, abs=5e-6)
