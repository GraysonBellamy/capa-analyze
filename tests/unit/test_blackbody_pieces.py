"""The aperture detector, the block statistics and the run kinds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.methods.roi.aperture import radial_profile, threshold_aperture
from capa_analyze.methods.stats.blocks import block_stats
from tests.conftest import BundleFactory


def test_the_aperture_of_a_disc() -> None:
    y, x = np.mgrid[0:240, 0:320]
    image = np.where(np.hypot(x - 150.3, y - 101.7) <= 17.0, 24000.0, 9200.0)
    image[5, 5] = 30000.0  # a hot pixel is not the aperture
    ap = threshold_aperture(image)
    assert ap.cx == pytest.approx(150.3, abs=0.1) and ap.cy == pytest.approx(101.7, abs=0.1)
    assert ap.r_px == pytest.approx(17.0, abs=0.3)
    assert ap.axis_ratio == pytest.approx(1.0, abs=0.02)
    assert ap.background == 9200.0
    prof = radial_profile(image, ap)
    assert prof.centre_level == 24000.0 and prof.outer_level == 9200.0
    assert 15.5 < prof.r90 < prof.r10 < 18.5 and prof.falloff_06r == 0.0
    with pytest.raises(ValueError, match="brighter"):
        threshold_aperture(np.zeros((10, 10)))


def test_block_stats() -> None:
    t = np.arange(0.0, 65.0, 1.0)  # three whole 20 s blocks and 5 s left over
    values = np.where(t < 20, 1.0, np.where(t < 40, 2.0, np.where(t < 60, 3.0, 100.0)))
    s = block_stats(t, values, 20.0)
    assert s.block_std == pytest.approx(np.std([1.0, 2.0, 3.0]))  # the tail is left out
    assert s.n == 65 and s.mean == pytest.approx(values.mean())
    flat = block_stats(t, 5.0 + 0.1 * t, 20.0)
    assert flat.slope_per_min == pytest.approx(6.0)
    few = block_stats(np.array([0.0, 1.0]), np.array([1.0, np.nan]), 20.0)
    assert few.n == 1 and np.isnan(few.mean)
    one_block = block_stats(np.arange(10.0), np.arange(10.0), 20.0)
    assert one_block.block_std == 0.0


@pytest.mark.parametrize(
    ("tags", "procedure", "kind"),
    [
        (["synthetic"], "capa.builtin.recipe_runner", "pyrolysis_test"),
        (
            ["real", "calibration", "blackbody", "flir-e40"],
            "capa.builtin.free_run",
            "blackbody_calibration",
        ),
        (
            ["real", "heat-flux", "tune", "hf-transient"],
            "capa.builtin.heat_flux_tune",
            "heat_flux_tune",
        ),
        (["real", "heat-flux", "hf-transient"], "capa.builtin.recipe_runner", "heat_flux"),
        (["slug"], "capa.builtin.recipe_runner", "emissivity_slug"),
        (["real", "capa", "target-a", "ir-scale"], "capa.builtin.recipe_runner", "ir_scale_target"),
        (["real", "target-b"], "capa.builtin.recipe_runner", "ir_scale_target"),
        ([], "capa.builtin.free_run", "free_run"),
    ],
)
def test_run_kinds(
    bundle_factory: BundleFactory, tags: list[str], procedure: str, kind: str
) -> None:
    bundle: Path = bundle_factory()
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["tags"] = tags
    manifest["procedure"] = {"id": procedure, "version": "0.1"}
    path.write_text(json.dumps(manifest))
    assert Run.open(bundle).kind == kind
