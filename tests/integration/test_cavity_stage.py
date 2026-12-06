"""The cavity bands stage on a synthetic coupon run whose cavity the image model drew."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

import capa_analyze.api as ca
from capa_analyze.app.cavity import cavity_report
from capa_analyze.bundle import Run
from capa_analyze.cli import app
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.export import export_run
from capa_analyze.export.plan import plan_run
from capa_analyze.pipeline.inputs import read_band_table
from capa_analyze.pipeline.process import (
    CAMERA_BAND_TABLE,
    CAVITY_FIT_FILE,
    CAVITY_JSON,
    PRODUCT_CAVITY,
    process_run,
)
from capa_analyze.pipeline.products import CAVITY_FIT, CAVITY_SERIES, ProductStore
from capa_analyze.pipeline.recipe import Recipe, resolve
from capa_analyze.pipeline.revision import Revision, RevisionStore
from capa_analyze.testing import CavityScene
from tests.conftest import BundleFactory

SCENE = CavityScene()
CAVITY: dict[str, Any] = {
    "cavity": SCENE,
    "ir_scene": "cavity",
    "ir_start_s": 4.0,
    "ir_frames": 440,
    "ir_rate_hz": 10.0,
}
"""IR from 4 s (the baseline window) to 48 s, over the whole exposure."""
FAST = {
    "ir.cavity.subpixels": 2,
    "ir.cavity.check_fits": False,
    "ir.uncertainty.method": "none",
}
"""The fit at two subpixels without the two check fits, and no Monte Carlo."""
BORE_MM = 0.05
"""How near the drawn bore the fit comes: the opening within about 0.02 px of the
drawn one (0.02 mm of bore). Under the scripts' rule for a term, which left the
face's centre term out of the solve here, it read 0.14 px inside."""


def _process(path: Path, root: Path, recipe: Recipe) -> tuple[Revision, ProductStore]:
    run = Run.open(path)
    store = RevisionStore(root / run.run_id)
    products = ProductStore(root / run.run_id / "store")
    return process_run(run, recipe, store, products, threads=4), products


def _process_in_project(path: Path, project: Path, recipe: Recipe) -> tuple[Revision, ProductStore]:
    result = ca.process(path, project=project, recipe=recipe, threads=4)
    run_id = result.revision.run.run_id
    return result.revision, ca.open_project(project).products(run_id)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from capa_analyze.testing import BundleSpec, make_bundle

    return make_bundle(tmp_path_factory.mktemp("cavity") / "run", BundleSpec(**CAVITY))


@pytest.fixture(scope="module")
def processed(
    bundle: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Revision, ProductStore, Path]:
    project = tmp_path_factory.mktemp("cavity_project") / "project"
    recipe = resolve().with_settings({**FAST, "ir.radiometry.background.provider": "camera_bands"})
    revision, products = _process_in_project(bundle, project, recipe)
    return revision, products, project


def _codes(revision: Revision) -> dict[str, str]:
    return {q["code"]: q["severity"] for q in revision.json("qa.json")}


def test_the_drawn_surfaces_come_back(processed: tuple[Revision, ProductStore, Path]) -> None:
    revision = processed[0]
    report = cavity_report(revision)
    assert report.ran and report.series is not None
    assert report.holder["radius_px"] == pytest.approx(report.holder["expected_px"], abs=0.05)
    assert report.holder["scale"] == pytest.approx(1.0, abs=5e-4)
    # The corner follows the scale; where its steepest fall sits depends on the holder's
    # temperatures (here about 0.15 px inside the drawn corner), so it is shown, not gated.
    assert report.holder["corner_px"] == pytest.approx(
        report.holder["corner_expected_px"], abs=0.25
    )
    # After contact the cavity is at its drawn values.
    rows = report.series.filter((pl.col("time_s") > 1.0) & pl.col("covered"))
    med = {c[:-2]: float(np.median(rows[c].to_numpy())) for c in rows.columns if c.endswith("_k")}
    wall = 0.5 * sum(SCENE.wall_c) + 273.15
    assert med["wall_one_level"] == pytest.approx(wall, abs=3.0)
    assert med["holder_bore_top"] == pytest.approx(SCENE.holder_bore_c[0] + 273.15, abs=2.0)
    assert med["holder_bore_bottom"] == pytest.approx(SCENE.holder_bore_c[1] + 273.15, abs=2.0)
    assert report.geometry["bore_mm"] == pytest.approx(SCENE.bore_mm, abs=BORE_MM)


def test_a_region_drawn_off_the_face_moves_neither_the_fit_nor_its_pixels(
    processed: tuple[Revision, ProductStore, Path], bundle: Path, tmp_path: Path
) -> None:
    # The fit starts at the region's centre; it is fitted again on the pixels
    # about its first result, so the region's centre does not choose them.
    detected = cavity_report(processed[0])
    cx, cy = detected.geometry["c_face_px"]
    drawn = EllipseRoi(cx=cx + 1.5, cy=cy - 1.0, a=40.0, b=40.0)
    revision, _ = _process(bundle, tmp_path, resolve().with_settings(FAST).with_roi(drawn))
    report = cavity_report(revision)
    assert report.geometry["r0_px"] == pytest.approx(detected.geometry["r0_px"], abs=0.02)
    assert report.geometry["c_face_px"] == pytest.approx([cx, cy], abs=0.02)
    mask, mask_detected = report.images["mask"], detected.images["mask"]
    assert np.count_nonzero(mask != mask_detected) <= 0.002 * np.count_nonzero(mask_detected)


def test_the_revision_holds_the_cavity_files(
    processed: tuple[Revision, ProductStore, Path],
) -> None:
    revision = processed[0]
    files = revision.manifest["files"]
    for name in (PRODUCT_CAVITY, CAVITY_FIT_FILE, CAVITY_JSON, CAMERA_BAND_TABLE):
        assert name in files, name
    table = read_band_table(revision.path / CAMERA_BAND_TABLE)
    assert len(table.band_names) == 43
    assert table.weights.sum() == pytest.approx(1.0)
    prov = revision.json("provenance.json")
    background = prov["inputs"]["ir"]["background"]
    assert background["provider"] == "camera_bands"
    assert background["table"].startswith("camera_bands:")
    assert prov["inputs"]["ir"]["cavity"]["ran"] is True


def test_the_qa_says_what_the_stage_found(processed: tuple[Revision, ProductStore, Path]) -> None:
    codes = _codes(processed[0])
    assert "CAVITY_SKIPPED" not in codes
    assert "CAVITY_HOLDER_EDGE" not in codes
    assert "CAVITY_FIT_UNFINISHED" not in codes
    assert "error" not in codes.values()


def test_a_second_processing_reuses_the_fit_and_the_series(
    processed: tuple[Revision, ProductStore, Path], bundle: Path
) -> None:
    revision, products, project = processed
    assert len(products.keys(CAVITY_FIT)) == 1 and len(products.keys(CAVITY_SERIES)) == 1
    recipe = resolve().with_settings(FAST)  # the background changed: the bands are reused
    again, _ = _process_in_project(bundle, project, recipe)
    reused = again.json("provenance.json")["inputs"]["ir"]["cavity"]["reused"]
    assert reused == {"cavity_fit": True, "cavity_series": True}
    assert len(products.keys(CAVITY_FIT)) == 1 and len(products.keys(CAVITY_SERIES)) == 1
    assert cavity_report(again).geometry == cavity_report(revision).geometry


def test_the_exports_match_their_plan(
    processed: tuple[Revision, ProductStore, Path], tmp_path: Path
) -> None:
    revision = processed[0]
    plan = plan_run(revision, ["cavity_bands"], ["csv"], ["band_table"])
    written = export_run(None, revision, tmp_path, ["cavity_bands"], ["csv"], ["band_table"])
    assert sorted(p.name for p in written) == sorted(p.name for p in plan)
    run_id = revision.run.run_id
    assert (tmp_path / f"{run_id}_band_table.npz").is_file()
    assert read_band_table(tmp_path / f"{run_id}_band_table.npz").band_names[-1] == "aperture"


def test_a_run_without_a_cavity_is_skipped_and_its_numbers_kept(
    bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    disc = bundle_factory(ir_frames=320, ir_rate_hz=10.0)
    recipe = resolve().with_settings({"ir.uncertainty.method": "none"})
    revision, _ = _process(disc, tmp_path / "on", recipe)
    off, _ = _process(disc, tmp_path / "off", recipe.with_settings({"ir.cavity.run": False}))
    assert _codes(revision)["CAVITY_SKIPPED"] == "info"
    assert revision.table("product_1s.parquet").equals(off.table("product_1s.parquet"))
    assert CAMERA_BAND_TABLE not in revision.manifest["files"]


def test_an_ir_scale_target_run_is_skipped(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    target = bundle_factory(ir_frames=320, ir_rate_hz=10.0)
    path = target / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["tags"] = ["real", "capa", "target-a", "ir-scale"]
    path.write_text(json.dumps(manifest))
    revision, _ = _process(
        target, tmp_path, resolve().with_settings({"ir.uncertainty.method": "none"})
    )
    skipped = [q for q in revision.json("qa.json") if q["code"] == "CAVITY_SKIPPED"]
    assert skipped and skipped[0]["severity"] == "info"
    assert "IR scale target runs" in skipped[0]["message"]


def test_camera_bands_without_a_cavity_stop_with_the_remedy(
    bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    disc = bundle_factory(ir_frames=320, ir_rate_hz=10.0)
    recipe = resolve().with_settings(
        {"ir.uncertainty.method": "none", "ir.radiometry.background.provider": "camera_bands"}
    )
    with pytest.raises(CapaAnalyzeError, match="another background"):
        _process(disc, tmp_path, recipe)


def test_camera_bands_give_the_background_on_their_covered_rows(
    processed: tuple[Revision, ProductStore, Path],
) -> None:
    from capa_analyze.pipeline.process import PRODUCT

    revision = processed[0]
    table = read_band_table(revision.path / CAMERA_BAND_TABLE)
    frames = revision.table(PRODUCT)
    ts = frames["time_s"].to_numpy()
    nearest = np.abs(ts[:, None] - table.t_s[None, :]).argmin(axis=1)
    span = (ts >= table.t_s[table.covered].min()) & (ts <= table.t_s[table.covered].max())
    on_rows = span & table.covered[nearest]
    used = frames["background_band_table"].to_numpy()
    assert on_rows.any()
    assert used[on_rows].all() and np.isfinite(frames["background_k"].to_numpy()[on_rows]).all()
    assert not used[~on_rows].any()


def test_changed_check_limits_take_effect_on_a_stored_fit(
    processed: tuple[Revision, ProductStore, Path], bundle: Path
) -> None:
    _, _, project = processed
    strict = {
        "ir.cavity.checks.r0_scan_px": 0.0,
        "ir.cavity.checks.r0_scan_counts": 0.0,
        "ir.cavity.checks.residual_ratio": 1e-6,
    }
    again, _ = _process_in_project(bundle, project, resolve().with_settings({**FAST, **strict}))
    assert again.json("provenance.json")["inputs"]["ir"]["cavity"]["reused"]["cavity_fit"]
    codes = _codes(again)
    assert codes["CAVITY_FIT_UNFINISHED"] == "warning"
    assert codes["CAVITY_RESIDUAL"] == "warning"


def test_a_failure_in_the_stage_warns_unless_its_bands_are_the_background(
    processed: tuple[Revision, ProductStore, Path],
    bundle: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import capa_analyze.pipeline.ir as ir_stage

    def broken(*_: object, **__: object) -> None:
        raise ValueError("a face 20.25 mm below the cup's top leaves a 4.09 mm ring bore")

    _, _, project = processed
    for part in ("run_cavity", "_camera_bands"):
        with monkeypatch.context() as m:
            m.setattr(ir_stage, part, broken)
            revision, _ = _process_in_project(bundle, project, resolve().with_settings(FAST))
            assert _codes(revision)["CAVITY_SKIPPED"] == "warning", part
            assert CAMERA_BAND_TABLE not in revision.manifest["files"], part
            camera = resolve().with_settings(
                {**FAST, "ir.radiometry.background.provider": "camera_bands"}
            )
            with pytest.raises(CapaAnalyzeError, match="another background"):
                _process_in_project(bundle, project, camera)


def test_the_command_reads_the_result(processed: tuple[Revision, ProductStore, Path]) -> None:
    revision, _, project = processed
    run_id = revision.run.run_id
    out = CliRunner().invoke(app, ["ir", "cavity", run_id, "-p", str(project), "--json"])
    assert out.exit_code == 0, out.output
    report = json.loads(out.output)
    assert report["ran"]
    assert report["geometry"]["bore_mm"] == pytest.approx(SCENE.bore_mm, abs=BORE_MM)
    text = CliRunner().invoke(app, ["ir", "cavity", run_id, "-p", str(project)])
    assert "Holder edge against the rig entry" in text.output


NEARER = 1.004
"""A camera 0.4 % nearer than the rig entry says (1.6 mm): its holder edge reads 0.38 px
out, more than the sessions of 2026-11 show (0.26 px), yet the run is measured as it is."""


def test_a_camera_a_little_nearer_is_measured_not_refused(
    processed: tuple[Revision, ProductStore, Path], tmp_path: Path
) -> None:
    from capa_analyze.testing import BundleSpec, make_bundle

    scene = CavityScene(image_scale=NEARER)
    path = make_bundle(tmp_path / "run", BundleSpec(**{**CAVITY, "cavity": scene}))
    camera = resolve().with_settings({**FAST, "ir.radiometry.background.provider": "camera_bands"})
    revision, _ = _process(path, tmp_path / "project", camera)
    report = cavity_report(revision)
    assert report.ran
    assert report.holder["scale"] == pytest.approx(NEARER, abs=5e-4)
    assert "CAVITY_HOLDER_EDGE" not in _codes(revision)
    # The bore, in mm, is the same as at the rig entry's scale: without the run's own
    # scale it would read 0.4 % (0.26 mm) wider.
    level = cavity_report(processed[0]).geometry["bore_mm"]
    assert report.geometry["bore_mm"] == pytest.approx(level, abs=0.05)


def test_a_sloped_synthetic_wall_keeps_its_top_above_its_bottom(tmp_path: Path) -> None:
    from capa_analyze.testing import BundleSpec, make_bundle

    scene = CavityScene(wall_c=(310.0, 190.0))
    path = make_bundle(tmp_path / "run", BundleSpec(**{**CAVITY, "cavity": scene}))
    recipe = resolve().with_settings({**FAST, "ir.cavity.wall": "top_bottom"})
    revision, _ = _process(path, tmp_path / "project", recipe)
    report = cavity_report(revision)
    assert report.ran and report.series is not None
    rows = report.series.filter((pl.col("time_s") > 1.0) & pl.col("covered"))
    top = float(np.median(rows["wall_top_k"].to_numpy()))
    bottom = float(np.median(rows["wall_bottom_k"].to_numpy()))
    one = float(np.median(rows["wall_one_level_k"].to_numpy()))
    assert top == pytest.approx(310.0 + 273.15, abs=8.0)
    assert bottom == pytest.approx(190.0 + 273.15, abs=12.0)
    assert top > one > bottom
    table = read_band_table(revision.path / CAMERA_BAND_TABLE)
    hot = table.covered & (table.t_s > 1.0)
    bore_top = float(np.median(table.t_band_k[hot, table.band_names.index("bore_0")]))
    bore_bot = float(np.median(table.t_band_k[hot, table.band_names.index("bore_19")]))
    assert bore_top > bore_bot + 80.0


def test_a_failed_gate_stops_named_camera_bands_and_the_default_falls_back(tmp_path: Path) -> None:
    from capa_analyze.testing import BundleSpec, make_bundle

    # A camera 2 % nearer than the rig entry: its holder edge reads 1.9 px out, more than
    # the camera's small moves between sessions, so the gate refuses the camera bands.
    scene = CavityScene(image_scale=1.02)
    path = make_bundle(tmp_path / "run", BundleSpec(**{**CAVITY, "cavity": scene}))
    named = resolve().with_settings({**FAST, "ir.radiometry.background.provider": "camera_bands"})
    with pytest.raises(CapaAnalyzeError, match="another setup"):
        _process(path, tmp_path / "named", named)
    revision, _ = _process(path, tmp_path / "auto", resolve().with_settings(FAST))
    codes = _codes(revision)
    assert codes["CAVITY_HOLDER_EDGE"] == "warning"
    assert codes["CAMERA_BANDS_REFUSED"] == "warning"
    facts = revision.json("provenance.json")["inputs"]["ir"]["background"]
    assert facts["provider"] == "fraction_table" and "holder edge" in facts["camera_bands_refused"]
    assert "fraction table (camera bands not used" in cavity_report(revision).background_in_use


def test_camera_bands_carry_the_geometry_s_uncertainty(
    processed: tuple[Revision, ProductStore, Path], bundle: Path
) -> None:
    from capa_analyze.pipeline.process import PRODUCT_1S

    _, _, project = processed
    camera = {**FAST, "ir.radiometry.background.provider": "camera_bands"}
    sigma = {}
    for how in ("geometry", "offset"):
        recipe = resolve().with_settings(
            {**camera, "ir.uncertainty.method": "gum", "ir.cavity.uncertainty": how}
        )
        revision, _ = _process_in_project(bundle, project, recipe)
        sigma[how] = revision.table(PRODUCT_1S)["tc_sigma_reflected_k"].to_numpy()
        if how == "geometry":
            table = read_band_table(revision.path / CAMERA_BAND_TABLE)
            assert table.shifts is not None
            assert set(table.shift_names) == {
                "opening",
                "blur",
                "camera_distance",
                "bore_taper",
                "slant_x",
                "slant_y",
                "anchor_corner",
                "wall_reading",
            }
            assert table.shift_kinds[table.shift_names.index("wall_reading")] == "uniform"
            bore = [i for i, n in enumerate(table.band_names) if n.startswith("bore_")]
            reading = table.shifts[table.shift_names.index("wall_reading")]
            assert np.allclose(reading[:, bore], 22.0) and not reading[:, ~table.camera].any()
            facts = revision.json("provenance.json")["inputs"]["ir"]["background"]
            assert facts["uncertainty"]["opening"]["unit"] == "px"
    hot = np.isfinite(sigma["geometry"]) & np.isfinite(sigma["offset"])
    assert hot.any() and (sigma["geometry"][hot] > 0).all()
    assert not np.allclose(sigma["geometry"][hot], sigma["offset"][hot])
