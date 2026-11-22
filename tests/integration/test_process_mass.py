"""The whole processing sequence on synthetic bundles: exposure, mass, keyed fit, revision."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.pipeline.process import (
    PRODUCT,
    PRODUCT_1S,
    PRODUCT_1S_COLUMNS,
    PRODUCT_SAMPLES,
    TEMPERATURE_1S_COLUMNS,
    process_run,
)
from capa_analyze.pipeline.products import MASS_FIT, ProductStore
from capa_analyze.pipeline.recipe import ManualWindow, Recipe, resolve
from capa_analyze.pipeline.revision import Revision, RevisionStore
from capa_analyze.specimens import SpecimenDatabase
from capa_analyze.specimens.entries import MeasurementEntry
from capa_analyze.testing import CONTACT_S, SPECIMEN_DRY_MASS_G
from capa_analyze.testing.snapshot import differences, snapshot
from tests.conftest import BundleFactory


def _process(
    path: Path, root: Path, recipe: Recipe | None = None, specimens: SpecimenDatabase | None = None
) -> tuple[Revision, ProductStore]:
    run = Run.open(path)
    store = RevisionStore(root / run.run_id)
    products = ProductStore(root / run.run_id / "store")
    return process_run(run, recipe or resolve(), store, products, specimens=specimens), products


def _codes(revision: Revision) -> dict[str, str]:
    return {q["code"]: q["severity"] for q in revision.json("qa.json")}


def test_revision_holds_the_mass_products(bundle: Path, tmp_path: Path) -> None:
    before = snapshot(bundle)
    revision, products = _process(bundle, tmp_path / "analysis")
    assert differences(before, snapshot(bundle)) == []
    names = {p.name for p in revision.path.iterdir()}
    assert {PRODUCT_1S, PRODUCT_SAMPLES, "summary.json", "qa.json", "provenance.json"} <= names
    assert PRODUCT in names  # the IR frames, with the detected region
    product = revision.table(PRODUCT_1S)
    assert tuple(product.columns) == PRODUCT_1S_COLUMNS
    assert product["time_s"][0] == 0.0 and np.all(np.diff(product["time_s"].to_numpy()) == 1.0)
    # The synthetic IR record ends 3.5 s into the exposure; the walls cover all of it.
    tc = product["tc_back_1_k"].to_numpy()
    assert np.isfinite(tc[:3]).all() and np.isnan(tc[5:]).all()
    for name in ("inner_wall_k", "outer_wall_k", "heater_k"):
        assert product[name].is_finite().all()
    assert set(TEMPERATURE_1S_COLUMNS) <= set(product.columns)
    summary = revision.json("summary.json")
    assert summary["exposure"]["source"] == "contact_switch"
    assert summary["dry_mass_source"] == "bundle"
    assert summary["dry_mass_g"] == SPECIMEN_DRY_MASS_G
    assert summary["diameter_source"] == "bundle_profile" and summary["diameter_mm"] == 69.04
    assert summary["tare_source"] == "window:baseline"
    assert abs(summary["closure_error_g"]) < 0.001
    samples = revision.table(PRODUCT_SAMPLES)
    start = summary["exposure"]["start_s"]
    assert samples["run_time_s"][0] > start and samples["run_time_s"][0] - start <= 0.02
    assert samples["time_s"][0] == 0.0
    assert summary["exposure_origin_run_s"] == pytest.approx(samples["run_time_s"][0])
    # The record is shifted so the tare level equals the dry mass.
    assert samples["mass_g"][0] < SPECIMEN_DRY_MASS_G + 0.3
    codes = _codes(revision)
    assert codes["DRY_MASS_SOURCE"] == "warning" and codes["DIAMETER_SOURCE"] == "warning"
    assert revision.manifest["products"]["mass_fit"] in products.keys(MASS_FIT)
    assert revision.manifest["kind"] == "run"


def test_same_inputs_reuse_the_mass_fit(bundle: Path, tmp_path: Path) -> None:
    first, products = _process(bundle, tmp_path / "a")
    second, _ = _process(bundle, tmp_path / "a")
    assert first.manifest["products"] == second.manifest["products"]
    assert first.json("summary.json")["fit"]["reused"] is False
    assert second.json("summary.json")["fit"]["reused"] is True
    assert first.table(PRODUCT_1S).equals(second.table(PRODUCT_1S))
    changed, _ = _process(
        bundle, tmp_path / "a", resolve(run_settings={"mass.smooth.segments": 40})
    )
    assert changed.manifest["products"]["mass_fit"] != first.manifest["products"]["mass_fit"]
    assert len(products.keys(MASS_FIT)) == 2


def test_dead_contact_switch_uses_the_wall(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    revision, _ = _process(bundle_factory(dead_contact_switch=True), tmp_path / "a")
    exposure = revision.json("summary.json")["exposure"]
    assert exposure["source"] == "wall_temperature"
    assert abs(exposure["heater_on_s"] - CONTACT_S[0]) < 1.0
    assert abs(exposure["heater_off_s"] - CONTACT_S[1]) < 1.5
    assert _codes(revision)["CONTACT_SWITCH_DEAD"] == "warning"


def test_no_source_asks_for_a_manual_window(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    path = bundle_factory(dead_contact_switch=True, wall_channels=False)
    with pytest.raises(CapaAnalyzeError, match="by hand"):
        _process(path, tmp_path / "a")
    manual = Recipe().model_copy(
        update={
            "exposure": Recipe().exposure.model_copy(
                update={"manual": ManualWindow(start_s=17.0, end_s=45.0)}
            )
        }
    )
    revision, _ = _process(path, tmp_path / "a", manual)
    assert revision.json("summary.json")["exposure"]["source"] == "manual"
    assert "EXPOSURE_MANUAL" in _codes(revision)


def test_missing_baseline_falls_back(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    revision, _ = _process(bundle_factory(omit_windows=("baseline",)), tmp_path / "a")
    assert revision.json("summary.json")["tare_source"] == "pre_contact"
    assert _codes(revision)["TARE_FALLBACK_USED"] == "warning"


def test_spikes_are_dropped_and_reported(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    revision, _ = _process(bundle_factory(balance_spikes=(20.0, 30.0)), tmp_path / "a")
    assert revision.json("summary.json")["spikes_dropped"] == 2
    assert "MASS_GLITCHES_DROPPED" in _codes(revision)
    assert revision.table(PRODUCT_SAMPLES)["mass_g"].max() < 30  # type: ignore[operator]


def test_specimen_database_comes_first(bundle: Path, tmp_path: Path) -> None:
    db = SpecimenDatabase.create(tmp_path / "db", "lab", materials={"Red Oak": "RO"})
    db.register("Red Oak", number=1, by="t")
    for mass in (17.61, 17.42):
        db.add(
            MeasurementEntry(
                specimen="RO-1",
                quantity="mass",
                item="wood",
                readings=(mass,),
                by="t",
                at=date(2026, 1, 2),
                phase="preparation",
            )
        )
    db.add(
        MeasurementEntry(
            specimen="RO-1",
            quantity="diameter",
            item="wood",
            readings=(69.1, 69.2, 69.0),
            by="t",
            at=date(2026, 1, 3),
        )
    )
    revision, _ = _process(bundle, tmp_path / "a", specimens=db)
    summary = revision.json("summary.json")
    assert summary["dry_mass_source"] == "specimen_database" and summary["dry_mass_g"] == 17.42
    assert summary["diameter_source"] == "specimen_database"
    assert summary["diameter_mm"] == pytest.approx(69.1)
    assert summary["specimen_id"] == "RO-1"
    codes = _codes(revision)
    assert codes["DIAMETER_SOURCE"] == "info" and "DRY_MASS_SOURCE" not in codes
    assert codes["SPECIMEN_BUNDLE_DIFFERS"] == "info"  # the bundle says 17.5 g
    used = revision.json("provenance.json")["inputs"]["specimen"]
    assert len(used["dry_mass"]["entries"]) == 1 and len(used["diameter"]["entry_sha256"]) == 1


def test_frame_counts_are_a_keyed_product(bundle: Path, tmp_path: Path) -> None:
    roi = EllipseRoi(cx=150.0, cy=110.0, a=50.0, b=35.0, theta_rad=0.4)
    recipe = resolve().with_roi(roi)
    first, products = _process(bundle, tmp_path / "a", recipe)
    assert first.table(PRODUCT).height > 0
    keys = first.manifest["products"]
    assert "frame_counts" in keys and products.has("frame_counts", keys["frame_counts"])
    assert "ir_overview" not in keys  # a drawn region needs no variance image
    window = Recipe().exposure.model_copy(update={"end_buffer_s": 2.0})
    second, _ = _process(bundle, tmp_path / "a", recipe.model_copy(update={"exposure": window}))
    assert second.manifest["products"]["frame_counts"] == keys["frame_counts"]
    assert second.manifest["products"]["mass_fit"] != keys["mass_fit"]
    # The exposure origin moves the frame times, so the solution is new; the counts are not.
    assert second.manifest["products"]["ir_solution"] != keys["ir_solution"]
    cols = ["frame", "mean_roi", "pixels_roi"]
    assert first.table(PRODUCT).select(cols).equals(second.table(PRODUCT).select(cols))


def test_evaluate_spline_grid_option(bundle: Path, tmp_path: Path) -> None:
    sampled, _ = _process(bundle, tmp_path / "a")
    direct, _ = _process(
        bundle, tmp_path / "b", resolve(run_settings={"mass.smooth.grid": "evaluate_spline"})
    )
    a, b = sampled.table(PRODUCT_1S), direct.table(PRODUCT_1S)
    assert a.height == b.height
    assert np.allclose(a["mass_g"].to_numpy(), b["mass_g"].to_numpy(), atol=1e-3)
    # Synthetic samples fall exactly on whole seconds, so both grids agree here.
    assert np.allclose(a["mlr"].to_numpy(), b["mlr"].to_numpy(), rtol=1e-9)
    assert 'grid = "evaluate_spline"' in direct.text("recipe.resolved.toml")
