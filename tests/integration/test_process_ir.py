"""The IR chain on a synthetic heated disc rendered through the mirror model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.instrument import Registry
from capa_analyze.methods.stats.cube import decode
from capa_analyze.pipeline.inputs import InputStore
from capa_analyze.pipeline.ir import FRAMES_PRODUCT_COLUMNS
from capa_analyze.pipeline.process import PRODUCT, PRODUCT_1S, PRODUCT_PIXELS, process_run
from capa_analyze.pipeline.products import (
    FRAME_COUNTS,
    IR_PIXELS,
    IR_SOLUTION,
    OVERVIEW,
    ProductStore,
)
from capa_analyze.pipeline.recipe import Recipe, resolve
from capa_analyze.pipeline.revision import Revision, RevisionStore
from capa_analyze.testing import CONTACT_S, disc_temperature_k
from tests.conftest import BundleFactory, write_band_table

LONG = {"ir_frames": 320, "ir_rate_hz": 10.0}
"""An IR record from 16 s to 48 s, covering the whole synthetic exposure."""


def _process(
    path: Path,
    root: Path,
    recipe: Recipe,
    *,
    registry: Registry | None = None,
    inputs: InputStore | None = None,
) -> tuple[Revision, ProductStore]:
    run = Run.open(path)
    store = RevisionStore(root / run.run_id)
    products = ProductStore(root / run.run_id / "store")
    revision = process_run(
        run, recipe, store, products, registry=registry, inputs=inputs, threads=2
    )
    return revision, products


def _codes(revision: Revision) -> dict[str, str]:
    return {q["code"]: q["severity"] for q in revision.json("qa.json")}


@pytest.fixture
def disc(bundle_factory: BundleFactory) -> Path:
    return bundle_factory(**LONG)


def test_retrieval_recovers_the_rendered_disc(disc: Path, tmp_path: Path) -> None:
    recipe = resolve().with_settings(
        {"ir.radiometry.background.provider": "channel", "ir.uncertainty.method": "none"}
    )
    revision, products = _process(disc, tmp_path, recipe)
    frames = revision.table(PRODUCT)
    run_s = frames["t_ns"].to_numpy() / 1e9
    truth = disc_temperature_k(run_s)
    t = frames["t_back_k"].to_numpy()
    assert np.isfinite(t).all()
    # Counts are whole numbers: the rendering is exact to about 0.1 K.
    assert np.max(np.abs(t - truth)) < 0.1
    summary = revision.json("summary.json")
    assert summary["region"]["source"] == "ellipse_variance"
    roi = summary["region"]["roi"]
    assert roi["cx"] == pytest.approx(159.5, abs=0.5) and roi["cy"] == pytest.approx(119.5, abs=0.5)
    assert 10_000 < summary["region"]["pixels"] < 13_200
    assert "mask_variant" not in summary  # every pixel of the region counts
    codes = _codes(revision)
    assert codes["ROI_DETECTED"] == "info"
    assert "error" not in codes.values()
    grid = revision.table(PRODUCT_1S)
    tc = grid["tc_back_1_k"].to_numpy()
    # The grid interpolates between exposure frames (time >= 0), as production does.
    ts = frames["time_s"].to_numpy()
    on_grid = np.interp(grid["time_s"].to_numpy(), ts[ts >= 0], truth[ts >= 0])
    assert np.nanmax(np.abs(tc - on_grid)) < 0.1
    assert (grid["tc_ambient_unmeasured"] == 1.0).all()
    cold = on_grid < 368.0  # below the emissivity lookup
    assert (grid["tc_beyond_eps_lookup"].to_numpy()[cold] == 1.0).all()
    assert grid["tc_back_1_sigma_k"].is_nan().all()  # method none
    keys = revision.manifest["products"]
    for kind in (OVERVIEW, FRAME_COUNTS, IR_SOLUTION):
        assert products.has(kind, keys[kind])
    peak = summary["peak_back_temperature_k"]
    assert peak == pytest.approx(float(np.nanmax(on_grid)), abs=0.2)


def test_quick_look_budget(disc: Path, tmp_path: Path) -> None:
    revision, _ = _process(
        disc,
        tmp_path,
        resolve(
            run_settings={
                "ir.uncertainty.method": "gum",
                "ir.radiometry.background.provider": "fraction_table",
            }
        ),
    )
    grid = revision.table(PRODUCT_1S)
    hot = grid.filter(grid["time_s"] > 10.0)
    for col in ("tc_back_1_sigma_k", "tc_sigma_camera_k", "tc_sigma_spatial_k"):
        values = hot[col].to_numpy()
        assert np.isfinite(values).all() and (values >= 0).all()
    sigma = hot["tc_back_1_sigma_k"].to_numpy()
    camera = hot["tc_sigma_camera_k"].to_numpy()
    assert np.all(sigma >= camera)
    # A uniform disc has no spatial scatter.
    assert np.allclose(hot["tc_sigma_spatial_k"].to_numpy(), 0.0, atol=1e-6)
    assert _codes(revision)["BACKGROUND_UNMEASURED"] == "info"


def test_monte_carlo_and_reuse(disc: Path, tmp_path: Path) -> None:
    recipe = resolve(
        run_settings={
            "ir.uncertainty.method": "gum",
            "ir.radiometry.background.provider": "fraction_table",
        }
    ).with_settings({"ir.uncertainty.method": "montecarlo", "ir.uncertainty.draws": 12})
    first, _ = _process(disc, tmp_path, recipe)
    grid = first.table(PRODUCT_1S)
    hot = grid.filter(grid["time_s"] > 10.0)
    assert np.isfinite(hot["tc_back_1_sigma_k"].to_numpy()).all()
    second, _ = _process(disc, tmp_path, recipe)
    assert second.manifest["products"] == first.manifest["products"]
    reused = second.json("provenance.json")["inputs"]["ir"]["reused"]
    assert reused == {
        "overview": True,
        "frame_counts": True,
        "ir_solution": True,
        "ir_pixels": True,
    }
    assert first.table(PRODUCT_1S).equals(second.table(PRODUCT_1S))


def test_product_keys(disc: Path, tmp_path: Path) -> None:
    base = resolve().with_settings({"ir.uncertainty.method": "none"})
    first, _ = _process(disc, tmp_path / "a", base)
    keys = first.manifest["products"]
    # A change of the retrieval only (the lookup floor) reuses the region and its counts.
    lookup = base.with_settings({"ir.radiometry.lookup_floor_delta_k": 60.0})
    second, _ = _process(disc, tmp_path / "a", lookup)
    k2 = second.manifest["products"]
    assert k2[OVERVIEW] == keys[OVERVIEW] and k2[FRAME_COUNTS] == keys[FRAME_COUNTS]
    assert k2[IR_SOLUTION] != keys[IR_SOLUTION]


def test_band_table_background(disc: Path, tmp_path: Path) -> None:
    run = Run.open(disc)
    inputs = InputStore(tmp_path / "inputs" / run.run_id, run.run_id)
    table = write_band_table(tmp_path / "table.npz", run.run_id, 15.0)
    stored = inputs.import_band_table(table, by="test")
    assert inputs.import_band_table(table, by="test").sha256 == stored.sha256
    with pytest.raises(CapaAnalyzeError, match="made for run other"):
        inputs.import_band_table(write_band_table(tmp_path / "x.npz", "other", 5.0), by="test")
    recipe = resolve(
        run_settings={
            "ir.radiometry.background.provider": "band_table",
            "ir.uncertainty.method": "none",
        }
    )
    with pytest.raises(CapaAnalyzeError, match="needs a project"):
        _process(disc, tmp_path / "x", recipe)
    revision, _ = _process(disc, tmp_path / "a", recipe, inputs=inputs)
    grid = revision.table(PRODUCT_1S)
    unmeasured = grid["tc_ambient_unmeasured"].to_numpy()
    assert (unmeasured[:15] == 0.0).all() and (unmeasured[17:] == 1.0).all()
    codes = _codes(revision)
    assert codes["BACKGROUND_FALLBACK_FRAMES"] == "info"
    facts = revision.json("provenance.json")["inputs"]["ir"]["background"]
    assert facts["table"] == stored.ref

    # The default background is the run's camera bands, an imported table only when
    # named; a run without a cavity in its image falls back to the fraction table.
    auto = resolve(run_settings={"ir.uncertainty.method": "none"})
    assert auto.ir.radiometry.background.provider == "auto"
    with_table, _ = _process(disc, tmp_path / "b", auto, inputs=inputs)
    written = Recipe.from_toml(with_table.text("recipe.resolved.toml")).ir.radiometry.background
    assert (written.provider, written.refused) == ("camera_bands", "fraction_table")
    facts = with_table.json("provenance.json")["inputs"]["ir"]["background"]
    assert facts["provider"] == "fraction_table" and "camera_bands_refused" in facts
    assert _codes(with_table)["CAMERA_BANDS_REFUSED"] == "info"


def test_range_mismatch_gives_no_temperature(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    other_range = {"R1": 15161.78, "B": 1401.6, "O": -6103}
    path = bundle_factory(camera_values=other_range)
    revision, _ = _process(path, tmp_path, resolve())
    assert _codes(revision)["IR_CAL_RANGE_MISMATCH"] == "error"
    grid = revision.table(PRODUCT_1S)
    assert grid["tc_back_1_k"].is_nan().all()
    assert grid["inner_wall_k"].is_finite().all()


def test_oxygen_does_not_choose_the_pixels(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    """With no masks every pixel of the region counts, whatever the
    run's oxygen: an unrecorded fraction is not a warning any more."""
    path = bundle_factory(oxygen_fraction=None, **LONG)
    recipe = resolve().with_settings({"ir.uncertainty.method": "none"})
    revision, _ = _process(path, tmp_path, recipe)
    assert "OXYGEN_UNKNOWN" not in _codes(revision)
    summary = revision.json("summary.json")
    assert "mask_variant" not in summary
    frames = revision.table(PRODUCT)
    assert frames.columns == list(FRAMES_PRODUCT_COLUMNS)
    assert (frames["pixels_roi"] == summary["region"]["pixels"]).all()
    exposure = frames.filter(frames["t_ns"] > int(CONTACT_S[0] * 1e9))
    assert np.isfinite(exposure["t_back_k"].to_numpy()).all()
    assert "tc_attached_fraction" not in revision.table(PRODUCT_1S).columns


def test_mean_pixel_temperature_of_an_uneven_disc(
    bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    """Half the disc 40 K hotter, half 40 K colder: the mean of the pixel temperatures is
    the disc's mean temperature; the temperature of the mean signal reads high, because
    the signal grows faster than the temperature."""
    split = 40.0
    path = bundle_factory(disc_split_k=split, **LONG)
    recipe = resolve().with_settings(
        {"ir.radiometry.background.provider": "channel", "ir.uncertainty.method": "none"}
    )
    revision, products = _process(path, tmp_path, recipe)
    pixels = revision.table(PRODUCT_PIXELS)
    arrays = products.get_arrays(IR_PIXELS, revision.manifest["products"][IR_PIXELS])
    assert arrays is not None
    # Every native pixel of the region is on one side of the split: its share of hot
    # pixels sets the region's true mean.
    hot_share = float(np.mean(arrays["pixels"][:, 1] >= 80))
    assert 0.45 < hot_share < 0.55
    frames = revision.table(PRODUCT)
    rows = np.searchsorted(frames["frame"].to_numpy(), pixels["frame"].to_numpy())
    run_s = frames["t_ns"].to_numpy()[rows] / 1e9
    truth = disc_temperature_k(run_s) + split * (2 * hot_share - 1)
    heated = disc_temperature_k(run_s) > 400.0
    mean = pixels["t_mean_pixel_k"].to_numpy()
    assert np.max(np.abs(mean - truth)[heated]) < 0.15
    assert np.all(np.abs(pixels["t_sd_pixel_k"].to_numpy()[heated] - split) < 0.5)
    # The stored pixels decode to the same mean, to the code's 0.02 K steps.
    kelvin = decode(arrays["steps"])
    assert np.allclose(np.nanmean(kelvin, axis=1)[heated], mean[heated], atol=0.02)
    # The temperature of the region's mean signal is above the mean temperature.
    signal = frames["t_back_k"].to_numpy()[rows]
    bias = (signal - mean)[heated]
    assert np.all(bias > 0.5) and np.all(bias < 10.0)
    # At the pixel frames the reported series is the pixel mean; the 1 s columns follow it.
    assert np.allclose(frames["t_mean_pixel_k"].to_numpy()[rows], mean, equal_nan=True)
    grid = revision.table(PRODUCT_1S)
    hot = grid.filter(grid["time_s"] > 10.0)
    assert np.all(np.abs(hot["tc_back_1_spread_k"].to_numpy() - split) < 0.5)
    summary = revision.json("summary.json")
    assert summary["back_temperature_quantity"] == "mean_pixel_temperature"
    assert summary["region"]["native_pixels"] == arrays["pixels"].shape[0]


def test_production_quantity_skips_the_pixels(disc: Path, tmp_path: Path) -> None:
    """``temperature_of_mean_signal`` is production's TC back 1: no pixel temperatures."""
    recipe = resolve().with_settings(
        {
            "ir.radiometry.background.provider": "channel",
            "ir.uncertainty.method": "none",
            "ir.radiometry.quantity": "temperature_of_mean_signal",
        }
    )
    revision, _ = _process(disc, tmp_path, recipe)
    assert IR_PIXELS not in revision.manifest["products"]
    assert PRODUCT_PIXELS not in revision.manifest["files"]
    frames = revision.table(PRODUCT)
    assert frames["t_mean_pixel_k"].is_nan().all()
    grid = revision.table(PRODUCT_1S)
    ts = frames["time_s"].to_numpy()
    t = frames["t_back_k"].to_numpy()
    expected = np.interp(grid["time_s"].to_numpy(), ts[ts >= 0], t[ts >= 0])
    assert np.allclose(grid["tc_back_1_k"].to_numpy(), expected, equal_nan=True)
    assert grid["tc_back_1_spread_k"].is_nan().all()


def test_bonded_region_filter(disc: Path, tmp_path: Path) -> None:
    """The bonded-region filter narrows the region; the temperature of a uniform disc
    is the same over any part of it; one changed number reuses the pixel temperatures."""
    base = resolve().with_settings(
        {"ir.radiometry.background.provider": "channel", "ir.uncertainty.method": "none"}
    )
    whole, _ = _process(disc, tmp_path, base)
    bonded = base.with_settings({"ir.filter.name": "bonded_region"})
    revision, _ = _process(disc, tmp_path, bonded)
    keys, whole_keys = revision.manifest["products"], whole.manifest["products"]
    assert keys[IR_PIXELS] == whole_keys[IR_PIXELS]  # the circle's pixels, reused
    assert keys[FRAME_COUNTS] != whole_keys[FRAME_COUNTS]  # over the filtered region
    summary = revision.json("summary.json")
    f = summary["filter"]
    assert f["name"] == "bonded_region" and f["steps"] == 6
    # The record ends 2 s after heater-off: the heater-off step cannot be read, and the
    # exposure is shorter than the sudden-fall step's start.
    assert set(f["skipped"]) == {"heater_off_loss", "sudden_fall"}
    codes = _codes(revision)
    assert codes["FILTER_STEP_SKIPPED"] == "info"
    assert 0.2 < f["kept_share"] < 0.9
    assert summary["region"]["pixels"] < whole.json("summary.json")["region"]["pixels"]
    maps = revision.arrays("filter_region.npz")
    assert maps["region"].sum() == summary["region"]["native_pixels"]
    assert (maps["region"] <= maps["circle"]).all() and "measure/ring_deviation" in maps
    grid, ref = revision.table(PRODUCT_1S), whole.table(PRODUCT_1S)
    hot = grid["time_s"].to_numpy() > 5.0
    assert (
        np.nanmax(np.abs(grid["tc_back_1_k"].to_numpy() - ref["tc_back_1_k"].to_numpy())[hot])
        < 0.05
    )
    recorded = Recipe.from_toml(revision.text("recipe.resolved.toml")).ir.filter
    assert recorded.definition is not None and len(recorded.definition["step"]) == 6

    wider = bonded.with_settings({"ir.filter.changes.margin.guard_mm": 6.0})
    again, _ = _process(disc, tmp_path, wider)
    reused = again.json("provenance.json")["inputs"]["ir"]["reused"]
    assert reused["ir_pixels"] and not reused["frame_counts"]
    assert again.json("summary.json")["filter"]["kept_share"] < f["kept_share"]


def test_a_filter_that_leaves_nothing(disc: Path, tmp_path: Path) -> None:
    recipe = resolve().with_settings(
        {
            "ir.radiometry.background.provider": "channel",
            "ir.uncertainty.method": "none",
            "ir.filter.name": "bonded_region",
            "ir.filter.changes.edge_trim.edge_mm": 40.0,
        }
    )
    revision, _ = _process(disc, tmp_path, recipe)
    assert _codes(revision)["REGION_EMPTY"] == "warning"
    grid = revision.table(PRODUCT_1S)
    assert grid["tc_back_1_k"].is_nan().all() and grid["tc_back_1_sigma_k"].is_nan().all()
    summary = revision.json("summary.json")
    assert summary["filter"]["kept_share"] == 0.0 and summary["region"]["pixels"] == 0
    assert summary["peak_back_temperature_k"] is None
    assert PRODUCT_PIXELS not in revision.manifest["files"]
    # The frames still describe the whole region, for viewing: the nominal, no band.
    frames = revision.table(PRODUCT)
    assert frames["t_mean_pixel_k"].is_nan().all()
    exposure = frames.filter(frames["time_s"] > 5.0)
    assert exposure["t_back_k"].is_finite().all() and exposure["sigma_total"].is_nan().all()


def test_a_region_judged_early_ends_the_record(disc: Path, tmp_path: Path) -> None:
    recipe = resolve().with_settings(
        {
            "ir.radiometry.background.provider": "channel",
            "ir.uncertainty.method": "none",
            "ir.filter.name": "bonded_region",
            "ir.filter.judge_at_s": 20.0,
        }
    )
    revision, _ = _process(disc, tmp_path, recipe)
    f = revision.json("summary.json")["filter"]
    assert f["judged_at_s"] == 20.0 and f["judged_at_s"] < f["heater_off_s"] - 1.0
    grid = revision.table(PRODUCT_1S)
    t = grid["time_s"].to_numpy()
    tc = grid["tc_back_1_k"].to_numpy()
    assert np.isfinite(tc[(t > 2) & (t <= 20)]).all() and np.isnan(tc[t > 20]).all()
    assert np.isnan(grid["tc_back_1_sigma_k"].to_numpy()[t > 20]).all()
