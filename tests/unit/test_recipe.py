"""Recipe schema 6: defaults, layering, the background, migration, diff; override files."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.pipeline.recipe import (
    RECIPE_SCHEMA,
    Recipe,
    diff,
    diff_text,
    migrate,
    obsolete_keys,
    obsolete_settings,
    resolve,
    settle_background,
)
from capa_analyze.project import (
    ExposureOverrides,
    OverrideStore,
    RoiDecision,
    RunOverrides,
    SettingDecision,
    WindowDecision,
)
from capa_analyze.project.overrides import IrOverrides

ROI = EllipseRoi(cx=160.5, cy=119.0, a=60.0, b=48.0, theta_rad=0.25)
NOW = datetime(2026, 11, 20, 9, 0, tzinfo=UTC)


def test_defaults_are_production_values() -> None:
    r = Recipe()
    assert r.schema_version == RECIPE_SCHEMA == 6
    e = r.exposure
    assert (e.contact_threshold_v, e.start_buffer_s, e.end_buffer_s) == (0.01, 0.2, 1.0)
    assert (e.removal_rate_k_per_s, e.sustain_s, e.smooth_samples) == (-4.0, 1.0, 10)
    assert e.sources == ("contact_switch", "wall_temperature")
    m = r.mass
    assert (m.despike.window_samples, m.despike.threshold_g) == (51, 5.0)
    assert (m.tare.source, m.tare.window, m.tare.min_samples) == ("method_window", "baseline", 100)
    assert (m.smooth.segments, m.smooth.degree, m.smooth.penalty_order) == (70, 3, 2)
    b = m.smooth.bayes
    assert (b.chains, b.draws, b.tune, b.sampler, b.seed) == (4, 2500, 2500, "nutpie", 42)
    assert (b.lambda_shape, b.lambda_rate, b.sigma_shape, b.sigma_scale) == (
        0.2,
        0.2 / 3,
        2.25,
        1.35,
    )
    assert m.smooth.grid == "interpolate_samples" and m.smooth.axis == "epoch_microseconds"
    assert m.smooth.lambda_method == "v_curve" and m.smooth.lambda_value is None
    assert m.heater_step_on == "mean_5_15_s"
    assert m.closure_limit_g == 0.001 and r.output.grid_s == 1.0


def test_ways_to_choose_the_smoothing_weight() -> None:
    r = Recipe()
    cv = r.with_settings({"mass.smooth.lambda_method": "blocked_cv", "mass.smooth.cv_block_s": 5})
    s = cv.mass.smooth
    assert (s.lambda_method, s.cv_block_s, s.cv_folds, s.cv_rule) == (
        "blocked_cv",
        5.0,
        10,
        "one_se",
    )
    assert 'lambda_method = "blocked_cv"' in cv.to_toml() and cv.digest() != r.digest()
    fixed = r.with_settings({"mass.smooth.lambda_method": "fixed", "mass.smooth.lambda_value": 500})
    assert fixed.mass.smooth.lambda_value == 500.0
    step = r.with_settings({"mass.heater_step_on": "extrapolated"})
    assert step.mass.heater_step_on == "extrapolated"
    with pytest.raises(CapaAnalyzeError, match="lambda_value"):
        r.with_settings({"mass.smooth.lambda_method": "fixed"})
    for bad in (
        {"mass.smooth.lambda_value": 0},
        {"mass.smooth.cv_folds": 1},
        {"mass.smooth.cv_block_s": 0},
        {"mass.smooth.cv_rule": "median"},
        {"mass.smooth.lambda_method": "gcv"},
        {"mass.heater_step_on": "median"},
    ):
        with pytest.raises(CapaAnalyzeError):
            r.with_settings(bad)


def test_layers_and_no_presets() -> None:
    r = resolve()
    assert r.mass.smooth.uncertainty == "analytic" and r.ir.uncertainty.method == "montecarlo"
    assert r.ir.radiometry.background.provider == "auto"
    # A preset named by an older project recipe is read and ignored.
    project = {"schema": 2, "preset": "quick_look", "mass": {"smooth": {"segments": 80}}}
    assert obsolete_keys(project) == ["preset"]
    layered = resolve(project)
    assert layered.mass.smooth.segments == 80 and layered.ir.uncertainty.method == "montecarlo"
    top = resolve(project, run_settings={"mass.smooth.segments": 60})
    assert top.mass.smooth.segments == 60
    with pytest.raises(CapaAnalyzeError, match="no presets"):
        resolve("standard")  # type: ignore[arg-type]
    with pytest.raises(CapaAnalyzeError, match="not valid"):
        resolve(run_settings={"mass.smooth.segmentz": 3})


def test_migration_from_schema_1() -> None:
    old = (
        'schema = 1\n\n[ir]\ncamera = "ir_cam0"\n\n[ir.roi]\nkind = "ellipse"\ncx = 160.5\n'
        "cy = 119.0\na = 60.0\nb = 48.0\ntheta_rad = 0.25\n"
    )
    recipe = Recipe.from_toml(old)
    assert recipe.schema_version == RECIPE_SCHEMA and recipe.ir.roi == ROI
    assert recipe.mass.smooth.segments == 70
    with pytest.raises(CapaAnalyzeError, match="schema 7"):
        migrate({"schema": 7})
    with pytest.raises(ValueError, match="segments"):
        Recipe.from_toml("schema = 2\n[mass]\nsegments = 70\n")


def test_settings_and_diff() -> None:
    a = Recipe()
    b = a.with_settings({"mass.smooth.uncertainty": "bayes", "exposure.end_buffer_s": 0.5})
    assert b.mass.smooth.uncertainty == "bayes" and b.exposure.end_buffer_s == 0.5
    changes = {path for path, _, _ in diff(a, b)}
    assert changes == {"mass.smooth.uncertainty", "exposure.end_buffer_s"}
    assert '-uncertainty = "analytic"' in diff_text(a, b)
    assert a.digest() != b.digest()
    with pytest.raises(CapaAnalyzeError):
        a.with_settings({"exposure.end_buffer_s.x": 1})


def test_override_file_schema_2(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path)
    run_id = "2026-11-09_154440_OX25_RO-70"
    value = RunOverrides(
        run_id=run_id,
        ir=IrOverrides(roi=RoiDecision(author="a", date=NOW, reason="edge", shape=ROI)),
        exposure=ExposureOverrides(
            manual=WindowDecision(author="a", date=NOW, reason="bounce", start_s=10.0, end_s=50.0)
        ),
        settings={
            "mass.smooth.segments": SettingDecision(value=80, author="a", date=NOW, reason="short")
        },
    )
    token = store.save(value, None)
    loaded, token2 = store.load(run_id)
    assert loaded == value and token2 == token
    settings = loaded.recipe_settings()
    assert settings["mass.smooth.segments"] == 80
    assert settings["exposure.manual"] == {"start_s": 10.0, "end_s": 50.0}
    recipe = resolve(run_settings=settings)
    assert recipe.mass.smooth.segments == 80 and recipe.ir.roi == ROI
    assert recipe.exposure.manual is not None and recipe.exposure.manual.end_s == 50.0
    assert store.path(run_id).read_text().startswith("schema = 2\n")


def test_schema_1_override_file_still_reads(tmp_path: Path) -> None:
    run_id = "R1"
    (tmp_path / f"{run_id}.toml").write_text(
        'schema = 1\nrun_id = "R1"\n\n[ir.roi]\nauthor = "a"\ndate = 2026-11-19T18:02:11Z\n'
        'reason = "edge"\n\n[ir.roi.shape]\nkind = "ellipse"\ncx = 1.0\ncy = 2.0\na = 3.0\n'
        "b = 2.0\ntheta_rad = 0.0\n"
    )
    loaded, _ = OverrideStore(tmp_path).load(run_id)
    assert loaded is not None and loaded.ir.roi is not None and loaded.settings == {}
    (tmp_path / "R2.toml").write_text('schema = 9\nrun_id = "R2"\n')
    with pytest.raises(CapaAnalyzeError, match="newer"):
        OverrideStore(tmp_path).load("R2")


def test_schema_2_recipe_reads_with_ir_defaults() -> None:
    old = 'schema = 2\npreset = "standard"\n\n[mass.smooth]\nsegments = 80\n'
    recipe = Recipe.from_toml(old)
    assert recipe.schema_version == RECIPE_SCHEMA == 6
    assert recipe.ir.temperature and recipe.ir.roi is None
    assert recipe.ir.uncertainty.draws == 800
    assert recipe.ir.radiometry.atmosphere.source == "bundle_sensors"


def test_the_background_is_settled_per_run() -> None:
    r = resolve()
    assert r.mass.smooth.noise == "psd_band"
    without = settle_background(r, [])
    settled = without.ir.radiometry.background
    assert (settled.provider, settled.refused, settled.table) == (
        "camera_bands",
        "fraction_table",
        None,
    )
    # Imported tables are used only when named: importing one does not change the recipe.
    tables = ["sha256:" + "a" * 64, "sha256:" + "b" * 64]
    assert settle_background(r, tables) == without
    for provider in ("fraction_table", "band_table", "camera_bands"):
        chosen = r.with_settings({"ir.radiometry.background.provider": provider})
        assert settle_background(chosen, tables) == chosen  # a provider set by hand stays
    assert (
        r.with_settings(
            {"ir.radiometry.background.provider": "camera_bands"}
        ).ir.radiometry.background.refused
        == "stop"
    )


def test_ir_settings_by_dotted_path() -> None:
    r = Recipe().with_settings({"ir.frames.precision": "float64"})
    assert r.ir.frames.precision == "float64"
    with pytest.raises(CapaAnalyzeError):
        Recipe().with_settings({"ir.frames.precision": "float16"})


def test_removed_mask_settings_are_read_and_ignored() -> None:
    """Schema 5's masks and segmentation pin still read, in a recipe and as
    a run's or group's settings, and change nothing."""
    old = (
        'schema = 5\n\n[ir.segmentation]\nconversion = "pinned"\ncalibration = "registry"\n'
        '\n[ir.masks.holes]\nmin_depth_k = 1.5\n\n[ir.masks.attached]\napply = "when_inert"\n'
        '\n[ir.frames]\nprecision = "float64"\n'
    )
    recipe = Recipe.from_toml(old)
    assert recipe.schema_version == 6 and recipe.ir.frames.precision == "float64"
    assert not hasattr(recipe.ir, "masks") and not hasattr(recipe.ir, "segmentation")
    data = {"schema": 5, "ir": {"masks": {"holes": {}}, "segmentation": {}}}
    assert obsolete_keys(data) == ["ir.masks", "ir.segmentation"]
    assert "masks" not in migrate(data)["ir"]
    settings = {
        "ir.masks.attached.apply": "always",
        "ir.segmentation.calibration": "E40_49033158/test_refit",
        "mass.smooth.segments": 60,
    }
    assert obsolete_settings(settings) == [
        "ir.masks.attached.apply",
        "ir.segmentation.calibration",
    ]
    assert (
        resolve(run_settings=settings).digest()
        == resolve(run_settings={"mass.smooth.segments": 60}).digest()
    )
    assert resolve(group_settings=settings).mass.smooth.segments == 60
    assert Recipe().with_settings(settings).mass.smooth.segments == 60
    # A name that only starts like a removed one is not removed.
    with pytest.raises(CapaAnalyzeError, match="not valid"):
        resolve(run_settings={"ir.masksx": 1})


def test_replicates_section_and_group_layer() -> None:
    r = resolve()
    assert r.replicates.length == "truncate" and r.replicates.band == 1
    old = Recipe.from_toml('schema = 3\npreset = "production"\n')
    assert old.replicates == r.replicates
    group = resolve(
        {"replicates": {"band": 2}},
        run_settings={"replicates.length": "available"},
        group_settings={"replicates.length": "truncate", "replicates.band": 1},
    )
    assert group.replicates.band == 1  # the group's setting is over the project's
    assert group.replicates.length == "available"  # and under the run's
    with pytest.raises(CapaAnalyzeError, match="length"):
        resolve(group_settings={"replicates.length": "longest"})
