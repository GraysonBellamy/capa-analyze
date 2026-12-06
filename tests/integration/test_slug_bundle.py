"""The emissivity extraction from a slug run's bundle, on a recording rendered with a known ε."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from capa_analyze.app import calibration as app_cal
from capa_analyze.app.inputs import init_registry
from capa_analyze.bundle import Run
from capa_analyze.cli.main import app
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.instrument import Registry
from capa_analyze.pipeline import slug, slug_bundle
from capa_analyze.testing import (
    SLUG_SPEC,
    SLUG_WINDOWS_S,
    SlugScene,
    make_bundle,
    slug_face,
    slug_plate_mask,
)
from capa_analyze.testing.bundle import BundleSpec

SCENE = SlugScene()
SPEC = BundleSpec(slug=SCENE).with_(**SLUG_SPEC)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_bundle(tmp_path_factory.mktemp("slug"), SPEC)


@pytest.fixture(scope="module")
def found(bundle: Path) -> slug_bundle.BundleRows:
    return slug_bundle.rows_from_bundle(Run.open(bundle), Registry.builtin())


def test_the_region_is_around_the_tip_and_leaves_the_plate_out(
    found: slug_bundle.BundleRows,
) -> None:
    cx, cy, _ = slug_face(SPEC)
    region = found.region
    assert region.tip == pytest.approx((cx, cy), abs=0.75)
    # The bundle's 7 mm slug puts its face 5 mm above the registry's reference face.
    assert region.radius_px == pytest.approx(5.0 / (0.4912 * (1 + (12.0 - 7.0) / 393.4)))
    plate = slug_plate_mask(SPEC)
    assert not (region.mask & plate).any()
    facts = region.facts()
    assert 0 < facts["excluded_pixels"] < facts["circle_pixels"]
    assert facts["pixels"] == int(region.mask.sum())
    assert region.cold_window == "baseline" and region.hot_window == "hold#3"
    # Within 3 row and column steps of the plate, nothing is kept.
    y, x = np.nonzero(plate)
    yy, xx = np.nonzero(region.mask)
    steps = np.abs(xx[:, None] - x[None, :]) + np.abs(yy[:, None] - y[None, :])
    assert steps.min() == 4


def test_rows_carry_their_windows_and_the_room(found: slug_bundle.BundleRows) -> None:
    rows = found.rows
    assert rows.window is not None and rows.window_n is not None
    assert {"baseline", "approach", "hold", "cooldown"} <= set(rows.window.tolist())
    assert sorted(set(rows.window_n[rows.window == "hold"].tolist())) == [1, 2, 3]
    assert found.rh_percent == pytest.approx(30.0)
    assert found.distance_m == pytest.approx(0.3)
    # Air and mirror at the room sensor, per row.
    np.testing.assert_allclose(rows.t_atm_k, 22.0 + 0.01 * rows.t_s + 273.15, atol=0.02)
    np.testing.assert_array_equal(rows.t_atm_k, rows.t_mirror_k)
    # At 8 Hz and 2 Hz samples, a row averages about four frames.
    hold = rows.window == "hold"
    assert np.median(found.row_frames[hold]) == 4
    assert found.facts["background"] == {"provider": "fraction_table"}


def test_the_holds_give_back_the_paint_emissivity(found: slug_bundle.BundleRows) -> None:
    ins = found.instruments
    x = slug.extract(
        found.rows,
        ins.camera,
        ins.mirror,
        rh_percent=found.rh_percent,
        distance_m=found.distance_m,
    )
    rows = x.rows
    assert rows.window is not None
    # The table takes the usable rows of the holds and nothing else.
    assert x.valid.any()
    assert np.all(rows.window[x.valid] == "hold")
    assert x.valid.sum() == (x.usable & (rows.window == "hold")).sum()
    # A hold's first row also averages frames from the end of the (steep) ramp.
    starts = np.array([s for name, s, _ in SLUG_WINDOWS_S if name == "hold"])
    settled = x.valid & (np.min(np.abs(rows.t_s[:, None] - starts[None, :]), axis=1) > 0.3)
    assert settled.sum() >= x.valid.sum() - 3
    np.testing.assert_allclose(x.eps[settled], SCENE.eps, atol=1e-3)
    assert np.all(np.isfinite(x.sigma[x.valid]))
    # The baseline sits at the background, so none of it is usable.
    assert not x.usable[rows.window == "baseline"].any()
    summary = {(w["window"], w["n"]): w for w in slug.window_summary(x)}
    for n in (1, 2, 3):
        w = summary[("hold", n)]
        assert w["used"] and w["eps"] == pytest.approx(SCENE.eps, abs=5e-4)
    assert not summary[("approach", 1)]["used"]


def test_a_window_choice_and_one_hold(found: slug_bundle.BundleRows) -> None:
    ins = found.instruments
    x = slug.extract(
        found.rows,
        ins.camera,
        ins.mirror,
        rh_percent=found.rh_percent,
        distance_m=found.distance_m,
        settings=slug.SlugSettings(windows=("hold#2",)),
    )
    assert x.rows.window_n is not None
    assert set(x.rows.window_n[x.valid].tolist()) == {2}


def test_outputs_round_trip_and_an_entry(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    first = app_cal.emissivity(bundle=bundle, out_dir=out)
    names = {p.name for p in first.files}
    assert {
        "emissivity_rows.csv",
        "windows.csv",
        "extract_emissivity.csv",
        "extract_emissivity.json",
        "roi_frames.parquet",
        "region.png",
        "emissivity.png",
    } <= names
    d = first.to_dict()
    assert d["table_windows"] == ["hold"]
    assert d["bundle"]["region"]["pixels"] > 100
    meta = json.loads((out / "extract_emissivity.json").read_text(encoding="utf-8"))
    assert meta["rh_percent"] == pytest.approx(30.0) and meta["distance_m"] == 0.3
    frames = pl.read_parquet(out / "roi_frames.parquet")
    assert frames.height == SPEC.ir_frames

    # The rows it wrote give the same extraction again.
    again = app_cal.emissivity(
        production=out / "extract_emissivity.csv",
        measured_on=date(2026, 1, 5),
        camera_id=first.extraction.camera.id,
        mirror_id=first.extraction.mirror.id,
    )
    np.testing.assert_array_equal(again.extraction.valid, first.extraction.valid)
    np.testing.assert_allclose(
        again.extraction.eps[again.extraction.valid],
        first.extraction.eps[first.extraction.valid],
        rtol=1e-12,
    )

    registry = tmp_path / "instrument"
    init_registry(registry)
    written = app_cal.emissivity(bundle=bundle, registry=registry, write=True)
    assert written.entry is not None
    assert written.entry.id == "emissivity/paint_SYN_SLUG_r1_2026-10-11"
    stored = Registry(registry).get(written.entry.id).entry
    assert stored.source["bundle"] == SPEC.run_id
    assert stored.source["windows"] == "hold"
    assert stored.measured_on == date(2026, 1, 5)


def test_the_command_line(bundle: Path) -> None:
    result = CliRunner().invoke(
        app,
        ["calibrate", "emissivity", "--from-bundle", str(bundle), "--windows", "hold#3", "--json"],
    )
    assert result.exit_code == 0, result.output
    d = json.loads(result.stdout)
    used = [w for w in d["windows"] if w["used"]]
    assert [(w["window"], w["n"]) for w in used] == [("hold", 3)]
    text = CliRunner().invoke(app, ["calibrate", "emissivity", "--from-bundle", str(bundle)])
    assert text.exit_code == 0, text.output
    assert "Region: 5.0 mm around the tip" in text.stdout and "hold 2" in text.stdout


def test_take_off_lag_restores_a_ramp() -> None:
    t_ns = (np.arange(0.0, 60.0, 0.5) * 1e9).astype(np.int64)
    ramp = np.asarray(300.0 + 0.2 * t_ns / 1e9, dtype=np.float64)
    # A first-order lag of 2 s reads a 0.2 K/s ramp 0.4 K low; taking it off adds that back
    # (away from the record's ends, where the readings are padded).
    out = slug_bundle.take_off_lag(t_ns, ramp, 2.0)
    np.testing.assert_allclose(out[5:-5], ramp[5:-5] + 0.4, atol=1e-9)
    assert np.all(out[:5] - ramp[:5] <= 0.4 + 1e-9)
    np.testing.assert_array_equal(slug_bundle.take_off_lag(t_ns, ramp, 0.0), ramp)


HOLD2 = [(start, end) for name, start, end in SLUG_WINDOWS_S if name == "hold"][1]


@pytest.fixture(scope="module")
def lagged(bundle: Path) -> slug_bundle.BundleRows:
    return slug_bundle.rows_from_bundle(
        Run.open(bundle),
        Registry.builtin(),
        settings=slug_bundle.BundleSettings(tc_lag_s=1.5, exclude_s=(HOLD2,)),
    )


def test_a_lag_moves_the_ramps_only_by_lag_times_slope(
    found: slug_bundle.BundleRows, lagged: slug_bundle.BundleRows
) -> None:
    plain, rows = found.rows, lagged.rows
    assert plain.window is not None
    moved = rows.t_tc_k - plain.t_tc_k
    slope = np.gradient(plain.t_tc_k, plain.t_s)
    approach = plain.window == "approach"
    cooldown = plain.window == "cooldown"
    assert np.all(moved[approach] > 0) and np.all(moved[cooldown] < 0)
    # Never more than lag x the steepest slope.
    assert np.all(np.abs(moved) <= 1.5 * np.abs(slope).max() + 1e-9)
    assert lagged.facts["thermocouple_lag_s"] == 1.5
    assert any("lag is taken off" in n for n in lagged.notes)


def test_an_excluded_span_stays_out_of_the_table(lagged: slug_bundle.BundleRows) -> None:
    rows = lagged.rows
    assert rows.excluded is not None and rows.window_n is not None
    inside = (rows.t_s >= HOLD2[0]) & (rows.t_s < HOLD2[1])
    np.testing.assert_array_equal(rows.excluded, inside)
    assert lagged.facts["rows_excluded"] == int(inside.sum()) > 0
    assert lagged.facts["excluded_s"] == [list(HOLD2)]
    ins = lagged.instruments
    x = slug.extract(
        rows, ins.camera, ins.mirror, rh_percent=lagged.rh_percent, distance_m=lagged.distance_m
    )
    assert not x.valid[inside].any()
    assert set(rows.window_n[x.valid].tolist()) == {1, 3}


def test_lag_and_exclusions_round_trip_and_reach_the_entry(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    first = app_cal.emissivity(bundle=bundle, out_dir=out, tc_lag_s=1.5, exclude_s=(HOLD2,))
    rows = pl.read_csv(out / "extract_emissivity.csv")
    assert "excluded" in rows.columns and rows["excluded"].sum() > 0
    again = app_cal.emissivity(
        production=out / "extract_emissivity.csv",
        measured_on=date(2026, 1, 5),
        camera_id=first.extraction.camera.id,
        mirror_id=first.extraction.mirror.id,
    )
    np.testing.assert_array_equal(again.extraction.valid, first.extraction.valid)

    registry = tmp_path / "instrument"
    init_registry(registry)
    written = app_cal.emissivity(
        bundle=bundle, registry=registry, write=True, tc_lag_s=1.5, exclude_s=(HOLD2,)
    )
    assert written.entry is not None
    stored = Registry(registry).get(written.entry.id).entry
    assert stored.source["thermocouple_lag_s"] == "1.5"
    assert stored.source["excluded_s"] == f"{HOLD2[0]:g}-{HOLD2[1]:g}"
    assert "1.5 s lag taken off" in stored.description


def test_lag_and_exclusions_on_the_command_line(bundle: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "calibrate",
            "emissivity",
            "--from-bundle",
            str(bundle),
            "--tc-lag",
            "1.5",
            "--exclude",
            f"{HOLD2[0]}-{HOLD2[1]}",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    d = json.loads(result.stdout)
    assert d["bundle"]["thermocouple_lag_s"] == 1.5
    assert d["bundle"]["excluded_s"] == [list(HOLD2)]
    for bad in ("15-11", "eleven-15"):
        refused = CliRunner().invoke(
            app, ["calibrate", "emissivity", "--from-bundle", str(bundle), "--exclude", bad]
        )
        assert refused.exit_code != 0


def test_lag_and_exclusions_need_a_bundle(tmp_path: Path) -> None:
    with pytest.raises(CapaAnalyzeError, match="work on a bundle"):
        app_cal.emissivity(production=tmp_path / "rows.csv", tc_lag_s=1.5)


def test_a_tip_on_the_plate_with_a_small_radius_is_refused(bundle: Path) -> None:
    cx, cy, _ = slug_face(SPEC)
    with pytest.raises(CapaAnalyzeError, match="move the tip or widen the radius"):
        slug_bundle.rows_from_bundle(
            Run.open(bundle),
            Registry.builtin(),
            settings=slug_bundle.BundleSettings(tip_px=(cx - 7, cy), radius_mm=1.0),
        )


def test_a_test_run_is_not_a_slug_run(tmp_path: Path) -> None:
    path = make_bundle(tmp_path, ir_frames=3)
    with pytest.raises(CapaAnalyzeError, match="not a slug run"):
        slug_bundle.rows_from_bundle(Run.open(path), Registry.builtin())


def test_bin_frames() -> None:
    t_rows = np.array([0, 500, 1000], dtype=np.int64) * 1_000_000
    t_frames = np.array([-200, -100, 0, 100, 400, 600, 900, 1100, 1300], dtype=np.int64) * 1_000_000
    values = np.array([1.0, 3.0, 2.0, 4.0, 10.0, 12.0, 20.0, 22.0, 99.0])
    usable = np.ones(values.size, dtype=bool)
    mean, sem, count, row_of = slug_bundle.bin_frames(t_rows, t_frames, values, usable, 2)
    # Row 0 takes -200..100 ms, row 1 400 and 600, row 2 900 and 1100; 1300 is too far.
    np.testing.assert_array_equal(count, [4, 2, 2])
    np.testing.assert_allclose(mean, [2.5, 11.0, 21.0])
    np.testing.assert_allclose(sem[1], np.std([10.0, 12.0], ddof=1) / np.sqrt(2))
    assert row_of[-1] == -1
    usable[4] = False
    mean, sem, count, _ = slug_bundle.bin_frames(t_rows, t_frames, values, usable, 2)
    assert count[1] == 1 and np.isnan(mean[1]) and np.isnan(sem[1])
