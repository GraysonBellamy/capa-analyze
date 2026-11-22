"""The blackbody calibration against production's October 2026 result.

The October sessions themselves are on the lab PC; production's own
extraction is here (capa-tools ``examples/output/blackbody_2026-10/``:
``runs.csv`` with every run's point at full precision, ``mirror_reflectance.csv``
with the pairs, and the calibration JSON with the fit). Refitting those points
must give production's fit, model choice, residuals, image-size correction,
ROI sensitivity, uncertainty budget and mirror reflectance.

capa-tools is found beside the research repo that holds ``CAPA_ANALYZE_DATA``,
or at ``CAPA_ANALYZE_CAPA_TOOLS``.
"""

from __future__ import annotations

import io
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from threadpoolctl import threadpool_limits

from capa_analyze.app import calibration as app_cal
from capa_analyze.app.inputs import init_registry
from capa_analyze.instrument import CameraEntry, MirrorEntry, Registry, read_paint_rows
from capa_analyze.pipeline import calibration as cal
from capa_analyze.pipeline import slug

CAMERA = "E40_49033158/2026-10_blackbody"


@pytest.fixture(scope="module")
def production() -> Path:
    explicit = os.environ.get("CAPA_ANALYZE_CAPA_TOOLS")
    data = os.environ.get("CAPA_ANALYZE_DATA")
    root = Path(explicit) if explicit else Path(data).parents[2] / "capa-tools" if data else None
    folder = root / "examples/output/blackbody_2026-10" if root else None
    if folder is None or not (folder / "runs.csv").is_file():
        pytest.skip("capa-tools' blackbody_2026-10 output is not available")
    return folder


@pytest.fixture(scope="module")
def reference(production: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (production / "blackbody_calibration_2026-10.json").read_text(encoding="utf-8")
    )
    return data


@pytest.fixture(scope="module")
def result(production: Path) -> cal.Calibration:
    session, points = cal.points_from_production(production)
    entry = Registry.builtin().get(CAMERA).entry
    assert isinstance(entry, CameraEntry)
    return cal.calibrate(session, points, entry.factory)


def _close(a: float, b: float, rel: float = 1e-12) -> bool:
    return bool(np.isclose(a, b, rtol=rel, atol=0.0))


def test_the_session_read_from_production(result: cal.Calibration) -> None:
    s = result.session
    assert len(s.runs) == 22
    assert sum(r.in_fit for r in s.runs) == 9
    assert s.reference_geometry == "direct21"
    assert s.image_size_pair == ("D_600C", "D_600C_22in")
    assert s.geometry == {
        "mirror51": 0.516,
        "mirror34": 0.543,
        "direct20": 0.489,
        "direct21": 0.515,
        "direct22": 0.538,
    }


def test_the_fit_is_productions(result: cal.Calibration, reference: dict[str, Any]) -> None:
    assert result.fit.recommended == reference["recommended"] == "3p"
    for key in ("R1", "B", "O", "R2", "F", "X", "alpha1"):
        assert _close(result.response[key], reference["recommended_cal"][key]), key
    for name in ("2p", "3p"):
        got, want = result.fit.models[name], reference["fit_summary"][name]
        assert list(got.params) == want["params"]
        assert _close(got.rms_counts, want["rms_counts"])
        assert _close(got.rms_kelvin, want["rms_kelvin"])
        np.testing.assert_allclose(got.covariance, want["param_covariance"], rtol=1e-9)
        np.testing.assert_allclose(got.sigma, want["param_sigma"], rtol=1e-9)
        for stat, value in want["statistics"].items():
            # Shapiro-Wilk moved by 1e-10 between scipy 1.17 and 1.18.
            assert _close(got.statistics[stat], value, rel=1e-8), (name, stat)
    for k, v in reference["fit_summary"]["f_test_2p_vs_3p"].items():
        assert _close(result.fit.f_test[k], v), k
    assert _close(result.fit.best.rms_kelvin, 0.27954159828721764)


def test_the_points_and_residuals(result: cal.Calibration, reference: dict[str, Any]) -> None:
    fit = result.fit
    assert list(result.fit_labels) == [p["label"] for p in reference["setpoints"]]
    for sp, want in zip(fit.setpoints, reference["setpoints"], strict=True):
        assert _close(sp.temperature_k - 273.15, want["temperature_c"])
        assert _close(sp.temperature_sigma_k, want["temperature_uncertainty_k"])
        assert _close(sp.signal, want["mean_signal"])
        assert _close(sp.signal_sigma, want["combined_signal_uncertainty"])
        assert _close(sp.tau, want["tau"]) and _close(sp.s_atm, want["s_atm"])
        assert abs(fit.residual_counts(sp) - want["resid_counts"]) < 1e-9
        assert abs(fit.residual_kelvin(sp) - want["resid_k"]) < 1e-9
    for sp, want in zip(result.checks, reference["check_runs"], strict=True):
        assert sp.label == want["label"]
        assert abs(fit.residual_counts(sp) - want["resid_counts"]) < 1e-9
        assert abs(fit.residual_kelvin(sp) - want["resid_k"]) < 1e-9


def test_the_image_size_correction(result: cal.Calibration, reference: dict[str, Any]) -> None:
    factor = reference["provenance"]["image_size_factor_22in_to_21in"]
    assert result.image_size_factor is not None and _close(result.image_size_factor, factor)
    (want,) = [p for p in reference["setpoints"] if p["size_correction_counts"]]
    assert result.size_corrections == {want["label"]: pytest.approx(want["size_correction_counts"])}


def test_roi_sensitivity_and_budget(result: cal.Calibration, reference: dict[str, Any]) -> None:
    sens = reference["roi_sensitivity"]
    for got, want in zip(result.roi_sensitivity, sens["per_point_equivalent_k"], strict=True):
        assert got["label"] == want["label"]
        for frac in ("0.2", "0.6"):
            assert _close(float(got[frac]), want[frac], rel=1e-9)
    for frac, want_refit in sens["refits"].items():
        refit = result.roi_refits[frac]
        assert _close(refit["rms_kelvin"], want_refit["rms_kelvin"], rel=1e-9)
        for t, v in want_refit["delta_t_at"].items():
            assert _close(refit["delta_t_at"][t], v, rel=1e-6)
    for line, want_line in zip(result.budget, reference["uncertainty_budget_k"], strict=True):
        assert line["t_c"] == want_line["t_c"]
        assert _close(line["total"], want_line["total"])
        assert list(line["terms"]) == list(want_line["terms"])
        for k, v in want_line["terms"].items():
            assert _close(line["terms"][k], v), k


def test_the_mirror_reflectance(result: cal.Calibration, reference: dict[str, Any]) -> None:
    want = reference["mirror"]
    assert result.mirror is not None
    assert _close(result.mirror.rho, want["rho"])
    assert _close(result.mirror.sigma_rho, want["sigma_rho"], rel=1e-9)
    assert _close(result.mirror.rho_all_points_weighted, want["rho_all_points_weighted"])
    assert _close(result.mirror.hot_scatter, want["rho_300_640_scatter"])
    for got, p in zip(result.mirror.pairs, want["pairs"], strict=True):
        assert (got.mirror, got.direct) == (p["mirror"], p["direct"])
        for k in ("rho_pair", "rho_model", "rho_simple", "shift_counts", "s_direct_at_t_mirror"):
            assert _close(getattr(got, k), p[k]), k
        assert _close(got.sigma_rho, p["sigma_rho"], rel=1e-9)
    # The registry holds production's value rounded (capa-tools EnvironmentConfig.rho).
    entry = Registry.builtin().get("mirror/2026-10-12").entry
    assert isinstance(entry, MirrorEntry)
    assert round(result.mirror.rho, 4) == entry.rho


def test_the_fit_does_not_depend_on_blas_threads(production: Path) -> None:
    session, points = cal.points_from_production(production)
    entry = Registry.builtin().get(CAMERA).entry
    assert isinstance(entry, CameraEntry)
    with threadpool_limits(limits=4, user_api="blas"):
        four = cal.calibrate(session, points, entry.factory)
    one = cal.calibrate(session, points, entry.factory)
    assert four.response == one.response
    np.testing.assert_array_equal(four.fit.best.covariance, one.fit.best.covariance)


# The paint emissivity (MDH_5) against production's extraction


@pytest.fixture(scope="module")
def mdh5() -> Path:
    explicit = os.environ.get("CAPA_ANALYZE_PRODUCTION")
    data = os.environ.get("CAPA_ANALYZE_DATA")
    charts = Path(explicit) if explicit else Path(data).parents[1] / "charts/capa" if data else None
    path = charts / "mdh5/extract_emissivity.csv" if charts else None
    if path is None or not path.is_file():
        pytest.skip("the research repo's charts/capa/mdh5 extraction is not available")
    return path


def test_mdh5_extraction_is_productions(mdh5: Path) -> None:
    reg = Registry.builtin()
    camera, mirror = reg.get(CAMERA).entry, reg.get("mirror/2026-10-12").entry
    assert isinstance(camera, CameraEntry) and isinstance(mirror, MirrorEntry)
    rows = slug.rows_from_production(mdh5)
    x = slug.extract(rows, camera, mirror, rh_percent=31.0, distance_m=0.3)
    want = pl.read_csv(mdh5)
    np.testing.assert_array_equal(x.eps, want["eps"].to_numpy())
    np.testing.assert_array_equal(x.tau_half, want["tau_half_path"].to_numpy())
    np.testing.assert_array_equal(x.valid, want["valid"].to_numpy())
    np.testing.assert_allclose(x.sigma_radiometric, want["eps_1sigma_radiometric"], rtol=1e-10)
    np.testing.assert_allclose(x.sigma, want["eps_1sigma"], rtol=1e-10)
    # The valid rows are the registry's table, value for value.
    table = pl.read_csv(io.StringIO(slug.table_csv(x)))
    registry_rows = pl.read_csv(reg.root / "emissivity/paint_mdh5.csv")
    assert table.height == registry_rows.height == 6525
    for column in registry_rows.columns:
        if column == "eps_1sigma":
            np.testing.assert_allclose(table[column], registry_rows[column], rtol=1e-10)
        else:
            np.testing.assert_array_equal(table[column], registry_rows[column], err_msg=column)


def test_reextracting_an_entry_with_its_own_constants_gives_it_back() -> None:
    out = app_cal.emissivity(
        entry="emissivity/paint_mdh5", camera_id=CAMERA, mirror_id="mirror/2026-10-12"
    )
    stored = read_paint_rows(Registry.builtin().get("emissivity/paint_mdh5"))
    np.testing.assert_array_equal(out.extraction.eps, stored.eps)
    np.testing.assert_allclose(out.extraction.sigma, stored.eps_1sigma, rtol=1e-12)
    assert out.extraction.valid.all()


def test_new_entries_from_productions_session_form_a_consistent_set(
    production: Path, tmp_path: Path
) -> None:
    registry = tmp_path / "instrument"
    init_registry(registry)
    before = {e.id: e.digest for e in Registry(registry).entries()}
    applies = date(2030, 1, 1)
    bb_out = app_cal.blackbody(
        production=production, out_dir=tmp_path / "bb", registry=registry, applies_from=applies
    )
    cam_id, mirror_id = (e.id for e in bb_out.entries)
    assert Registry(registry).resolve(applies).problems()  # the old curve does not match
    em_out = app_cal.emissivity(
        entry="emissivity/paint_mdh5",
        registry=registry,
        camera_id=cam_id,
        mirror_id=mirror_id,
        write=True,
    )
    assert em_out.entry is not None
    reg = Registry(registry)
    assert reg.check() == []
    resolved = reg.resolve(applies)
    assert resolved.problems() == []
    assert resolved.emissivity.id == em_out.entry.id and resolved.camera.id == cam_id
    # Runs before the new entries' date keep exactly the entries they had.
    old = reg.resolve(date(2026, 11, 9))
    assert {k: v["sha256"] for k, v in old.digests().items()} == {
        k: before[v["id"]] for k, v in old.digests().items()
    }
    # The unrounded mirror (0.97834 against 0.9783) moves the curve by under 0.1 %.
    stored = read_paint_rows(Registry.builtin().get("emissivity/paint_mdh5"))
    assert np.max(np.abs(em_out.extraction.eps / stored.eps - 1)) < 1e-3
