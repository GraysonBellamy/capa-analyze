"""Mass contracts against the production pipeline.

Bundles: the red oak 25 kW air runs and the Douglas fir 30 kW air runs under
``CAPA_ANALYZE_DATA``. Production outputs: ``charts/capa/<species>/<condition>/``
of the research repo (``processed/*_detailed.csv`` and
``intermediate/qa_log.jsonl``), found beside the data folder or at
``CAPA_ANALYZE_PRODUCTION``.

Production's posterior draws for RO-70 (``<run>_mass_fit_draws.npz``, from a
rerun of production that reproduced ``processed/`` byte for byte) and a
capa-analyze Bayesian refit of RO-70 live under ``CAPA_ANALYZE_REFERENCE``;
the tests that need them are skipped without it.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.export import LEGACY_HEADER, export_run
from capa_analyze.methods.mass import mlr as ml
from capa_analyze.methods.mass import smooth as smooth_module
from capa_analyze.methods.mass.smooth import (
    FittedSpline,
    PsplineSettings,
    epoch_axis,
)
from capa_analyze.pipeline.process import PRODUCT_1S, PRODUCT_SAMPLES, process_run
from capa_analyze.pipeline.products import ProductStore
from capa_analyze.pipeline.recipe import Recipe, resolve
from capa_analyze.pipeline.revision import Revision, RevisionStore
from capa_analyze.specimens import SpecimenDatabase
from capa_analyze.specimens.importers import import_registry, import_samples_workbook
from capa_analyze.testing.snapshot import differences, snapshot

RO70 = "2026-11-09_154440_OX25_RO-70"
RUNS = (
    ("red_oak", "25kW_21O2", RO70),
    ("red_oak", "25kW_21O2", "2026-11-09_170229_OX25_RO-72"),
    ("red_oak", "25kW_21O2", "2026-11-09_182004_OX25_RO-64"),
    ("red_oak", "25kW_21O2", "2026-11-12_151002_OX25_RO-66"),
    ("red_oak", "25kW_21O2", "2026-11-12_162452_OX25_RO-65"),
    ("douglas_fir", "30kW_21O2", "2026-11-13_162336_OX30_DF-72"),
    ("douglas_fir", "30kW_21O2", "2026-11-13_175727_OX30_DF-75"),
    ("douglas_fir", "30kW_21O2", "2026-11-13_190748_OX30_DF-68"),
)
MATERIALS = {"red_oak": "Red Oak", "douglas_fir": "Douglas Fir"}
FP_REL = 1e-12


def MASS_ONLY() -> Recipe:  # noqa: N802
    """The default recipe without the IR stages (these contracts test the mass chain)."""
    return resolve(run_settings={"ir.temperature": False})


"""Floating-point tolerance, relative to the largest value of a column."""


def _env(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


@pytest.fixture(scope="session")
def data() -> Path:
    path = _env("CAPA_ANALYZE_DATA")
    if path is None:
        pytest.skip("CAPA_ANALYZE_DATA is not set")
    return path


@pytest.fixture(scope="session")
def production(data: Path) -> Path:
    path = _env("CAPA_ANALYZE_PRODUCTION") or data.parents[1] / "charts" / "capa"
    if not path.is_dir():
        pytest.skip(f"no production outputs at {path}")
    return path


@pytest.fixture(scope="session")
def reference() -> Path:
    path = _env("CAPA_ANALYZE_REFERENCE")
    if path is None or not path.is_dir():
        pytest.skip("CAPA_ANALYZE_REFERENCE is not set")
    return path


@pytest.fixture(scope="session")
def database(data: Path, tmp_path_factory: pytest.TempPathFactory) -> SpecimenDatabase:
    db = SpecimenDatabase.create(
        tmp_path_factory.mktemp("specimens") / "db",
        "contracts",
        materials={"Red Oak": "RO", "Douglas Fir": "DF"},
    )
    for species, material in MATERIALS.items():
        import_registry(db, data / species / "specimens.toml", by="contracts")
        import_samples_workbook(db, data / species / "samples.xlsx", material, by="contracts")
    return db


def _bundle(data: Path, species: str, condition: str, run_id: str) -> Path:
    path = data / species / condition / run_id
    if not (path / "manifest.json").is_file():
        pytest.skip(f"{run_id} is not under {data}")
    return path


def _qa_log(production: Path, species: str, condition: str, run_id: str) -> dict[str, Any]:
    log = production / species / condition / "intermediate" / "qa_log.jsonl"
    for line in log.read_text().splitlines():
        record = json.loads(line)
        if record.get("run") == run_id:
            return dict(record)
    pytest.skip(f"{run_id} is not in {log}")


def _processed(
    production: Path, species: str, condition: str, run_id: str
) -> tuple[list[str], np.ndarray]:
    path = production / species / condition / "processed" / f"{run_id}_detailed.csv"
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], np.array([[float(v) for v in r[:4]] for r in rows[1:]])


@pytest.fixture(scope="session")
def analytic(
    data: Path, database: SpecimenDatabase, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[dict[str, Revision]]:
    """Each run processed once with the default (analytic) recipe."""
    root = tmp_path_factory.mktemp("analysis")
    done: dict[str, Revision] = {}
    for species, condition, run_id in RUNS:
        path = data / species / condition / run_id
        if not (path / "manifest.json").is_file():
            continue
        run = Run.open(path)
        done[run_id] = process_run(
            run,
            MASS_ONLY(),
            RevisionStore(root / run_id),
            ProductStore(root / run_id / "store"),
            specimens=database,
        )
    yield done


@pytest.mark.parametrize(("species", "condition", "run_id"), RUNS)
def test_exposure_tare_and_reference(
    species: str,
    condition: str,
    run_id: str,
    data: Path,
    production: Path,
    analytic: dict[str, Revision],
) -> None:
    _bundle(data, species, condition, run_id)
    qa = _qa_log(production, species, condition, run_id)
    s = analytic[run_id].json("summary.json")
    e = s["exposure"]
    assert e["source"] == "contact_switch"
    assert round(e["contact_on_s"], 3) == qa["contact_on_s"]
    assert round(e["contact_off_s"], 3) == qa["contact_off_s"]
    assert s["exposure_samples"] == qa["n_points"]
    assert round(s["exposure_duration_s"], 1) == qa["window_s"]
    assert s["spikes_dropped"] == qa["mass_spikes_dropped"]
    assert s["tare_source"] == qa["tare_source"]
    for mine, theirs in (
        (s["tare_g"], qa["tare_g"]),
        (s["pre_contact_g"], qa["pre_contact_3s_g"]),
        (s["heater_step_on_g"], qa["mass_step_heater_on_g"]),
        (s["heater_step_off_g"], qa["mass_step_heater_off_g"]),
        (s["assembly_after_heater_g"], qa["assembly_after_heater_g"]),
    ):
        assert abs(mine - theirs) <= 1e-4  # 0.1 mg (production logged 4 decimals)
    assert s["dry_mass_g"] == qa["dry_mass_g"] and s["dry_mass_source"] == "specimen_database"
    assert s["diameter_mm"] == qa["diam_mm"] and s["diameter_source"] == "specimen_database"


@pytest.mark.parametrize(("species", "condition", "run_id"), RUNS)
def test_closure(
    species: str, condition: str, run_id: str, data: Path, analytic: dict[str, Revision]
) -> None:
    _bundle(data, species, condition, run_id)
    assert abs(analytic[run_id].json("summary.json")["closure_error_g"]) <= 0.001


def _production_spline(reference: Path) -> tuple[FittedSpline, dict[str, Any]]:
    path = reference / "red_oak" / "25kW_21O2" / f"{RO70}_mass_fit_draws.npz"
    if not path.is_file():
        pytest.skip(f"no saved production draws at {path}")
    with np.load(path) as npz:
        d = {k: npz[k] for k in npz.files}
    alpha = d["alpha"]
    spline = FittedSpline(
        smoother="pspline_bayes",
        axis=epoch_axis(),
        degree=3,
        segments=70,
        penalty_order=2,
        xl=float(d["xl"]),
        xr=float(d["xr"]),
        knots=d["knots"],
        coef=d["coef_mean"],
        cov=None,
        draws=alpha.reshape(-1, alpha.shape[-1]),
        lambda_=float(d["lam"].mean()),
        diagnostics={"source": "production draws"},
    )
    return spline, d


def test_exposure_sample_indices_ro70(
    data: Path, reference: Path, analytic: dict[str, Revision]
) -> None:
    _, d = _production_spline(reference)
    samples = analytic[RO70].table(PRODUCT_SAMPLES)
    run = Run.open(_bundle(data, "red_oak", "25kW_21O2", RO70))
    anchor = run.clock.started_utc_ns // 1000
    mine = anchor + np.rint(samples["run_time_s"].to_numpy() * 1e6).astype(np.int64)
    assert np.array_equal(mine.astype(np.float64), d["x_epoch_us"])  # same samples, same order
    assert np.array_equal(samples["mass_g"].to_numpy(), d["y_g"])  # same tare and reference


def test_mass_fit_algebra_ro70(production: Path, reference: Path) -> None:
    spline, d = _production_spline(reference)
    _, ref = _processed(production, "red_oak", "25kW_21O2", RO70)
    t_us = d["x_epoch_us"].astype(np.int64)
    area = ml.specimen_area_m2(69.09646666666666)
    rate = ml.mass_and_rate(spline, t_us, area)
    t = ml.elapsed_s(t_us)
    grid = ml.whole_seconds(float(t[-1]))
    assert np.array_equal(grid, ref[:, 0])
    for column, values in ((1, rate.mass_g), (2, rate.mlr), (3, rate.mlr_se)):
        mine = ml.to_grid(grid, t, values)
        worst = np.abs(mine - ref[:, column]).max() / np.abs(ref[:, column]).max()
        assert worst <= FP_REL, (column, worst)
    balance = ml.closure(
        grid, ml.to_grid(grid, t, rate.mass_g), ml.to_grid(grid, t, rate.mlr), area
    )
    assert abs(balance.error_g) <= 0.001


def test_assembly_and_legacy_header_ro70(
    data: Path,
    production: Path,
    reference: Path,
    database: SpecimenDatabase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole sequence and the legacy export, with production's own fitted spline."""
    spline, _ = _production_spline(reference)

    class ProductionFit:
        name = "pspline_analytic"
        capability = None

        def fit(self, *args: Any, **kwargs: Any) -> FittedSpline:
            return spline

    # Production's stored draws stand in for the fit; they evaluate as a Bayesian band.
    monkeypatch.setitem(smooth_module.SMOOTHERS, "pspline_analytic", ProductionFit())
    path = _bundle(data, "red_oak", "25kW_21O2", RO70)
    before = snapshot(path, hash_limit=2**30)
    run = Run.open(path)
    revision = process_run(
        run, MASS_ONLY(), RevisionStore(tmp_path / RO70), None, specimens=database
    )
    files = export_run(run, revision, tmp_path / "export", ["results"], ["csv"])
    header, ref = _processed(production, "red_oak", "25kW_21O2", RO70)
    with files[0].open(newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0][:18]) == LEGACY_HEADER and rows[0][:18] == header
    mine = np.array([[float(v) for v in r[:4]] for r in rows[1:]])
    assert mine.shape == ref.shape and np.array_equal(mine[:, 0], ref[:, 0])
    for column in (1, 2, 3):
        worst = np.abs(mine[:, column] - ref[:, column]).max() / np.abs(ref[:, column]).max()
        assert worst <= FP_REL, (header[column], worst)
    assert all(r[4] == "NaN" for r in rows[1:])  # the IR stages are off here
    assert differences(before, snapshot(path, hash_limit=2**30)) == []
    assert revision.table(PRODUCT_1S).height == ref.shape[0]


def test_keyed_product_is_reused_ro70(
    data: Path, database: SpecimenDatabase, tmp_path: Path
) -> None:
    run = Run.open(_bundle(data, "red_oak", "25kW_21O2", RO70))
    store = ProductStore(tmp_path / "store")
    first = process_run(run, MASS_ONLY(), RevisionStore(tmp_path / "a"), store, specimens=database)
    second = process_run(run, MASS_ONLY(), RevisionStore(tmp_path / "a"), store, specimens=database)
    assert first.manifest["products"]["mass_fit"] == second.manifest["products"]["mass_fit"]
    assert second.json("summary.json")["fit"]["reused"] is True
    assert first.table(PRODUCT_1S).equals(second.table(PRODUCT_1S))


def test_independent_refit_ro70(production: Path, reference: Path) -> None:
    """A fresh seeded capa-analyze Bayesian fit agrees with production within the margin.

    The agreed margin: every 1 s value of mass and MLR within four combined Monte
    Carlo standard errors of the posterior mean, ``4 * sqrt(2) * sd / sqrt(ESS_bulk_min)``,
    and ``MLR SE`` within four combined Monte Carlo standard errors of its own, which
    come mostly from the 97.5 % percentile; with R-hat <= 1.01, bulk ESS >= 400 and no
    divergences.
    """
    revisions = reference / "ro70-bayes" / "analysis" / RO70 / "revisions"
    if not revisions.is_dir():
        pytest.skip("no capa-analyze Bayesian refit of RO-70 under CAPA_ANALYZE_REFERENCE")
    store = RevisionStore(revisions.parent)
    revision = store.load(store.ids()[-1])
    fit = revision.json("summary.json")["fit"]
    assert fit["smoother"] == "pspline_bayes"
    assert fit["rhat_max"] <= 1.01 and fit["ess_bulk_min"] >= 400 and fit["divergences"] == 0
    _, ref = _processed(production, "red_oak", "25kW_21O2", RO70)
    product = revision.table(PRODUCT_1S)
    assert product.height == ref.shape[0]
    sd = product["mlr_sd"].to_numpy()
    margin = 4 * np.sqrt(2) * sd / np.sqrt(fit["ess_bulk_min"])
    assert np.all(np.abs(product["mlr"].to_numpy() - ref[:, 2]) <= margin)
    mass_sd = (product["mass_upper_g"].to_numpy() - product["mass_g"].to_numpy()) / 1.96
    mass_margin = 4 * np.sqrt(2) * mass_sd / np.sqrt(fit["ess_bulk_min"])
    assert np.all(np.abs(product["mass_g"].to_numpy() - ref[:, 1]) <= mass_margin)
    spline = ProductStore(revisions.parent / "store").get_mass_fit(fit["key"])
    assert spline is not None
    se = product["mlr_se"].to_numpy()
    se_margin = 4 * np.sqrt(2) * _se_mcse_relative(spline, product.height) * se
    assert np.all(np.abs(se - ref[:, 3]) <= se_margin)


def _se_mcse_relative(spline: FittedSpline, n: int) -> np.ndarray:
    """Monte Carlo standard error of ``MLR SE`` at each of ``n`` 1 s points, over ``MLR SE``.

    ``MLR SE`` is (97.5 % percentile - mean) / 1.96 of the mass loss rate, that is the mean
    minus the 2.5 % percentile of the mass derivative, over 1.96. Its error combines those
    of the percentile and the mean. The ratio has no units, so the derivative is used as
    it comes from the spline.
    """
    az = pytest.importorskip("arviz")
    xr = pytest.importorskip("xarray")
    assert spline.draws is not None
    chains = int(spline.diagnostics["settings"]["chains"])
    x = np.asarray(spline.xl + np.arange(n) * spline.axis.per_second, dtype=np.float64)
    d = (smooth_module._draw_basis(spline, x, 1) @ spline.draws.T).T
    ds = xr.Dataset({"d": (("chain", "draw", "t"), d.reshape(chains, -1, n))})
    q = az.mcse(ds, method="quantile", prob=0.025)["d"].to_numpy()
    m = az.mcse(ds, method="mean")["d"].to_numpy()
    se = (d.mean(axis=0) - np.quantile(d, 0.025, axis=0)) / 1.96
    return np.asarray(np.sqrt(q**2 + m**2) / 1.96 / se)


def test_settings_reproduce_production_defaults() -> None:
    recipe = resolve(run_settings={"ir.radiometry.background.provider": "fraction_table"})
    assert PsplineSettings().segments == recipe.mass.smooth.segments == 70
    assert recipe.mass.smooth.bayes.seed == 42  # production's, kept for reading old recipes
