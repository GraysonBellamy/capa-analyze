"""IR contracts against the production pipeline.

Each run is processed once with the defaults (mass analytic: the mass fit does
not enter the IR chain beyond the exposure window) and the run's own band
table, imported from the research repo's
``charts/capa/ir_uncertainty/cavity_reflection/<run>.npz``. The results are
compared with production's pass-1 frame statistics
(``processed/pass1/<run>_frames.parquet``), its nominal and Monte Carlo
(``_sigma.parquet``) and its 1 s files (``processed/<run>_detailed.csv``).

The production comparisons use production's quantity and pixel count
(``ir.radiometry.quantity = "temperature_of_mean_signal"``,
``ir.uncertainty.spatial_pixels = "displayed"``); the defaults (the mean pixel
temperature, native pixels) are checked on RO-70 against them.

capa-analyze averages every pixel of the region; production removed its cold
holes first. Where production found no cold hole in a frame
(``n_px_holes`` equal to the region's pixels: thousands of frames per run, a
thousand or so of them in the exposure) the two averaged the same pixels, and
there the signal, the nominal and the Monte Carlo are compared as before.
Elsewhere the difference is the cold holes' effect, which is bounded and
reported.

A full run reads the 15 GB IR file twice and runs the 800-draw Monte Carlo:
several minutes per run. ``CAPA_ANALYZE_CONTRACT_CACHE`` names a folder that
keeps the keyed products between sessions; ``CAPA_ANALYZE_IR_THREADS`` sets
the threads (default 4).
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from threadpoolctl import threadpool_limits

from capa_analyze.bundle import Run
from capa_analyze.export import LEGACY_HEADER, export_run
from capa_analyze.methods.roi import detect as roi_detect
from capa_analyze.methods.roi.ellipse import ellipse_mask
from capa_analyze.pipeline.inputs import InputStore
from capa_analyze.pipeline.process import PRODUCT, process_run
from capa_analyze.pipeline.products import FRAME_COUNTS, OVERVIEW, ProductStore
from capa_analyze.pipeline.recipe import Recipe, resolve
from capa_analyze.pipeline.revision import Revision, RevisionStore
from capa_analyze.specimens import SpecimenDatabase
from capa_analyze.specimens.importers import import_registry, import_samples_workbook
from tests.contracts.test_mass_contracts import MATERIALS, RO70, RUNS

FP_REL = 1e-12
"""Floating-point tolerance, relative to the largest value of a column."""
WALLS = ("Inner Wall Temperature (K)", "Outer Wall Temperature (K)", "Heater Temperature (K)")
COLD_HOLE_EFFECT_K = 5.0
"""Largest difference allowed between the whole region's back-face temperature and
production's region minus cold holes, K (a bound, not a tolerance: see the report)."""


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
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _env("CAPA_ANALYZE_CONTRACT_CACHE") or tmp_path_factory.mktemp("ir_contracts")


@pytest.fixture(scope="session")
def database(data: Path, work: Path) -> SpecimenDatabase:
    root = work / "specimens"
    if (root / "capa-specimens.toml").is_file():
        return SpecimenDatabase.open(root)
    db = SpecimenDatabase.create(
        root, "contracts", materials={"Red Oak": "RO", "Douglas Fir": "DF"}
    )
    for species, material in MATERIALS.items():
        import_registry(db, data / species / "specimens.toml", by="contracts")
        import_samples_workbook(db, data / species / "samples.xlsx", material, by="contracts")
    return db


MANUAL_ROI = {
    # Production's override (``MANUAL_ROI`` in the research repo's
    # ``scripts/capa_process_all.py``): the ellipse fit is degenerate on DF-75 and
    # the blob fallback (r 66.3 px, 13 802 px, which capa-analyze reproduces)
    # reaches the bright rim, so production drew a sibling-size circle. In
    # capa-analyze that is a drawn region in the run's override file.
    "2026-11-13_175727_OX30_DF-75": {
        "cx": 156.1,
        "cy": 124.2,
        "a": 59.7,
        "b": 59.7,
        "theta_rad": 0.0,
    },
}


PRODUCTION_QUANTITY: dict[str, object] = {
    "ir.radiometry.quantity": "temperature_of_mean_signal",
    "ir.uncertainty.spatial_pixels": "displayed",
}


def recipe_for(run_id: str, *, production_quantity: bool = True) -> Recipe:
    """The run's band table and production's drawn regions; production's quantity and
    pixel count unless asked for the defaults."""
    settings: dict[str, object] = {"mass.smooth.uncertainty": "analytic"}
    if production_quantity:
        settings.update(PRODUCTION_QUANTITY)
    if run_id in MANUAL_ROI:
        settings["ir.roi"] = {"kind": "ellipse", **MANUAL_ROI[run_id]}
    return resolve(run_settings={**settings, "ir.radiometry.background.provider": "band_table"})


@dataclass
class Processed:
    run: Run
    revision: Revision
    products: ProductStore
    inputs: InputStore
    pass1: Path
    processed_csv: Path


_CACHE: dict[str, Processed] = {}


def processed(
    data: Path,
    production: Path,
    work: Path,
    database: SpecimenDatabase,
    species: str,
    condition: str,
    run_id: str,
) -> Processed:
    if run_id in _CACHE:
        return _CACHE[run_id]
    bundle = data / species / condition / run_id
    if not (bundle / "manifest.json").is_file():
        pytest.skip(f"{run_id} is not under {data}")
    table = production / "ir_uncertainty" / "cavity_reflection" / f"{run_id}.npz"
    pass1 = production / species / condition / "processed" / "pass1"
    if not table.is_file() or not (pass1 / f"{run_id}_sigma.parquet").is_file():
        pytest.skip(f"no production IR outputs for {run_id}")
    run = Run.open(bundle)
    root = work / "analysis" / run_id
    inputs = InputStore(work / "inputs" / run_id, run_id)
    inputs.import_band_table(table, by="contracts")
    products = ProductStore(root / "store")
    threads = int(os.environ.get("CAPA_ANALYZE_IR_THREADS", "4"))
    revision = process_run(
        run,
        recipe_for(run_id),
        RevisionStore(root),
        products,
        specimens=database,
        cache_dir=work / "cache",
        inputs=inputs,
        threads=threads,
    )
    out = Processed(
        run,
        revision,
        products,
        inputs,
        pass1,
        production / species / condition / "processed" / f"{run_id}_detailed.csv",
    )
    _CACHE[run_id] = out
    return out


@pytest.fixture(params=RUNS, ids=[r[2] for r in RUNS])
def result(
    request: pytest.FixtureRequest,
    data: Path,
    production: Path,
    work: Path,
    database: SpecimenDatabase,
) -> Iterator[Processed]:
    species, condition, run_id = request.param
    yield processed(data, production, work, database, species, condition, run_id)


def _pass1(p: Processed, name: str) -> pl.DataFrame:
    return pl.read_parquet(p.pass1 / f"{p.run.run_id}_{name}.parquet")


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    both = np.isfinite(a) & np.isfinite(b)
    if not both.any():
        return 0.0
    return float(np.max(np.abs(a[both] - b[both]) / np.maximum(np.abs(b[both]), 1e-300)))


def _same_pixels(p: Processed) -> np.ndarray:
    """Frames where production found no cold hole: it averaged the whole region too."""
    info = json.loads((p.pass1 / f"{p.run.run_id}_info.json").read_text())
    return np.asarray(_pass1(p, "frames")["n_px_holes"].to_numpy() == info["roi_px"])


def test_region(result: Processed) -> None:
    """Production's region; every pixel of it in every frame."""
    info = json.loads((result.pass1 / f"{result.run.run_id}_info.json").read_text())
    summary = result.revision.json("summary.json")
    assert summary["region"]["pixels"] == info["roi_px"]
    manual = result.run.run_id in MANUAL_ROI
    assert bool(info.get("manual_roi")) == manual
    assert summary["region"]["source"] == ("drawn" if manual else "ellipse_variance")
    frames = result.revision.table(PRODUCT)
    assert frames.height == _pass1(result, "frames").height
    assert (frames["pixels_roi"] == info["roi_px"]).all()
    same = _same_pixels(result)
    assert same.sum() > 1000 and (same & (frames["time_s"].to_numpy() >= 0)).sum() > 500


def test_region_independent_of_blas_threads(result: Processed) -> None:
    """The detector gives production's region whatever BLAS thread count the caller set
    (SLSQP alone moves with the thread count; the detector pins it to one)."""
    if result.run.run_id in MANUAL_ROI:
        pytest.skip("a drawn region")
    key = result.revision.manifest["products"][OVERVIEW]
    images = result.products.get_arrays(OVERVIEW, key)
    assert images is not None
    d = recipe_for(result.run.run_id).ir.detect
    settings = roi_detect.RoiSettings(
        d.gradient_percentile,
        d.shrink,
        d.max_iter,
        d.min_axis_px,
        d.min_pixels,
        d.blob_percentile,
    )
    found = []
    for threads in (1, 4):
        with threadpool_limits(limits=threads, user_api="blas"):
            found.append(roi_detect.detect(images["variance"], settings).roi)
    assert found[0] == found[1]
    pixels = int(ellipse_mask(images["variance"].shape, found[0]).sum())
    assert pixels == result.revision.json("summary.json")["region"]["pixels"]


def test_frame_counts(result: Processed) -> None:
    """Where production averaged the same pixels, the raw statistics within relative 1e-9."""
    frames = result.revision.table(PRODUCT)
    ref = _pass1(result, "frames")
    same = _same_pixels(result)
    for mine, theirs in (("mean_roi", "s_raw_mean_holes"), ("sd_roi", "s_raw_std_holes")):
        a = frames[mine].to_numpy().astype(float)[same]
        b = ref[theirs].to_numpy().astype(float)[same]
        assert np.array_equal(np.isnan(a), np.isnan(b)), mine
        assert _rel(a, b) <= 1e-9, mine
    assert np.array_equal(frames["time_s"].to_numpy(), ref["ts_rel"].to_numpy())


def test_retrieval(result: Processed) -> None:
    """Where production averaged the same pixels: its nominal within 0.01 K, its flags."""
    frames = result.revision.table(PRODUCT)
    ref = _pass1(result, "sigma")
    same = _same_pixels(result)
    a = frames["t_back_k"].to_numpy()[same]
    b = ref["t_nom_prod"].to_numpy()[same]
    assert np.array_equal(np.isnan(a), np.isnan(b))
    both = np.isfinite(a) & np.isfinite(b)
    assert np.max(np.abs(a[both] - b[both])) <= 0.01
    assert np.array_equal(
        frames["beyond_lookup"].to_numpy()[same], ref["beyond_lookup"].to_numpy()[same]
    )
    assert _rel(frames["eps"].to_numpy()[same], ref["eps_prod"].to_numpy()[same]) <= 1e-6


SIGMAS = (
    "sigma_total",
    "sigma_total_no_camera",
    "sigma_camera",
    "sigma_shared",
    "sigma_emis_ind",
    "sigma_spatial",
    "sigma_reflected",
    "sigma_naive",
)


def test_uncertainty_algebra(result: Processed) -> None:
    """With production's seed scheme and draws the Monte Carlo is the same arithmetic: each
    frame draws the same numbers, so where the pixels are the same so is its σ."""
    frames = result.revision.table(PRODUCT)
    ref = _pass1(result, "sigma")
    same = _same_pixels(result)
    for col in SIGMAS:
        a = frames[col].to_numpy()[same]
        b = ref[col].to_numpy()[same]
        assert np.array_equal(np.isnan(a), np.isnan(b)), col
        assert _rel(a, b) <= 1e-6, col


def _csv(path: Path, n: int | None = None) -> tuple[list[str], np.ndarray]:
    """Header and values of a CSV's first ``n`` columns (all by default); empty is NaN."""
    with path.open(newline="") as fh:
        rows = [r[:n] for r in csv.reader(fh)]
    return rows[0], np.array([[float(v) if v else np.nan for v in r] for r in rows[1:]])


def test_assembly(result: Processed, tmp_path: Path) -> None:
    """The CSV's first 18 columns: production's header and rows; its wall and heater columns and its
    ambient flag to floating-point tolerance; ``TC attached fraction`` 1 where the
    temperature is valid; ``TC back 1`` within the cold holes' effect of production's."""
    written = export_run(result.run, result.revision, tmp_path, ["results"], ["csv"])
    mine_path = next(p for p in written if p.name.endswith("_detailed.csv"))
    header, mine = _csv(mine_path, len(LEGACY_HEADER))
    ref_header, ref = _csv(result.processed_csv)
    assert tuple(header) == LEGACY_HEADER == tuple(ref_header)
    assert mine.shape == ref.shape
    for name in (*WALLS, "TC ambient unmeasured"):
        j = header.index(name)
        a, b = mine[:, j], ref[:, j]
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        both = np.isfinite(a)
        scale = max(float(np.max(np.abs(b[both]))), 1e-300) if both.any() else 1.0
        assert np.max(np.abs(a[both] - b[both]), initial=0.0) <= FP_REL * scale, name
    tc = mine[:, header.index("TC back 1 (K)")]
    attached = mine[:, header.index("TC attached fraction")]
    assert np.array_equal(np.isfinite(tc), attached == 1.0)
    theirs = ref[:, header.index("TC back 1 (K)")]
    both = np.isfinite(tc) & np.isfinite(theirs)
    assert both.sum() > 0.9 * np.isfinite(theirs).sum()
    assert np.max(np.abs(tc[both] - theirs[both])) <= COLD_HOLE_EFFECT_K


def test_product_keys_on_ro70(
    data: Path, production: Path, work: Path, database: SpecimenDatabase
) -> None:
    """A change of the retrieval alone (the lookup floor) reuses the frame counts."""
    species, condition, run_id = RUNS[0]
    assert run_id == RO70
    p = processed(data, production, work, database, species, condition, run_id)
    keys = p.revision.manifest["products"]
    revision = process_run(
        p.run,
        recipe_for(run_id).with_settings({"ir.radiometry.lookup_floor_delta_k": 60.0}),
        RevisionStore(work / "analysis" / run_id),
        p.products,
        specimens=database,
        cache_dir=work / "cache",
        inputs=p.inputs,
        threads=int(os.environ.get("CAPA_ANALYZE_IR_THREADS", "4")),
    )
    again = revision.manifest["products"]
    assert again[FRAME_COUNTS] == keys[FRAME_COUNTS]
    assert again["ir_solution"] != keys["ir_solution"]
    assert revision.json("provenance.json")["inputs"]["ir"]["reused"]["frame_counts"]


def test_uncertainty_independent_run_ro70(
    data: Path, production: Path, work: Path, database: SpecimenDatabase
) -> None:
    """A Monte Carlo with another seed agrees with production's σ within four combined
    Monte Carlo standard errors (a standard deviation from K draws has a relative
    standard error of about 1/√(2(K − 1)); two independent ones differ by √2 of that),
    the margin agreed for the mass refit."""
    species, condition, run_id = RUNS[0]
    p = processed(data, production, work, database, species, condition, run_id)
    recipe = recipe_for(run_id).with_settings({"ir.uncertainty.seed": 20261120})
    revision = process_run(
        p.run,
        recipe,
        RevisionStore(work / "analysis" / run_id),
        p.products,
        specimens=database,
        cache_dir=work / "cache",
        inputs=p.inputs,
        threads=int(os.environ.get("CAPA_ANALYZE_IR_THREADS", "4")),
    )
    assert revision.json("provenance.json")["inputs"]["ir"]["reused"]["frame_counts"]
    same = _same_pixels(p)
    frames = revision.table(PRODUCT).filter(pl.Series(same))
    ref = _pass1(p, "sigma").filter(pl.Series(same))
    draws = recipe.ir.uncertainty.draws
    combined = np.sqrt(2.0) / np.sqrt(2 * (draws - 1))
    for col in ("sigma_total_no_camera", "sigma_shared", "sigma_emis_ind", "sigma_spatial"):
        a = frames[col].to_numpy()
        b = ref[col].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
        rel = np.abs(a[ok] - b[ok]) / b[ok]
        assert np.quantile(rel, 0.99) <= 4 * combined, col
        assert abs(np.median(a[ok] / b[ok]) - 1) <= 4 * combined, col
    # The nominal does not depend on the draws.
    a, b = frames["t_back_k"].to_numpy(), ref["t_nom_prod"].to_numpy()
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.nanmax(np.abs(a - b)) <= 0.01


def test_mean_pixel_temperature_on_ro70(
    data: Path, production: Path, work: Path, database: SpecimenDatabase
) -> None:
    """The defaults on RO-70: the mean pixel temperature differs from the temperature of
    the region's mean signal by a few tenths of a kelvin (RO-70's foil is fairly even:
    median spread 5.7 K; measured −0.30 to +0.35 K); the spatial σ counts the native
    pixels."""
    species, condition, run_id = RUNS[0]
    p = processed(data, production, work, database, species, condition, run_id)
    revision = process_run(
        p.run,
        recipe_for(run_id, production_quantity=False),
        RevisionStore(work / "analysis" / run_id),
        p.products,
        specimens=database,
        cache_dir=work / "cache",
        inputs=p.inputs,
        threads=int(os.environ.get("CAPA_ANALYZE_IR_THREADS", "4")),
    )
    reused = revision.json("provenance.json")["inputs"]["ir"]["reused"]
    assert reused["frame_counts"]
    pixels = revision.table("product_pixels.parquet")
    frames = revision.table(PRODUCT)
    rows = np.searchsorted(frames["frame"].to_numpy(), pixels["frame"].to_numpy())
    exposure = pixels["time_s"].to_numpy() >= 0
    mean = pixels["t_mean_pixel_k"].to_numpy()[exposure]
    signal = frames["t_back_k"].to_numpy()[rows][exposure]
    both = np.isfinite(mean) & np.isfinite(signal)
    diff = (signal - mean)[both]
    assert both.sum() > 0.95 * exposure.sum()
    assert abs(np.median(diff)) < 0.1 and np.max(np.abs(diff)) < 1.0
    spread = pixels["t_sd_pixel_k"].to_numpy()[exposure][both]
    assert np.all(spread >= 0) and np.median(spread) < 30.0
    # The native count is a quarter of the displayed one: the spatial σ doubles.
    mine = frames["sigma_spatial"].to_numpy()
    theirs = p.revision.table(PRODUCT)["sigma_spatial"].to_numpy()
    ok = np.isfinite(mine) & np.isfinite(theirs) & (theirs > 0)
    assert np.median(mine[ok] / theirs[ok]) == pytest.approx(2.0, rel=0.02)
