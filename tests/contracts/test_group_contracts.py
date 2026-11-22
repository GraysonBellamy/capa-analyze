"""Group averages against production's ``processed/averaged.csv``.

The arithmetic: production's own per-run ``processed/*_detailed.csv``, in
run-id order, through :mod:`capa_analyze.methods.replicate` equal every value
of ``averaged.csv`` bit for bit, and through the group pipeline every byte of
``averaged.csv``'s first ten columns (the export adds its other columns after
them), on the five bundle-era groups.

End to end, on the two groups of the 8 contract runs (processed as the IR
contracts do): the back-face temperature within the cold holes' effect, since
capa-analyze averages the whole region and production removed its cold holes
(the averaging arithmetic itself is the bit-for-bit test above); mass and MLR
within the agreed margin, because production's per-run curves are Bayesian
posterior means and capa-analyze's the analytic fit: mass within 0.005 g; MLR within 1 % of peak from 60 s to 30 s
before the end and 3 % at the edges; the SE columns within 5 % rms of their
largest value.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from capa_analyze.export.tables import averaged_table
from capa_analyze.methods.replicate.average import mean_se, stack, temperature
from capa_analyze.pipeline.group import PRODUCT_AVG, average_group, average_products
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.revision import RevisionStore
from capa_analyze.specimens import SpecimenDatabase
from tests.contracts.test_ir_contracts import (
    COLD_HOLE_EFFECT_K,
    data,
    database,
    processed,
    work,
)
from tests.contracts.test_mass_contracts import RUNS

__all__ = ["data", "database", "work"]  # fixtures shared with the IR contracts

GROUPS = (
    "red_oak/25kW_21O2",
    "douglas_fir/30kW_21O2",
    "douglas_fir/25kW_21O2",
    "red_oak/30kW_21O2",
    "red_oak/35kW_21O2",
)
"""The bundle-era groups with a production ``averaged.csv``."""
CONTRACT_GROUPS = GROUPS[:2]
"""The groups of the 8 contract runs (``tests/contracts/test_mass_contracts.py``)."""


def _env(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


@pytest.fixture(scope="session")
def production() -> Path:
    data = _env("CAPA_ANALYZE_DATA")
    if data is None:
        pytest.skip("CAPA_ANALYZE_DATA is not set")
    path = _env("CAPA_ANALYZE_PRODUCTION") or data.parents[1] / "charts" / "capa"
    if not path.is_dir():
        pytest.skip(f"no production outputs at {path}")
    return path


def production_runs(production: Path, group: str) -> dict[str, pl.DataFrame]:
    """Production's per-run 1 s files of a group, by run id, in run-id order."""
    folder = production / group / "processed"
    files = sorted(folder.glob("*_detailed.csv"))
    if not files or not (folder / "averaged.csv").is_file():
        pytest.skip(f"no production average for {group}")
    return {p.name.removesuffix("_detailed.csv"): pl.read_csv(p) for p in files}


@pytest.mark.parametrize("group", GROUPS)
def test_arithmetic_on_production_runs(production: Path, group: str) -> None:
    """Production's per-run files averaged here equal ``averaged.csv`` bit for bit."""
    runs = production_runs(production, group)
    assert list(runs) == sorted(runs)
    reference = pl.read_csv(production / group / "processed" / "averaged.csv")

    def col(name: str) -> np.ndarray:
        return stack([d[name].to_numpy() for d in runs.values()])

    mass, mlr = mean_se(col("Mass (g)")), mean_se(col("MLR (kg/m2/s)"))
    tc = temperature(col("TC back 1 (K)"), col("TC back 1 sigma (K)"))
    got = {
        "Time (s)": np.arange(mass.mean.size, dtype=float),
        "Mass (g)": mass.mean,
        "Mass (g) SE": mass.sem,
        "MLR (kg/m2/s)": mlr.mean,
        "MLR (kg/m2/s) SE": mlr.sem,
        "TC back 1 (K)": tc.mean,
        "TC back 1 (K) SE": tc.sem,
        "TC sigma_T mean (K)": tc.sigma_mean,
        "TC back 1 (K) combined SE": tc.combined,
        "TC n replicates": tc.n.astype(float),
    }
    assert list(got) == reference.columns
    for name, values in got.items():
        expected = reference[name].to_numpy().astype(float)
        assert np.array_equal(values, expected, equal_nan=True), name


AS_PRODUCT = {
    "Time (s)": "time_s",
    "Mass (g)": "mass_g",
    "MLR (kg/m2/s)": "mlr",
    "TC back 1 (K)": "tc_back_1_k",
    "TC back 1 sigma (K)": "tc_back_1_sigma_k",
    "TC sigma shared (K)": "tc_sigma_shared_k",
}
"""Production's per-run columns under the 1 s product's names."""


@pytest.mark.parametrize("group", GROUPS)
def test_averaged_csv_bytes(production: Path, group: str) -> None:
    """The group pipeline writes production's bytes in ``averaged.csv``'s first ten columns."""
    runs = production_runs(production, group)
    products = [
        d.select([pl.col(a).cast(pl.Float64).alias(b) for a, b in AS_PRODUCT.items()])
        for d in runs.values()
    ]
    table = averaged_table(average_products(products, resolve()))
    buffer = io.BytesIO()
    table.write_csv(buffer)
    expected = (production / group / "processed" / "averaged.csv").read_bytes()
    assert buffer.getvalue() == expected


MASS_MARGIN_G = 0.005
MLR_INTERIOR = 0.01
MLR_EDGE = 0.03
SE_RMS = 0.05


@pytest.mark.parametrize("group", CONTRACT_GROUPS)
def test_end_to_end(
    group: str,
    data: Path,
    production: Path,
    work: Path,
    database: SpecimenDatabase,
    tmp_path: Path,
) -> None:
    """The 8 contract runs processed here and averaged: production's ``averaged.csv``."""
    species, condition = group.split("/")
    members = [
        processed(data, production, work, database, s, c, r).revision
        for s, c, r in RUNS
        if (s, c) == (species, condition)
    ]
    revision, _ = average_group(group, members, resolve(), RevisionStore(tmp_path / group))
    ours = averaged_table(revision.table(PRODUCT_AVG))
    reference = pl.read_csv(production / group / "processed" / "averaged.csv")
    assert ours.columns == reference.columns
    assert ours.height == reference.height
    assert np.array_equal(ours["Time (s)"].to_numpy(), reference["Time (s)"].to_numpy())
    a = ours["TC back 1 (K)"].to_numpy()
    b = reference["TC back 1 (K)"].to_numpy().astype(float)
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 0.9 * np.isfinite(b).sum()
    assert np.max(np.abs(a[both] - b[both])) <= COLD_HOLE_EFFECT_K

    mass = np.abs(ours["Mass (g)"].to_numpy() - reference["Mass (g)"].to_numpy())
    assert mass.max() <= MASS_MARGIN_G
    a, b = ours["MLR (kg/m2/s)"].to_numpy(), reference["MLR (kg/m2/s)"].to_numpy()
    peak = np.nanmax(np.abs(b))
    diff = np.abs(a - b) / peak
    t = ours["Time (s)"].to_numpy()
    interior = (t >= 60.0) & (t <= t[-1] - 30.0)
    assert diff[interior].max() <= MLR_INTERIOR
    assert diff.max() <= MLR_EDGE
    for name in ("Mass (g) SE", "MLR (kg/m2/s) SE"):
        a, b = ours[name].to_numpy(), reference[name].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        both = np.isfinite(a) & np.isfinite(b)
        rms = float(np.sqrt(np.mean((a[both] - b[both]) ** 2)))
        assert rms <= SE_RMS * np.nanmax(np.abs(b)), name
