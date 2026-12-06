"""Cavity contracts against the research repo.

The view factors: the cavity's bands traced with the research's own dimensions
(the parameter ledger's stack, the punched 65.0 mm ring, the face at the case's
mean sample thickness and two foil layers, no adhesive) and its receiver (the
run's production region, its pixels placed with production's centre and scale)
must give the research's receiver rows
(``charts/capa/ir_uncertainty/cavity_reflection/rows_<case>.npz``) and the run's
band-table weights (``<run>.npz``). Seconds.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from capa_analyze.methods.cavity.geometry import CavityDims
from capa_analyze.methods.cavity.viewfactors import (
    ReceiverRows,
    cavity_bands,
    receiver_rows,
    region_weights,
)

MM = 1e-3
DF72 = "2026-11-13_162336_OX30_DF-72"
CASE = ("douglas_fir", "30kW_21O2")
FOIL_LAYERS_MM = 2 * 0.0127
"""The research's face: the sample's bottom and two 12.7 µm foils, no adhesive."""
RESEARCH_DIMS = CavityDims(
    cup_depth=25.0 * MM,
    cup_floor_thickness=0.889 * MM,
    cup_floor_bore=71.9 * MM,
    holder_bore=71.8 * MM,
    holder_bore_depth=14.75 * MM,
    holder_od=87.2 * MM,
    holder_outer_chamfer=0.5 * MM,
    holder_corner_visible=36.2 * MM,
    ring_bore_nominal=65.0 * MM,
    tube_bore=90.0 * MM,
    tube_length=44.0 * MM,
    anchor_bore=64.6 * MM,
    anchor_thickness=0.66 * MM,
)
GROUP_TOL = 0.005


def _env(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


@pytest.fixture(scope="module")
def data() -> Path:
    path = _env("CAPA_ANALYZE_DATA")
    if path is None:
        pytest.skip("CAPA_ANALYZE_DATA is not set")
    return path


@pytest.fixture(scope="module")
def production(data: Path) -> Path:
    path = _env("CAPA_ANALYZE_PRODUCTION") or data.parents[1] / "charts" / "capa"
    if not (path / "ir_uncertainty" / "cavity_reflection").is_dir():
        pytest.skip(f"no research band tables under {path}")
    return path


def _case_thickness_mm(data: Path) -> float:
    """The case's mean sample thickness as the research reads it: the samples
    workbook's thickness of each run's sample."""
    species, flux = CASE
    numbers = []
    for manifest in sorted((data / species / flux).glob("*/manifest.json")):
        sample_id = json.loads(manifest.read_text(encoding="utf-8"))["sample"]["id"]
        found = re.search(r"(\d+)$", sample_id)
        assert found is not None
        numbers.append(int(found.group(1)))
    book = openpyxl.load_workbook(data / species / "samples.xlsx", read_only=True, data_only=True)
    rows = list(book.active.iter_rows(values_only=True))  # type: ignore[union-attr]
    col = rows[0].index("Thickness (mm)")
    thick = {r[0]: float(r[col]) for r in rows[1:] if r[0] in numbers}
    assert set(thick) == set(numbers)
    return float(np.mean(list(thick.values())))


@pytest.fixture(scope="module")
def research_rows(data: Path) -> ReceiverRows:
    face = (_case_thickness_mm(data) + FOIL_LAYERS_MM) * MM
    bands = cavity_bands(RESEARCH_DIMS, face, RESEARCH_DIMS.ring_bore_nominal, anchor=True)
    return receiver_rows(bands, RESEARCH_DIMS.ring_bore_nominal / 2)


def test_the_traced_rows_are_the_research_s(research_rows: ReceiverRows, production: Path) -> None:
    species, flux = CASE
    ref = np.load(production / "ir_uncertainty/cavity_reflection" / f"rows_{species}_{flux}.npz")
    assert np.array_equal(ref["edges"], research_rows.edges)
    assert np.abs(ref["rows"] - research_rows.rows).max() < 1e-12


def test_df72_s_region_weights_are_its_band_table_s(
    research_rows: ReceiverRows, production: Path
) -> None:
    species, flux = CASE
    geo = json.loads(
        (production / f"insulation_model/ir_v2/enclosure_ir_geom_{species}_{flux}.json").read_text(
            encoding="utf-8"
        )
    )[DF72]
    packed = np.load(production / f"video_sync/_ir_cache/{DF72}_ellipse.npz")
    shape = tuple(int(v) for v in packed["shape"])
    region = np.unpackbits(packed["mask"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    yy, xx = np.indices(shape)
    radius = np.hypot(xx - geo["cx_px"], yy - geo["cy_px"]) * geo["mm_per_px"] * MM
    weights, beyond = region_weights(research_rows, radius[region])
    assert beyond == 0
    table = np.load(production / "ir_uncertainty/cavity_reflection" / f"{DF72}.npz")
    names = [str(n) for n in table["band_names"]]
    assert names == list(research_rows.names)

    def by_group(w: np.ndarray) -> dict[str, float]:
        def total(*prefixes: str) -> float:
            return float(sum(v for n, v in zip(names, w, strict=True) if n.startswith(prefixes)))

        return {
            "bore": total("bore_"),
            "holder bore": total("holderbore_", "cupfloor"),
            "tube": total("cooledwall", "gap_mouth"),
            "open end": total("aperture"),
        }

    got, want = by_group(weights), by_group(np.asarray(table["w"], float))
    assert want == pytest.approx(
        {"bore": 0.382, "holder bore": 0.173, "tube": 0.213, "open end": 0.232}, abs=5e-4
    )
    for group, value in want.items():
        assert got[group] == pytest.approx(value, abs=GROUP_TOL), group
