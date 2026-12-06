"""Each recovery case against the values the image model gave when it was validated.

Every fitted temperature within 1 K and every fitted offset of the opening (in the
corner cases, the opening itself) within 0.02 px of the expected one.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from .cases import SLUG_CASES, SLUG_WALLS, WOOD_CASES, WOOD_WALLS, run_job
from .conftest import enabled

EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text(encoding="utf-8"))
CORNERS = json.loads((Path(__file__).parent / "corners.json").read_text(encoding="utf-8"))
JOBS = (
    [("slug", c, w) for w in SLUG_WALLS for c in SLUG_CASES]
    + [("wood", c, w) for w in WOOD_WALLS for c in WOOD_CASES]
    + [("corner_slug", f"{c['hold']}|{c['case']}", "-") for c in CORNERS["slug"]["cases"]]
    + [("corner_wood", c["case"], "-") for c in CORNERS["wood"]["cases"]]
)
PX_KEYS = ("r0", "r0_scan_min", "cx", "cy")


def _expected(kind: str, case: str, wall: str) -> dict[str, Any]:
    if kind == "corner_slug":
        hold, _, name = case.partition("|")
        return next(
            c for c in CORNERS["slug"]["cases"] if c["hold"] == int(hold) and c["case"] == name
        )
    if kind == "corner_wood":
        return next(c for c in CORNERS["wood"]["cases"] if c["case"] == case)
    return next(e for e in EXPECTED[kind] if e["case"] == case and e["wall"] == wall)


TOL_K = 1.0
TOL_PX = 0.02


def _init() -> None:
    # One BLAS thread per worker process: the cases run side by side.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


@pytest.fixture(scope="module")
def results() -> dict[tuple[str, str, str], dict[str, Any]]:
    if not enabled():
        pytest.skip("CAPA_ANALYZE_RECOVERY is not 1")
    workers = int(os.environ.get("CAPA_ANALYZE_RECOVERY_WORKERS", "16"))
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        return dict(zip(JOBS, ex.map(run_job, JOBS), strict=True))


@pytest.mark.parametrize("job", JOBS, ids=[f"{k}-{w}-{c}" for k, c, w in JOBS])
def test_case_matches_its_validated_result(
    job: tuple[str, str, str], results: dict[tuple[str, str, str], dict[str, Any]]
) -> None:
    kind, case, wall = job
    want = _expected(kind, case, wall)
    got = results[job]
    off = []
    for label, values in want.items():
        if label in ("case", "wall", "hold"):
            continue
        for key, ref in values.items():
            if key == "rms":
                continue
            value = got[label][key]
            tol = TOL_PX if key in PX_KEYS else TOL_K
            if abs(value - ref) > tol:
                off.append(f"{label} {key}: {value:.4f} against {ref:.4f}")
    assert not off, "; ".join(off)
