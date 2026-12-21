"""Each recovery case against the values the image model gives for it.

Two runs of the set. With the scripts' rule for a term (a term enters the solve
only with more than 20 px of weight), every fitted temperature within 1 K and
every fitted offset of the opening (in the corner cases, the opening itself)
within 0.02 px of the values logged when the image model was validated. With the
fit's ties (``methods.cavity.fit.Ties``), the same against the values this code
gives (``expected_tied.json``), and the slug and wood cases against what was
drawn (:data:`DRAWN_TOL`).

The logged values carry the scripts' rule's errors: against the drawing, its
wood openings sit 0.2 px (flat wall) to 0.5 px (steep) inside, its wall bottom 16
and 47 K off. The ties' are the values to hold the method to.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import pytest

from .cases import (
    SLUG_CASES,
    SLUG_LEVELS,
    SLUG_WALLS,
    WOOD_CASES,
    WOOD_LEVELS,
    WOOD_WALLS,
    run_job,
)
from .conftest import enabled

HERE = Path(__file__).parent
LOGGED = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
CORNERS = json.loads((HERE / "corners.json").read_text(encoding="utf-8"))
TIED = json.loads((HERE / "expected_tied.json").read_text(encoding="utf-8"))


def _jobs(rule: str) -> list[tuple[str, str, str, str]]:
    return (
        [(rule, "slug", c, w) for w in SLUG_WALLS for c in SLUG_CASES]
        + [(rule, "wood", c, w) for w in WOOD_WALLS for c in WOOD_CASES]
        + [(rule, "corner_slug", f"{c['hold']}|{c['case']}", "-") for c in CORNERS["slug"]["cases"]]
        + [(rule, "corner_wood", c["case"], "-") for c in CORNERS["wood"]["cases"]]
    )


JOBS = _jobs("tied") + _jobs("scripts")
PX_KEYS = ("r0", "r0_scan_min", "cx", "cy")
ON_A_STEP = {("scripts", "slug", "slant off 0.3 px in x", "steep"): "2D one level"}
"""A fit the scripts' rule stops on one of its steps: the face's centre term in one
sector sits at exactly 20 px of weight, and where the fit stops along that edge is
decided by rounding (the port and the scripts part at one finite-difference point
8.7e-5 px of weight apart), so the logged value cannot be held to 1 K and 0.02 px."""
TOL_K = 1.0
TOL_PX = 0.02

DRAWN_TOL: dict[tuple[str, str], dict[str, float]] = {
    ("slug", "flat"): {
        "r0": 0.10,
        "bore:a": 27.0,
        "bore:b": 27.0,
        "ringunder": 5.0,
        "holderbore": 2.5,
    },
    ("slug", "steep"): {
        "r0": 0.30,
        "bore:a": 15.0,
        "bore:b": 45.0,
        "ringunder": 5.0,
        "holderbore": 2.5,
    },
    ("wood", "flat"): {
        "r0": 0.20,
        "bore:a": 12.0,
        "bore:b": 16.0,
        "ringunder": 2.5,
        "holderbore": 1.0,
    },
    ("wood", "steep"): {
        "r0": 0.20,
        "bore:a": 11.0,
        "bore:b": 25.0,
        "ringunder": 3.0,
        "holderbore": 1.2,
    },
}
"""How near the tied fit (wall top and bottom) comes to the drawing, by scene and
wall: the largest error over the cases, rounded up. The largest errors are the
cases that change what the fit does not know: a blur 0.1 px off its value, the
bore's taper, a face dimmer at its edge move the wall's top and bottom by up to
25 K, and a steep wall's bottom, seen in its last pixel, by up to 41 K."""
CLEAN_TOL = {"r0": 0.01, "band": 1.5}
"""...and where nothing is changed (the case ``nothing``): the opening within
0.006 px and every band within 1.0 K on both scenes and walls. Under the scripts'
rule the wood scene's missed by 0.22 px (flat wall) and 0.42 px (steep), its wall
bottom by 16 and 44 K."""


def _init() -> None:
    # One BLAS thread per worker process: the cases run side by side.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


@pytest.fixture(scope="module")
def results() -> dict[tuple[str, str, str, str], dict[str, Any]]:
    if not enabled():
        pytest.skip("CAPA_ANALYZE_RECOVERY is not 1")
    workers = int(os.environ.get("CAPA_ANALYZE_RECOVERY_WORKERS", "16"))
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        return dict(zip(JOBS, ex.map(run_job, JOBS), strict=True))


def _expected(rule: str, kind: str, case: str, wall: str) -> dict[str, Any]:
    if rule == "tied":
        return cast(
            dict[str, Any],
            next(e for e in TIED[kind] if e["case"] == case and e.get("wall", "-") == wall),
        )
    if kind == "corner_slug":
        hold, _, name = case.partition("|")
        return cast(
            dict[str, Any],
            next(
                c for c in CORNERS["slug"]["cases"] if c["hold"] == int(hold) and c["case"] == name
            ),
        )
    if kind == "corner_wood":
        return cast(dict[str, Any], next(c for c in CORNERS["wood"]["cases"] if c["case"] == case))
    return cast(
        dict[str, Any], next(e for e in LOGGED[kind] if e["case"] == case and e["wall"] == wall)
    )


@pytest.mark.parametrize("job", JOBS, ids=["-".join((r, k, w, c)) for r, k, c, w in JOBS])
def test_case_matches_its_expected_values(
    job: tuple[str, str, str, str], results: dict[tuple[str, str, str, str], dict[str, Any]]
) -> None:
    rule, kind, case, wall = job
    want = _expected(rule, kind, case, wall)
    got = results[job]
    off = []
    for label, values in want.items():
        if label in ("case", "wall", "hold") or ON_A_STEP.get(job) == label:
            continue
        for key, ref in values.items():
            if key == "rms":
                continue
            value = got[label][key]
            tol = TOL_PX if key in PX_KEYS else TOL_K
            if abs(value - ref) > tol:
                off.append(f"{label} {key}: {value:.4f} against {ref:.4f}")
    assert not off, "; ".join(off)


def _drawn(kind: str, case: str, wall: str) -> dict[str, float]:
    if kind == "slug":
        lv = dict(SLUG_LEVELS, bore=SLUG_WALLS[wall])
    else:
        lv = dict(WOOD_LEVELS, bore=WOOD_WALLS[wall])
    return {
        "bore:a": lv["bore"][0],
        "bore:b": lv["bore"][1],
        "ringunder:a": lv["ringunder"][0],
        "ringunder:b": lv["ringunder"][1],
        "holderbore:a": lv["holderbore"][0],
        "holderbore:b": lv["holderbore"][1],
    }


DRAWN_JOBS = [j for j in JOBS if j[0] == "tied" and j[1] in ("slug", "wood")]


@pytest.mark.parametrize("job", DRAWN_JOBS, ids=["-".join((k, w, c)) for _, k, c, w in DRAWN_JOBS])
def test_the_tied_fit_finds_what_was_drawn(
    job: tuple[str, str, str, str], results: dict[tuple[str, str, str, str], dict[str, Any]]
) -> None:
    _, kind, case, wall = job
    fit = results[job]["2D top/bottom" if kind == "slug" else "top/bottom"]
    tol = DRAWN_TOL[(kind, wall)]
    if case == "nothing":
        tol = {
            "r0": CLEAN_TOL["r0"],
            "bore": CLEAN_TOL["band"],
            "ringunder": CLEAN_TOL["band"],
            "holderbore": CLEAN_TOL["band"],
        }
    off = []
    if abs(fit["r0"]) > tol["r0"]:
        off.append(f"opening {fit['r0']:+.3f} px")
    for key, drawn in _drawn(kind, case, wall).items():
        limit = tol.get(key, tol.get(key.split(":")[0], 0.0))
        if abs(fit[key] - drawn) > limit:
            off.append(f"{key} {fit[key] - drawn:+.2f} K (limit {limit})")
    assert not off, "; ".join(off)
