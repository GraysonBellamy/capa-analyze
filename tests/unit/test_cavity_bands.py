"""The camera-band table built from a run's cavity bands."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import polars as pl
import pytest

from capa_analyze.methods.cavity.viewfactors import cavity_bands, receiver_rows, region_weights
from capa_analyze.methods.radiometry import background as bg
from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.uncertainty.montecarlo import Atmosphere
from capa_analyze.pipeline.cavity import (
    CAMERA_PREFIXES,
    TUBE_PREFIXES,
    CavityResult,
    _not_judged,
    camera_band_table,
    covered_rows,
    level_column,
    region_view,
)
from capa_analyze.pipeline.inputs import band_table_arrays, read_band_table
from capa_analyze.pipeline.ir import radiosity_converter

from .cavity_scene import MM, response, setup, true_geometry

NAMES = tuple(b.name for b in cavity_bands(setup().dims, 7.25 * MM, 65.6 * MM, anchor=True))
ROWS = 5


def _temps(**over: float) -> pl.DataFrame:
    base = {
        "wall_one_level": 520.0,
        "wall_top": 540.0,
        "wall_bottom": 500.0,
        "ring_underside_inner": 460.0,
        "ring_underside_outer": 430.0,
        "holder_bore_top": 431.0,
        "holder_bore_bottom": 424.0,
        "holder_underside_inner": 417.0,
        "holder_underside_outer": 391.0,
        "face_centre": 690.0,
    }
    base.update(over)
    cols: dict[str, object] = {
        "time_s": np.arange(ROWS, dtype=float),
        "covered": np.array([True, True, False, True, True]),
    }
    for k, v in base.items():
        values = np.full(ROWS, v)
        values[2] = v + 50.0  # an uncovered row's own reading is not used
        cols[f"{k}_k"] = values
    return pl.DataFrame(cols)


def _table(wall: str = "one_level") -> bg.BandTable:
    weights = np.linspace(0.0, 1.0, len(NAMES))
    weights /= weights.sum()
    return camera_band_table(
        _temps(), NAMES, weights, wall, np.full(ROWS, 300.0), 296.0, {"run": "x"}
    )


def test_names_and_masks_are_the_research_tables() -> None:
    table = _table()
    assert len(table.band_names) == 43
    assert next(n for n, c in zip(table.band_names, table.camera, strict=True) if c) == "bore_0"
    assert table.camera.sum() == 20 + 2 + 1 + 6 + 3
    assert table.tube.sum() == 7
    for n, c, t in zip(table.band_names, table.camera, table.tube, strict=True):
        assert c == n.startswith(CAMERA_PREFIXES)
        assert t == n.startswith(TUBE_PREFIXES)


def test_each_band_takes_its_surface() -> None:
    table = _table()
    row = table.t_band_k[0]
    col = {n: row[i] for i, n in enumerate(table.band_names)}
    assert col["bore_0"] == col["bore_19"] == 520.0  # the wall flat at its one-level reading
    assert col["ringunder_0"] == 460.0 and col["ringunder_1"] == 430.0
    assert col["cupfloor_edge"] == 431.0
    assert col["holderbore_0"] == pytest.approx(431.0 + (424.0 - 431.0) * 0.5 / 6)
    assert col["holderunder_2"] == pytest.approx(417.0 + (391.0 - 417.0) * 2.5 / 3)
    assert col["cooledwall_3"] == col["gap_mouth"] == 300.0
    assert col["aperture"] == 296.0
    sloped = _table("top_bottom").t_band_k[0]
    assert sloped[NAMES.index("bore_0")] == pytest.approx(540.0 - 40.0 * 0.5 / 20)


def test_an_uncovered_row_takes_its_neighbours() -> None:
    table = _table()
    assert table.t_band_k[2, NAMES.index("ringunder_0")] == pytest.approx(460.0)
    assert not table.covered[2]


def test_camera_bands_cover_row_by_row() -> None:
    table = _table()
    ts = np.array([1.0, 1.6, 2.0, 2.4, 3.0])
    assert table.on(ts)[2].tolist() == [True, False, False, False, True]
    # An imported table's coverage is the span from its first to its last covered row.
    span = dataclasses.replace(table, per_row=False)
    assert span.on(ts)[2].all()


def test_a_check_fit_that_did_not_move_or_converge_is_not_judged() -> None:
    def record(r0: float, converged: bool = True) -> dict[str, Any]:
        geometry = {"r0_px": r0, "c_face_px": [150.0, 128.0], "shape_px": [0.0] * 4}
        return {"geometry": {**geometry, "slant_px_per_m": [0.0, 44.9]}, "converged": converged}

    main = record(65.70724481994543)
    assert _not_judged(record(65.70724469221241), main) == "did not move"
    assert _not_judged(record(65.69, converged=False), main) == "did not converge"
    assert _not_judged(record(65.69), main) == ""


def test_the_table_reads_back_in_the_band_table_format(tmp_path: object) -> None:
    from pathlib import Path

    table = _table()
    path = Path(str(tmp_path)) / "t.npz"
    np.savez_compressed(path, **band_table_arrays(table))  # type: ignore[arg-type]
    back = read_band_table(path)
    assert back.band_names == table.band_names
    assert np.allclose(back.t_band_k, table.t_band_k, atol=1e-3)
    assert back.meta["run"] == "x"


def test_the_background_is_the_band_blend_by_hand() -> None:
    table = _table()
    resp = response()
    ts = np.array([0.5, 3.5])
    fallback = bg.ConstantBackground(250.0, ts.size)
    provider = bg.BandTableBackground(table, ts, fallback)
    t_wall = np.full(ts.size, 300.0)
    got = provider(np.full(ts.size, 600.0), t_wall, resp, 296.0)
    tj, _, _ = table.on(ts)
    s = (np.asarray(planck.signal(tj, resp)) * table.weights).sum(axis=1) / table.weights.sum()
    assert got == pytest.approx(np.asarray(planck.temperature(s, resp)), abs=1e-9)


def test_counts_to_radiosity_and_back() -> None:
    import datetime as dt

    from capa_analyze.instrument import Registry
    from capa_analyze.methods.radiometry import atmosphere
    from capa_analyze.methods.radiometry.path import mirror_total_signal

    ins = Registry.builtin().resolve(dt.date(2026, 11, 13))
    atmo = Atmosphere(300.0, 299.0, 25.0, 1.0, 1.0, 2.0)
    to_k = radiosity_converter(ins, atmo)
    resp = dict(ins.camera.response)
    tau = atmosphere.mirror_segment_transmission(
        ins.rig.optical_path.distance_m, atmo.rh_percent, atmo.t_atm_k, resp
    )
    t = np.array([350.0, 500.0, 650.0])
    counts = mirror_total_signal(
        planck.signal(atmo.t_atm_k, resp),
        planck.signal(atmo.t_mirr_k, resp),
        0.0,
        planck.signal(t, resp),
        ins.mirror.rho,
        1.0,
        tau,
    )
    assert to_k(np.asarray(counts)) == pytest.approx(t, abs=1e-6)


def test_coverage_needs_frames_and_usual_spread() -> None:
    frames = np.array([30, 30, 10, 30, 30, 30])
    cols: dict[str, object] = {"frames": frames}
    spread = np.array([1.0, 1.0, 1.0, 10.0, 1.0, 1.0])
    for s in range(8):
        cols[level_column("one_level", ("bore", s, "c"))] = 100.0 + spread * (s % 2)
        cols[level_column("top_bottom", ("holderbore", s, "a"))] = np.full(frames.size, 50.0)
    covered = covered_rows(pl.DataFrame(cols), "one_level")
    assert covered.tolist() == [True, True, False, False, True, True]


def test_a_stored_check_reads_back_as_written() -> None:
    import json

    import numpy as np

    from capa_analyze.pipeline.cavity import Check

    failed: Any = np.bool_(False)  # as a comparison of numpy values gives it
    check = Check("r0_scan", np.float64(0.1), 0.02, failed, "CAVITY_FIT_UNFINISHED", "px")
    back = Check(**json.loads(json.dumps(check.to_dict(), default=str)))
    assert back.passed is False and back.value == 0.1
    assert Check(**{**check.to_dict(), "passed": "False"}).passed is False


def test_region_view_and_band_table_match_traced_weights_and_track_bore_and_scale() -> None:
    geo = true_geometry(r_anchor=65.0)
    yy, xx = np.indices((240, 320))
    region = np.hypot(xx - geo.c_face[0], yy - geo.c_face[1]) <= 50.0
    mm_per_px = geo.setup.camera.scale_at(geo.z_face) / MM
    cavity = CavityResult(True, setup=geo.setup, geometry=geo, holder={"scale": 1.0})
    weights, names, facts = region_view(cavity, region, mm_per_px)
    bore = 2.0 * geo.bore_radius
    rows = receiver_rows(cavity_bands(geo.setup.dims, geo.z_face, bore, anchor=True), 0.5 * bore)
    direct, beyond = region_weights(
        rows, np.hypot(xx[region] - geo.c_face[0], yy[region] - geo.c_face[1]) * mm_per_px * MM
    )
    assert beyond == 0 and facts["pixels"] == int(region.sum())
    assert names == rows.names
    np.testing.assert_allclose(weights, direct, atol=1e-12)
    table = camera_band_table(
        _temps(), names, weights, "one_level", np.full(ROWS, 300.0), 296.0, {"run": "x"}
    )
    np.testing.assert_allclose(table.weights, direct, atol=1e-12)
    # Changing the fitted bore or holder scale changes the bore view-factor share.
    wider = dataclasses.replace(geo, r0=geo.r0 + 2.0)
    w_wider, _, _ = region_view(
        CavityResult(True, setup=geo.setup, geometry=wider, holder={"scale": 1.0}),
        region,
        mm_per_px,
    )
    w_scaled, _, _ = region_view(
        CavityResult(True, setup=geo.setup, geometry=geo, holder={"scale": 1.05}),
        region,
        mm_per_px,
    )
    bore_idx = [i for i, n in enumerate(names) if n.startswith("bore_")]
    assert w_wider[bore_idx].sum() < weights[bore_idx].sum()
    assert w_scaled[bore_idx].sum() < weights[bore_idx].sum()
