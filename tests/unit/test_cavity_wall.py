"""The bore wall's model and the back boundary's T_surr."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from capa_analyze.methods.cavity import tsurr
from capa_analyze.methods.cavity import wall as w
from capa_analyze.methods.radiometry import planck

from .cavity_scene import MM, response, setup


def _band(t: np.ndarray) -> np.ndarray:
    return np.asarray(planck.signal(np.asarray(t, dtype=float), response()), dtype=float)


def _model() -> w.WallModel:
    return w.WallModel(setup().dims, 32.8 * MM, 7.9 * MM, _band, rays=20_000)


def _even(t: float) -> w.Drive:
    sb = w.SIGMA_SB * t**4
    b = float(_band(np.array(t)))
    return w.Drive(t, sb, b, t, t, sb, b, t, t)


def test_a_cavity_at_one_temperature_keeps_its_wall_there() -> None:
    model = _model()
    rec = w.simulate(model, np.array([0.0, 60.0]), lambda _: _even(500.0), w.WallSettings())
    assert np.allclose(rec.j_total, w.SIGMA_SB * 500.0**4, rtol=2e-4)
    g = tsurr.irradiation(
        np.array([0.6, 0.4]),
        ["bore_0", "aperture"],
        np.full((1, 2), 500.0),
        rec.j_total[:1],
        rec.depth_fraction,
    )
    assert tsurr.t_surr(g) == pytest.approx(500.0, abs=0.05)


def test_the_view_factors_close_and_the_tie_meets_its_target() -> None:
    assert w.disc_share(0.0, 0.03) == pytest.approx(0.5)
    f = w.ring_view_factors(np.linspace(0.0, 0.02, 11), 0.03)
    assert np.allclose(f.sum(axis=1), 1.0)
    model = _model()
    d = _even(450.0)
    t_wall = np.linspace(520.0, 420.0, model.nz)
    target = float(_band(np.array(470.0)))
    shift = w.tie(model, t_wall, d, target)
    assert model.band_radiosity(t_wall + shift, d).mean() == pytest.approx(target, rel=1e-4)
    # The below view: every wall ring sees some of the holder bore and of the deeper cavity.
    assert (model.f_wk.sum(axis=1) > 0).all() and (model.f_wb > 0).all()


def test_the_ring_s_in_band_emissivity_is_its_calibration_clipped() -> None:
    assert w.eps_band(450.0) == pytest.approx(0.756)
    assert w.eps_band(1000.0) == pytest.approx(0.6) and w.eps_band(0.0) == pytest.approx(0.85)


def test_recorded_ring_board_selects_its_conductivity() -> None:
    from capa_analyze.pipeline.tsurr import recorded_board

    assert recorded_board("Kaowool M Board, 65 mm ring") == "M"
    assert recorded_board("Kaowool PM") == "PM"
    assert recorded_board("Kaowool insulation") is None
    temperature = np.array([500.0])
    assert w.conductivity(temperature, board="M")[0] == pytest.approx(0.0654937363)
    assert w.conductivity(temperature, board="PM")[0] == pytest.approx(0.05575985995)


def test_boundary_requires_measured_rows_and_keys_its_low_wall_target(tmp_path: Path) -> None:
    from capa_analyze.methods.radiometry.background import BandTable
    from capa_analyze.pipeline.cavity import CavityResult
    from capa_analyze.pipeline.products import ProductStore
    from capa_analyze.pipeline.tsurr import TsurrResult, run_tsurr

    from .cavity_scene import true_geometry

    t = np.arange(-5.0, 43.0)
    good = (t != 15.0) & (t != 20.0)
    wall = np.full(t.size, 500.0)
    holder = np.where(t < 0, 296.0, 420.0)
    surfaces = pl.DataFrame(
        {
            "wall_one_level_k": wall,
            "holder_bore_top_k": holder,
            "holder_bore_bottom_k": holder,
            "ring_underside_inner_k": wall,
        }
    )
    bands = BandTable(
        t,
        np.column_stack((wall, holder, np.full(t.size, 295.0))),
        np.array([0.4, 0.3, 0.3]),
        ("bore_0", "cooledwall_0", "aperture"),
        np.array([True, False, False]),
        np.array([False, True, False]),
        holder,
        good,
        per_row=True,
    )
    geo = true_geometry(r_anchor=65.0)
    cavity = CavityResult(True, setup=geo.setup, geometry=geo)
    grid = np.arange(42.0)
    back = 400 + 0.3 * grid
    store = ProductStore(tmp_path)

    def boundary(sigma: float) -> TsurrResult:
        return run_tsurr(
            cavity,
            surfaces.with_columns(pl.lit(sigma).alias("wall_one_level_d_blur_k")),
            bands,
            bands.weights,
            grid,
            back,
            (np.array([300, 600]), np.array([0.9, 0.9])),
            response(),
            store,
            insulation="Kaowool M Board",
        )

    small = boundary(1.0)
    wide = boundary(10.0)
    assert small.table is not None and wide.table is not None
    assert small.facts["room_k"] == 296.0 and small.facts["ring_board"] == "M"
    assert small.facts["key"] != wide.facts["key"] and boundary(10.0).reused
    assert not small.table["covered"][15] and np.isnan(small.table["t_surr_k"][15])
    assert not small.table["covered"][20] and np.isnan(small.table["t_surr_k"][20])
    assert small.table["covered"][14] and small.table["covered"][16]
    assert small.table["covered"][19] and small.table["covered"][21]
    assert wide.table["t_surr_low_k"][14] < small.table["t_surr_low_k"][14]
    np.testing.assert_equal(small.table["t_back_k"].to_numpy(), back)
