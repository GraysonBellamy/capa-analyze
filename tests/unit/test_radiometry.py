"""The radiometric model on synthetic values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pytest
from numpy.typing import NDArray

from capa_analyze.instrument import Registry
from capa_analyze.methods.radiometry import atmosphere, background, emissivity, path, planck, solve

# MDH_5's curve, whose values these tests check against production.
INS = Registry.builtin().resolve(date(2026, 11, 9), pins={"emissivity": "emissivity/paint_mdh5"})
CAL = INS.camera.response
RHO = INS.mirror.rho


def test_planck_round_trip_and_derivative() -> None:
    t = np.linspace(280.0, 900.0, 200)
    s = planck.signal(t, CAL)
    assert np.allclose(planck.temperature(s, CAL), t, rtol=0, atol=1e-9)
    d = planck.dsignal_dtemperature(t, CAL)
    numeric = (planck.signal(t + 1e-3, CAL) - planck.signal(t - 1e-3, CAL)) / 2e-3
    assert np.allclose(d, numeric, rtol=1e-6)
    assert np.all(np.diff(s) > 0)


def test_transmission_is_close_to_one_for_short_paths() -> None:
    h = atmosphere.absolute_humidity(22.0, 300.0)
    assert 4.0 < h < 8.0  # g/m³ at 22 % and 27 °C
    tau = atmosphere.transmission(0.15, h, CAL)
    assert 0.99 < tau < 1.0
    assert atmosphere.mirror_segment_transmission(0.3, 22.0, 300.0, CAL) == tau
    assert atmosphere.transmission(0.6, h, CAL) < tau


def test_mirror_path_inverts_its_forward_model() -> None:
    tau = atmosphere.mirror_segment_transmission(0.3, 22.0, 300.0, CAL)
    s_atm, s_mirr = planck.signal(300.0, CAL), planck.signal(301.0, CAL)
    s_amb = planck.signal(np.array([310.0, 350.0]), CAL)
    s_obj = planck.signal(np.array([500.0, 700.0]), CAL)
    eps = np.array([0.9, 0.95])
    s_tot = path.mirror_total_signal(s_atm, s_mirr, s_amb, s_obj, RHO, eps, tau)
    back = path.mirror_object_signal(s_tot, s_atm, s_mirr, s_amb, RHO, eps, tau)
    assert np.allclose(back, s_obj, rtol=1e-12)
    eps_back = path.mirror_emissivity(s_tot, s_atm, s_mirr, s_amb, s_obj, RHO, tau)
    assert np.allclose(eps_back, eps, rtol=1e-12)
    same = path.mirror_emissivity(s_tot, s_atm, s_mirr, s_amb, s_amb, RHO, tau)
    assert np.all(np.isinf(same))


def test_segmentation_image_is_float32_and_close_to_float64() -> None:
    imager = path.DirectImager(1.0, 296.15, 0.3, 0.2, 296.15, 296.15, 0.99)
    offset, scale = imager.coefficients(CAL)
    counts = np.array([[9300, 12000], [16000, 1]], dtype=np.uint16)
    img = path.segmentation_image(counts, offset, scale, CAL)
    assert img.dtype == np.float32
    with np.errstate(invalid="ignore"):
        ref = planck.temperature((counts.astype(float) - offset) / scale, CAL)
    assert np.allclose(img[:, :][np.isfinite(ref)], ref[np.isfinite(ref)], rtol=1e-5)
    assert np.isnan(img[1, 1])  # below the Planck model's domain


def _extraction_rows() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(300.0, 760.0, 2000))
    eps = 0.9 + 0.04 * (t - 300.0) / 460.0 + rng.normal(0, 0.002, t.size)
    return t, eps


def test_lookup_bins_follow_production_rule() -> None:
    t, eps = _extraction_rows()
    curve, keep = emissivity.build_curve(t, eps, floor_k=350.15)
    assert not keep[t <= 350.15].any()
    kept = t[keep]
    edges = np.arange(kept.min(), kept.max() + 5.0, 5.0)
    # Rows at or above the last edge are in no bin.
    in_bins = sum(len(r) for r in curve.bin_rows)
    assert in_bins == int((kept < edges[-1]).sum())
    assert np.all(np.diff(curve.t_k) > 0)
    first = curve.bin_rows[0]
    assert curve.eps[0] == np.median(eps[keep][first])
    assert curve.at(curve.t_k[3]) == curve.eps[3]
    assert curve.at(10_000.0) == curve.eps[-1]
    assert curve.outside(np.array([300.0, 500.0, 900.0])).tolist() == [True, False, True]


def test_reextraction_reproduces_itself() -> None:
    rows = INS.paint_rows
    ex = emissivity.Extraction(
        t_tc_k=rows.t_tc_k,
        s_tot=rows.s_tot,
        eps=rows.eps,
        eps_1sigma=rows.eps_1sigma,
        t_amb_eff_k=rows.t_amb_eff_k,
        t_atm_k=rows.t_atm_k,
        t_mirror_k=rows.t_mirror_k,
        floor_k=350.15,
        rh_percent=INS.emissivity.rh_percent,
        distance_m=INS.emissivity.distance_m,
        response=CAL,
        rho=RHO,
    )
    assert len(ex.curve.t_k) == 78
    assert np.all(ex.shared_shift(CAL, RHO, ex.tau_nom) == 0.0)
    # Production's gate 2b: the nominal re-extraction is within 0.004 of the lookup.
    again = ex.curve.bin_values(ex.reextract(CAL, RHO, ex.tau_nom))
    assert np.max(np.abs(again - ex.curve.eps)) <= 0.004
    moved = ex.shared_shift(CAL, RHO + 0.002, ex.tau_nom)
    assert np.all(moved < 0)


@dataclass(frozen=True)
class Scene:
    tau: float
    t_true: NDArray[np.float64]
    curve_t: NDArray[np.float64]
    curve_e: NDArray[np.float64]
    s_atm: float
    s_mirr: float
    s_amb: NDArray[np.float64]
    t_amb: NDArray[np.float64]
    s_tot: NDArray[np.float64]


def _scene() -> Scene:
    tau = atmosphere.mirror_segment_transmission(0.3, 22.0, 300.0, CAL)
    t_true = np.array([350.0, 450.0, 600.0, 720.0])
    curve_t = np.array([340.0, 500.0, 760.0])
    curve_e = np.array([0.90, 0.92, 0.94])
    eps_true = np.interp(t_true, curve_t, curve_e)
    s_atm, s_mirr = float(planck.signal(300.0, CAL)), float(planck.signal(300.0, CAL))
    t_amb = np.full(t_true.shape, 295.0)
    s_amb = np.asarray(planck.signal(t_amb, CAL), dtype=np.float64)
    s_tot = path.mirror_total_signal(
        s_atm, s_mirr, s_amb, planck.signal(t_true, CAL), RHO, eps_true, tau
    )
    return Scene(tau, t_true, curve_t, curve_e, s_atm, s_mirr, s_amb, t_amb, s_tot)


def test_solve_each_finds_the_fixed_point() -> None:
    sc = _scene()
    t, eps = solve.solve_each(
        sc.s_tot, sc.s_atm, sc.s_mirr, sc.s_amb, RHO, sc.tau, CAL, sc.curve_t, sc.curve_e
    )
    assert np.allclose(t, sc.t_true, atol=0.5)
    # Each frame stopped on its own: a scalar loop gives the same numbers.
    for i in range(len(t)):
        ti, ei = solve.solve_each(
            sc.s_tot[i : i + 1],
            sc.s_atm,
            sc.s_mirr,
            sc.s_amb[i : i + 1],
            RHO,
            sc.tau,
            CAL,
            sc.curve_t,
            sc.curve_e,
        )
        assert ti[0] == t[i] and ei[0] == eps[i]


def test_solve_together_with_and_without_background() -> None:
    sc = _scene()
    t, eps = solve.solve_together(
        sc.s_tot, sc.t_amb, CAL, RHO, sc.tau, sc.curve_t, sc.curve_e, 300.0, 300.0
    )
    assert np.allclose(t, sc.t_true, atol=1e-4)
    assert np.allclose(eps, np.interp(t, sc.curve_t, sc.curve_e), atol=1e-6)
    hot = background.ConstantBackground(400.0, 4)
    t_hot, _ = solve.solve_together(
        sc.s_tot,
        sc.t_amb,
        CAL,
        RHO,
        sc.tau,
        sc.curve_t,
        sc.curve_e,
        300.0,
        300.0,
        background=lambda ts: hot(ts, ts, CAL, 300.0),
    )
    # A hotter background reflects more, so the sample reads cooler.
    assert np.all(t_hot < t)


def test_fraction_table_background() -> None:
    ft = INS.rig.fraction_table
    bg = background.FractionTableBackground(
        ft.t_sample_c, ft.insulation, ft.sample_holder, ft.view_factors, 3
    )
    t_wall = np.full(3, 295.0)
    flat = bg(t_wall.copy(), t_wall, CAL, 295.0)
    assert np.allclose(flat, 295.0, atol=1e-9)  # everything at one temperature
    hot = bg(np.array([400.0, 600.0, 800.0]), t_wall, CAL, 295.0)
    assert np.all(hot > 295.0) and np.all(np.diff(hot) > 0)
    assert bg.covered.all()


def test_band_table_background_uses_fallback_outside_coverage() -> None:
    table = background.BandTable(
        t_s=np.array([0.0, 10.0]),
        t_band_k=np.array([[300.0, 400.0], [300.0, 400.0]]),
        weights=np.array([0.5, 0.5]),
        band_names=("bore_0", "cooledwall_0"),
        camera=np.array([True, False]),
        tube=np.array([False, True]),
        t_wall_nominal_k=np.array([295.0, 295.0]),
        covered=np.array([True, True]),
    )
    fallback = background.ConstantBackground(250.0, 3)
    t_s = np.array([-5.0, 5.0, 20.0])
    bg = background.BandTableBackground(table, t_s, fallback)
    assert bg.covered.tolist() == [False, True, False]
    wall = np.full(3, 295.0)
    out = bg(np.full(3, 500.0), wall, CAL, 295.0)
    assert out[0] == 250.0 and out[2] == 250.0
    s_mid = 0.5 * planck.signal(300.0, CAL) + 0.5 * planck.signal(400.0, CAL)
    assert out[1] == pytest.approx(float(planck.temperature(s_mid, CAL)))
    shifted = bg(np.full(3, 500.0), wall + 5.0, CAL, 295.0, d_band_k=10.0)
    s_shift = 0.5 * planck.signal(310.0, CAL) + 0.5 * planck.signal(405.0, CAL)
    assert shifted[1] == pytest.approx(float(planck.temperature(s_shift, CAL)))
    assert table.group_view()["bore"] == 0.5
