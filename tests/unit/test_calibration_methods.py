"""Blackbody fit and mirror reflectance on synthetic setpoints with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from capa_analyze.instrument import CameraEntry, Registry
from capa_analyze.methods.calibration import blackbody as bb
from capa_analyze.methods.calibration import mirror as mr
from capa_analyze.methods.radiometry import atmosphere, planck

FACTORY = Registry.builtin().get("E40_49033158/2026-10_blackbody").entry
assert isinstance(FACTORY, CameraEntry)
FAC = dict(FACTORY.factory)
TRUE = {**FAC, "R1": 15300.0, "B": 1370.0, "O": -7700.0}
EPS = 0.996


def _setpoints(response: dict[str, float], noise: float = 0.0, seed: int = 0) -> list[bb.Setpoint]:
    rng = np.random.default_rng(seed)
    out = []
    for t_c in (45.0, 75.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 640.0):
        t_atm = 293.7
        tau = atmosphere.transmission(0.515, atmosphere.absolute_humidity(35.0, t_atm), FAC)
        s_atm = float(planck.signal(t_atm, FAC))
        s = float(bb.predicted_signal(t_c + 273.15, response, tau, s_atm, EPS))
        out.append(
            bb.Setpoint(
                f"D_{t_c:g}C", t_c + 273.15, 0.18, s + rng.normal(0, noise), 3.0, tau, s_atm
            )
        )
    return out


def test_forward_and_inverse_agree() -> None:
    t = np.array([300.0, 500.0, 900.0])
    s = bb.predicted_signal(t, TRUE, 0.996, 9200.0, EPS)
    s_bb = bb.invert_signal(s, 0.996, 9200.0, EPS)
    np.testing.assert_allclose(planck.temperature(s_bb, TRUE), t, rtol=1e-12)


def test_the_fit_recovers_the_constants_and_chooses_three() -> None:
    fit = bb.fit(_setpoints(TRUE, noise=0.5), FAC, epsilon=EPS, sigma_epsilon=0.003)
    assert fit.recommended == "3p" and fit.f_test["f_p_value"] < 0.05
    for key in ("R1", "B", "O"):
        assert fit.best.response[key] == pytest.approx(TRUE[key], rel=2e-3)
    assert fit.best.rms_kelvin < 0.05 and fit.models["2p"].rms_kelvin > fit.best.rms_kelvin
    assert fit.best.covariance.shape == (3, 3) and np.all(fit.best.sigma > 0)
    assert fit.best.response["R2"] == FAC["R2"] and fit.best.response["X"] == FAC["X"]
    for sp in fit.setpoints:
        assert abs(fit.residual_kelvin(sp)) < 0.1


def test_two_parameters_when_b_does_not_move() -> None:
    two = {**FAC, "R1": 15500.0, "O": -7750.0}
    fit = bb.fit(_setpoints(two, noise=3.0, seed=4), FAC, epsilon=EPS, sigma_epsilon=0.003)
    assert fit.recommended == "2p"
    assert fit.best.params == ("R1", "O")


def test_model_choice_falls_back_to_rms() -> None:
    fit = bb.fit(_setpoints(TRUE, noise=0.5), FAC, epsilon=EPS, sigma_epsilon=0.003)
    assert bb.select_model(fit.models, {"f_p_value": float("nan")}) == "3p"


def test_reference_correction_is_a_fixed_emf() -> None:
    assert bb.reference_correction_c(22.0, 0.45, 22.0) == pytest.approx(0.45)
    hot = float(bb.reference_correction_c(600.0, 0.45, 22.0))
    assert 0.2 < hot < 0.3  # the Seebeck coefficient roughly doubles
    assert float(bb.type_s_seebeck_uv_per_c(0.0)) == pytest.approx(5.40313, rel=1e-5)


def test_image_size_factor_recovers_a_planted_loss() -> None:
    near, far = _setpoints(TRUE)[7], _setpoints(TRUE)[7]
    loss = 0.0006
    far = bb.Setpoint("far", far.temperature_k + 0.1, 0.18, 0.0, 3.0, far.tau, far.s_atm)
    s_far = float(bb.predicted_signal(far.temperature_k, TRUE, far.tau, far.s_atm, EPS))
    s_far -= loss * (near.signal - near.s_atm)
    far = bb.Setpoint("far", far.temperature_k, 0.18, s_far, 3.0, far.tau, far.s_atm)
    assert bb.image_size_factor(near, far, TRUE, EPS) == pytest.approx(loss, rel=1e-6)


def _mirror_pair(rho: float, t_c: float) -> tuple[mr.PairRun, mr.PairRun]:
    t_atm = 293.9
    h = atmosphere.absolute_humidity(27.0, t_atm)
    s_atm = float(planck.signal(t_atm, FAC))
    tau_d = atmosphere.transmission(0.515, h, FAC)
    tau_h = atmosphere.transmission(0.516 / 2, h, FAC)
    s_bb = float(planck.signal(t_c + 273.15, TRUE))
    s_d = float(bb.predicted_signal(t_c + 273.15, TRUE, tau_d, s_atm, EPS))
    s_m = s_atm + tau_h**2 * rho * EPS * (s_bb - s_atm)
    direct = mr.PairRun(
        bb.Setpoint("D", t_c + 273.15, 0.18, s_d, 3.0, tau_d, s_atm), 2.0, 0.03, tau_d
    )
    mirror = mr.PairRun(
        bb.Setpoint("M", t_c + 273.15, 0.18, s_m, 3.0, 0.99, s_atm), 2.0, 0.03, tau_h
    )
    return mirror, direct


def test_mirror_pairs_recover_a_known_reflectance() -> None:
    pairs = []
    for t_c in (45.0, 300.0, 600.0):
        m, d = _mirror_pair(0.978, t_c)
        p = mr.pair_reflectance(m, d, TRUE, EPS, setpoint_c=t_c, aoi_deg=51.0)
        assert p.rho_pair == pytest.approx(0.978, rel=1e-9)
        assert p.rho_model == pytest.approx(0.978, rel=1e-9)
        assert p.sigma_rho > 0
        pairs.append(p)
    r = mr.reflectance(pairs)
    assert r.rho == pytest.approx(0.978, rel=1e-9) and len(r.pairs) == 3
    assert r.sigma_rho == pytest.approx(0.978 * mr.CAMERA_DAY_TO_DAY, rel=0.5)
    with pytest.raises(ValueError, match="300"):
        mr.reflectance(pairs[:1])
