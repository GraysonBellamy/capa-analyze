"""Mass methods on synthetic arrays: exposure, tare, record, smoothing, mass loss rate."""

from __future__ import annotations

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.methods.mass import exposure as ex
from capa_analyze.methods.mass import mlr as ml
from capa_analyze.methods.mass import record as rc
from capa_analyze.methods.mass import tare as tr
from capa_analyze.methods.mass.smooth import (
    SMOOTHERS,
    FittedSpline,
    PsplineSettings,
    epoch_axis,
    evaluate,
    exposure_axis,
)
from capa_analyze.testing import (
    CONTACT_S,
    MASS_START_G,
    balance_g,
    loss_rate_g_per_s,
    make_bundle,
    outer_wall_c,
)

S = ex.ExposureSettings()
US = 1_000_000


def _times(rate: float, end_s: float = 60.0) -> np.ndarray:
    return np.rint(np.arange(0.05, end_s, 1.0 / rate) * US).astype(np.int64)


class TestExposure:
    def test_contact_window_and_removal_cross_check(self) -> None:
        t = _times(3.0)
        on, off = CONTACT_S
        volts = np.where((t / US >= on) & (t / US <= off), 4.98, 0.0)
        w = ex.from_contact(t, volts, S, wall_t_us=t, wall_temperature=outer_wall_c(t / US))
        assert w is not None and w.source == "contact_switch"
        first = int(np.flatnonzero(volts > 0.01)[0])
        last = int(np.flatnonzero(volts > 0.01)[-1])
        assert w.on_us == t[first] and w.switch_off_us == t[last] == w.off_us
        assert w.start_us == w.on_us + 200_000
        assert w.end_us == w.off_us - 1_000_000
        assert w.removal_us is not None
        assert 0 <= (w.removal_us - w.switch_off_us) / US < 1.5
        assert not w.trimmed_to_removal

    def test_stuck_switch_is_trimmed_to_the_wall_removal(self) -> None:
        t = _times(3.0)
        volts = np.where(t / US >= CONTACT_S[0], 4.98, 0.0)  # never opens
        w = ex.from_contact(t, volts, S, wall_t_us=t, wall_temperature=outer_wall_c(t / US))
        assert w is not None and w.trimmed_to_removal
        assert w.removal_us == w.off_us < w.switch_off_us  # type: ignore[operator]
        assert abs(w.off_us / US - CONTACT_S[1]) < 1.5

    def test_longest_closure_wins_and_ties_go_early(self) -> None:
        volts = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0], dtype=float)
        assert ex.longest_closure(volts, 0.5) == (4, 6)
        assert ex.longest_closure(np.zeros(5), 0.5) is None

    def test_dead_switch_falls_back_to_the_wall(self) -> None:
        t = _times(3.0)
        assert ex.from_contact(t, np.zeros(t.size), S) is None
        w = ex.from_wall(t, outer_wall_c(t / US), S)
        assert w is not None and w.source == "wall_temperature"
        assert abs(w.on_us / US - CONTACT_S[0]) < 0.34  # within one 3 Hz sample
        assert 0 <= w.off_us / US - CONTACT_S[1] < 1.5
        assert w.start_us == w.on_us + 200_000 and w.end_us == w.off_us - 1_000_000

    def test_flat_wall_has_no_rate_at_its_ends(self) -> None:
        t = _times(3.0)
        rate = ex.wall_rate(t, np.full(t.size, 294.0), 10)
        assert np.allclose(rate, 0.0, atol=1e-9)
        assert ex.from_wall(t, np.full(t.size, 294.0), S) is None

    def test_first_sustained_and_min_samples(self) -> None:
        mask = np.array([1, 1, 0, 1, 1, 1, 0], dtype=bool)
        assert ex.first_sustained(mask, 3) == 3
        assert ex.first_sustained(mask, 4) is None
        assert ex.min_samples(_times(3.0), 1.0) == 3

    def test_manual_and_first_inside(self) -> None:
        with pytest.raises(ValueError, match="after its start"):
            ex.manual(10, 10)
        w = ex.manual(100, 400)
        t = np.array([50, 100, 150, 400], dtype=np.int64)
        assert ex.first_inside(t, w) == 2
        assert ex.first_inside(np.array([100, 400], dtype=np.int64), w) is None


class TestTare:
    def test_baseline_window_then_pre_contact_fallback(self) -> None:
        t = np.arange(0.05, 60, 0.02)
        g = balance_g(t)
        found = tr.tare(t, g, CONTACT_S[0], (5.0, 15.0), tr.TareSettings())
        assert found is not None and found.source == "window:baseline"
        assert found.value_g == pytest.approx(MASS_START_G) and found.samples in (500, 501)
        assert found.pre_contact_g == pytest.approx(MASS_START_G)
        small = tr.tare(t, g, CONTACT_S[0], (5.0, 6.0), tr.TareSettings())
        assert small is not None and small.source == "pre_contact" and small.samples > 100
        none = tr.tare(t, g, CONTACT_S[0], None, tr.TareSettings())
        assert none is not None and none.source == "pre_contact"
        assert tr.tare(t[t > 20], g[t > 20], CONTACT_S[0], None, tr.TareSettings()) is None

    def test_heater_steps_are_measured_not_removed(self) -> None:
        t = np.arange(0.05, 90, 0.02)
        on, off = CONTACT_S
        g = balance_g(t)
        steps = tr.heater_steps(t, g, on, off, MASS_START_G)
        sel_on = (t >= on + 5) & (t <= on + 15)
        assert steps.on_g == pytest.approx(g[sel_on].mean() - MASS_START_G)
        assert steps.off_g is not None and steps.off_g < 0
        assert tr.heater_steps(t[:10], g[:10], on, off, None).on_g is None

    def test_reference_shift(self) -> None:
        shifted = tr.reference_shift(np.array([124.4, 120.0]), 124.4, 17.5)
        assert shifted.tolist() == pytest.approx([17.5, 13.1])


def test_exposure_samples_are_strict_and_one_per_microsecond() -> None:
    t = np.array([10, 20, 20, 30, 40], dtype=np.int64)
    g = np.array([1.0, 2.0, 4.0, 5.0, 6.0])
    tu, gu = rc.exposure_samples(t, g, 10, 40)
    assert tu.tolist() == [20, 30] and gu.tolist() == [3.0, 5.0]
    assert rc.microseconds(np.array([1999, 2000], dtype=np.int64)).tolist() == [1, 2]


@pytest.fixture(scope="module")
def record(tmp_path_factory: pytest.TempPathFactory) -> tuple[np.ndarray, np.ndarray]:
    path = make_bundle(tmp_path_factory.mktemp("noisy"), mass_noise_g=0.002)
    run = Run.open(path)
    mass = run.role("mass")
    t_us = mass.t_ns // 1000
    keep = (t_us > 17_000_000) & (t_us < 45_000_000)
    return t_us[keep], mass.values[keep] - (MASS_START_G - 17.5)


class TestSmoothing:
    def test_analytic_fit_recovers_the_loss_rate(
        self, record: tuple[np.ndarray, np.ndarray]
    ) -> None:
        t_us, g = record
        axis = exposure_axis(int(t_us[0]))
        spline = SMOOTHERS["pspline_analytic"].fit(t_us, g, axis, PsplineSettings())
        area = ml.specimen_area_m2(70.0)
        result = ml.mass_and_rate(spline, t_us, area)
        inside = slice(100, -100)
        truth = loss_rate_g_per_s(t_us / US) * 1e-3 / area
        assert np.allclose(result.mlr[inside], truth[inside], rtol=0.03, atol=2e-5)
        assert np.all(result.mlr_upper >= result.mlr) and np.all(result.mlr_lower <= result.mlr)
        assert np.all(result.mlr_se > 0)
        assert spline.diagnostics["n_obs"] == t_us.size and spline.cov is not None

    def test_stored_spline_evaluates_the_same(self, record: tuple[np.ndarray, np.ndarray]) -> None:
        t_us, g = record
        spline = SMOOTHERS["pspline_analytic"].fit(t_us, g, epoch_axis(), PsplineSettings())
        again = FittedSpline.from_parts(spline.meta(), spline.arrays())
        for deriv in (0, 1):
            a = evaluate(spline, t_us, deriv=deriv)
            b = evaluate(again, t_us, deriv=deriv)
            assert np.array_equal(a.mean, b.mean) and np.array_equal(a.upper, b.upper)

    def test_axis_choice_does_not_change_the_rate(
        self, record: tuple[np.ndarray, np.ndarray]
    ) -> None:
        t_us, g = record
        area = ml.specimen_area_m2(70.0)
        rates = [
            ml.mass_and_rate(
                SMOOTHERS["pspline_analytic"].fit(t_us, g, axis, PsplineSettings()),
                t_us,
                area,
            ).mlr
            for axis in (epoch_axis(), exposure_axis(int(t_us[0])))
        ]
        assert np.allclose(rates[0], rates[1], rtol=1e-6, atol=1e-12)


class TestRateHelpers:
    def test_grid_and_interpolation(self) -> None:
        t_us = np.array([5_000_000, 5_500_000, 7_700_000], dtype=np.int64)
        t_s = ml.elapsed_s(t_us)
        assert t_s.tolist() == [0.0, 0.5, 2.7]
        grid = ml.whole_seconds(t_s[-1])
        assert grid.tolist() == [0.0, 1.0, 2.0]
        assert ml.to_grid(grid, t_s, np.array([0.0, 1.0, 5.4])).tolist() == pytest.approx(
            [0.0, 2.0, 4.0]
        )

    def test_closure_and_edge_flag(self) -> None:
        grid = np.arange(0.0, 11.0)
        area = 0.004
        mlr = np.full(grid.size, 0.001)  # kg/m2/s
        mass = 20.0 - mlr[0] * area * 1e3 * grid
        result = ml.closure(grid, mass, mlr, area)
        assert result.error_g == pytest.approx(0.0, abs=1e-12)
        assert ml.negative_at_edge(grid, mlr, 3.0) is None
        mlr[-2] = -1e-5
        assert ml.negative_at_edge(grid, mlr, 3.0) == (9.0, -1e-5)

    def test_area_and_finite_difference(self) -> None:
        assert ml.specimen_area_m2(70.0) == pytest.approx(np.pi * 0.035**2)
        t = np.arange(0.0, 100.0, 0.5)
        times, rates = ml.finite_difference_rate(t, 50.0 - 0.1 * t, 8.0)
        assert rates.size > 5 and np.allclose(rates, 0.1)
        assert times[0] == pytest.approx(7.75)  # mean midpoint of the first 8 s bin
