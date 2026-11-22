"""The correlated-noise correction of the analytic mass band."""

from __future__ import annotations

import numpy as np
import pytest

from capa_analyze.methods.mass import noise
from capa_analyze.methods.mass.smooth import SMOOTHERS, PsplineSettings, epoch_axis

FS = 50.0


def _ar1(n: int, rho: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, 1.0, n)
    out = np.empty(n)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = rho * out[i - 1] + e[i]
    return out


def test_white_noise_needs_no_correction() -> None:
    r = np.random.default_rng(1).normal(0.0, 0.01, 200_000)
    t = np.arange(r.size) / FS
    f = noise.factors(r, t, segments=70)
    assert f.psd_ratio == pytest.approx(1.0, abs=0.1)
    assert f.batch_ratio == pytest.approx(1.0, abs=0.2)
    assert abs(f.lag1) < 0.01
    assert f.variance_factor("psd_band") >= 1.0
    assert f.variance_factor("none") == 1.0


def test_ar1_noise_is_measured() -> None:
    rho = 0.65
    r = _ar1(400_000, rho)
    t = np.arange(r.size) / FS
    f = noise.factors(r, t, segments=70)
    expected = (1 + rho) / (1 - rho)  # long-run variance ratio of AR(1)
    assert f.psd_ratio == pytest.approx(expected, rel=0.1)
    assert f.batch_ratio == pytest.approx(expected, rel=0.15)
    assert f.lag1 == pytest.approx(rho, abs=0.01)
    assert f.variance_factor("psd_band") == f.psd_ratio
    assert f.variance_factor("batch_means") == f.batch_ratio


def test_band_starts_at_the_knot_spacing() -> None:
    t = np.arange(0, 1000.0, 1 / FS)
    f = noise.factors(np.random.default_rng(2).normal(size=t.size), t, segments=70)
    assert f.band_hz[0] == pytest.approx(0.07, rel=1e-4) and f.band_hz[1] == 0.1


def test_analytic_fit_widens_its_covariance() -> None:
    t_s = np.arange(0.0, 600.0, 1 / FS)
    t_us = (1_700_000_000_000_000 + np.rint(t_s * 1e6)).astype(np.int64)
    truth = 20.0 - 8.0 * (1 - np.exp(-t_s / 120.0))
    g = truth + 0.002 * _ar1(t_s.size, 0.65, seed=3)
    fit = SMOOTHERS["pspline_analytic"]
    plain = fit.fit(t_us, g, epoch_axis(), PsplineSettings(segments=20, noise="none"))
    corrected = fit.fit(t_us, g, epoch_axis(), PsplineSettings(segments=20))
    d = corrected.diagnostics
    assert d["noise_correction"] == "psd_band" and d["noise_variance_factor"] > 2.0
    assert plain.cov is not None and corrected.cov is not None
    assert np.allclose(corrected.cov, plain.cov * d["noise_variance_factor"])
    assert np.array_equal(corrected.coef, plain.coef)
    assert d["noise_se_factor"] == pytest.approx(np.sqrt(d["noise_variance_factor"]))
