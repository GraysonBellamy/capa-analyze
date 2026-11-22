"""NI 9214 corrections in the emf domain."""

from __future__ import annotations

import numpy as np
import pytest

from capa_analyze.methods.thermocouples import ni9214

SETTINGS = {
    "cold_junction_error_k": 0.42,
    "cold_junction_ref_c": 22.0,
    "high_speed_uv": 45.4,
    "apply_modes": ("high-speed",),
}


def test_reference_function_at_known_points() -> None:
    # NIST ITS-90 type K: 4.096 mV at 100 °C, 20.644 mV at 500 °C.
    assert float(ni9214.emf_mv("K", 100.0)) == pytest.approx(4.096, abs=5e-4)
    assert float(ni9214.emf_mv("K", 500.0)) == pytest.approx(20.644, abs=5e-4)
    assert float(ni9214.emf_mv("S", 0.0)) == 0.0
    assert ni9214.seebeck_uv("K", 22.0) == pytest.approx(40.4, abs=0.1)


def test_offsets_by_mode() -> None:
    hi_res = ni9214.total_offset_uv("K", "high-resolution", **SETTINGS)  # type: ignore[arg-type]
    hi_speed = ni9214.total_offset_uv("K", "high-speed", **SETTINGS)  # type: ignore[arg-type]
    # Production's inner-wall offset on the bundle runs.
    assert hi_res == 16.970583362918568
    assert hi_speed == pytest.approx(hi_res + 45.4)


def test_correction_lowers_readings_by_about_the_cold_junction_error() -> None:
    t = np.array([295.0, 400.0, 700.0])
    out = ni9214.correct(t, "K", "high-resolution", **SETTINGS)  # type: ignore[arg-type]
    assert np.all(out < t)
    assert np.allclose(t - out, 0.42 * 40.4 / np.array([40.4, 42.0, 42.5]), atol=0.03)


def test_out_of_range_values_pass_unchanged() -> None:
    t = np.array([np.nan, 200.0, 2000.0])
    out = ni9214.correct(t, "K", "high-speed", **SETTINGS)  # type: ignore[arg-type]
    assert np.isnan(out[0]) and out[1] == 200.0 and out[2] == 2000.0


def test_unknown_mode_and_missing_offset() -> None:
    with pytest.raises(ValueError, match="unknown"):
        ni9214.correct([300.0], "K", "turbo", **SETTINGS)  # type: ignore[arg-type]
    settings = dict(SETTINGS, high_speed_uv=None)
    with pytest.raises(ValueError, match="high-speed offset"):
        ni9214.correct([300.0], "K", "high-speed", **settings)  # type: ignore[arg-type]
