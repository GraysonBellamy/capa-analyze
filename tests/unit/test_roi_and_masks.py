"""Variance image, ROI detection, saturation and frame statistics on synthetic frames."""

from __future__ import annotations

import numpy as np
import pytest

from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.core.quality import RETIRED_CODES, QaCode
from capa_analyze.methods.masks import saturation
from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.roi import detect
from capa_analyze.methods.roi.ellipse import ellipse_mask
from capa_analyze.methods.stats.frame_counts import masked_stats
from capa_analyze.methods.stats.frame_pass import PassContext, frame_stats
from capa_analyze.methods.stats.variance import Welford32

SHAPE = (120, 160)
DISC = EllipseRoi(cx=80.0, cy=60.0, a=30.0, b=26.0, theta_rad=0.3)
HOT = EllipseRoi(cx=80.0, cy=60.0, a=38.0, b=33.0, theta_rad=0.3)
"""The heated disc, larger than the ROI as on the rig."""
RESPONSE = {
    "R1": 15296.010882291286,
    "R2": 0.095100037753582,
    "B": 1368.1406427132247,
    "F": 1.25,
    "O": -7694.258092017971,
    "alpha1": 0.00656899996101856,
    "alpha2": 0.0126200001686811,
    "beta1": -0.00227600010111928,
    "beta2": -0.00667000003159046,
    "X": 1.89999997615814,
}


def _variance_image() -> np.ndarray:
    rng = np.random.default_rng(2)
    var = rng.uniform(0.0, 1.0, SHAPE)
    var[ellipse_mask(SHAPE, DISC)] += 400.0
    return var


def test_welford_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    frames = rng.normal(500.0, 3.0, (50, 8, 9)).astype(np.float32)
    w = Welford32((8, 9))
    w.add_stack(frames, first=10)
    assert w.count == 50
    assert w.variance.dtype == np.float32
    assert np.allclose(w.variance, frames.var(axis=0, ddof=1), rtol=1e-4)
    assert np.allclose(w.mean, frames.mean(axis=0), rtol=1e-6)
    assert np.array_equal(w.maximum, frames.max(axis=0))
    assert np.array_equal(w.argmax, frames.argmax(axis=0) + 10)
    assert np.array_equal(w.range, frames.max(axis=0) - frames.min(axis=0))


def test_boundary_points_follow_the_double_loop() -> None:
    region = ellipse_mask(SHAPE, DISC)
    expected = [
        (j, i)
        for i in range(1, SHAPE[0] - 1)
        for j in range(1, SHAPE[1] - 1)
        if region[i, j]
        and (
            not region[i - 1, j]
            or not region[i + 1, j]
            or not region[i, j - 1]
            or not region[i, j + 1]
        )
    ]
    assert detect.boundary_points(region).tolist() == [list(map(float, p)) for p in expected]


def test_detector_finds_the_disc() -> None:
    found = detect.detect(_variance_image())
    assert found.method == "ellipse_variance"
    roi = found.roi
    assert roi.cx == pytest.approx(DISC.cx, abs=0.5)
    assert roi.cy == pytest.approx(DISC.cy, abs=0.5)
    # The largest ellipse inside the edge ring, shrunk by 0.95.
    ratio = (roi.a * roi.b) / (DISC.a * DISC.b * 0.95**2)
    assert 0.75 < ratio < 1.0


def test_detector_falls_back_to_the_blob() -> None:
    var = np.zeros(SHAPE)
    var[5:25, 5:25] = 100.0  # a small blob away from the centre
    var[60, :] = 50.0  # an edge line through the centre row
    found = detect.detect(var, detect.RoiSettings(min_pixels=5000))
    assert found.method == "blob_fallback"
    assert found.reason
    assert found.roi.a == found.roi.b


def _temperature_disc() -> np.ndarray:
    t = np.full(SHAPE, 300.0, dtype=np.float32)
    t[ellipse_mask(SHAPE, HOT)] = 600.0
    return t


def test_saturation() -> None:
    c = np.array([0, 5, 100, 65535], dtype=np.uint16)
    assert saturation.saturated(c, 5, 65535).tolist() == [True, True, False, True]


def test_float32_stats_are_production_arithmetic() -> None:
    rng = np.random.default_rng(3)
    frame = rng.integers(9000, 12000, SHAPE).astype(np.float32)
    mask = ellipse_mask(SHAPE, DISC)
    m, s, n = masked_stats(frame, mask)
    assert m == float(np.mean(frame[mask])) and s == float(np.std(frame[mask]))
    assert n == int(mask.sum())
    assert np.isnan(masked_stats(frame, np.zeros(SHAPE, bool))[0])


def test_frame_stats_on_a_stack() -> None:
    """Every pixel of the region counts; saturated pixels are counted, not removed."""
    roi = ellipse_mask(SHAPE, DISC)
    t = _temperature_disc().astype(np.float64)
    frame = np.rint(planck.signal(t, RESPONSE)).astype(np.uint16)
    hot = frame.copy()
    hot[roi & (np.arange(SHAPE[1]) > 95)] = 65535
    stack = np.stack([frame, hot])
    out = frame_stats(stack, PassContext(roi, raw_limits=(0, 65535)))
    assert set(out) == {"mean_roi", "sd_roi", "saturated"}
    for i in range(2):
        expected = masked_stats(stack[i].astype(np.float32), roi)
        assert (out["mean_roi"][i], out["sd_roi"][i]) == expected[:2]
    assert out["saturated"][0] == 0
    assert out["saturated"][1] == int((roi & (np.arange(SHAPE[1]) > 95)).sum())
    assert out["mean_roi"][1] > out["mean_roi"][0]


def test_retired_codes_are_not_reused() -> None:
    assert not set(RETIRED_CODES) & {c.value for c in QaCode}
