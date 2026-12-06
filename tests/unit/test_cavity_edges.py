"""The holder's outer edge on a warm-minus-cold image."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from capa_analyze.methods.cavity.edges import holder_circle


def test_a_blurred_step_comes_back_within_two_hundredths() -> None:
    cx, cy, radius = 151.3, 128.7, 95.62
    ss = 8
    ys, xs = np.mgrid[0 : 240 * ss, 0 : 320 * ss]
    rho = np.hypot((xs + 0.5) / ss - 0.5 - cx, (ys + 0.5) / ss - 0.5 - cy)
    sub = np.clip(0.5 + (radius - rho) * ss, 0.0, 1.0) * 5000.0
    img = gaussian_filter(sub, 1.05 * ss).reshape(240, ss, 320, ss).mean(axis=(1, 3))
    circle = holder_circle(img, (cx + 1.0, cy - 1.0), (84.0, 106.0))
    assert circle.radius == pytest.approx(radius, abs=0.02)
    assert circle.cx == pytest.approx(cx, abs=0.02)
    assert circle.cy == pytest.approx(cy, abs=0.02)
    assert circle.n > 90
