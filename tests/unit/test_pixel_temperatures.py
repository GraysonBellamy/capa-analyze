"""Native pixels, the compact kelvin code and the mean pixel temperature at every frame."""

from __future__ import annotations

import numpy as np

from capa_analyze.methods.stats.cube import block_mask, block_mean, decode, encode
from capa_analyze.pipeline.ir import mean_pixel_series


def test_block_mask_keeps_blocks_half_inside() -> None:
    mask = np.zeros((4, 6), dtype=bool)
    mask[0, 0] = True  # a quarter of block (0, 0)
    mask[0:2, 2] = True  # half of block (0, 1)
    mask[2:4, 4:6] = True  # all of block (1, 2)
    assert block_mask(mask, 2).tolist() == [[False, True, False], [False, False, True]]


def test_block_mean_and_code() -> None:
    stack = np.arange(2 * 4 * 4, dtype=np.uint16).reshape(2, 4, 4)
    means = block_mean(stack, 2)
    assert means.shape == (2, 2, 2) and means[0, 0, 0] == np.mean([0, 1, 4, 5])
    k = np.array([[350.0, np.nan], [199.0, 1700.0]])
    back = decode(encode(k))
    assert back[0, 0] == np.float32(350.0) and np.isnan(back[0, 1])
    assert back[1, 0] == np.float32(200.02) and back[1, 1] < 1700.0


def test_mean_pixel_series_is_exact_at_the_pixel_frames() -> None:
    """The difference to the signal's temperature is interpolated, not the steep curve."""
    frame = np.arange(100, dtype=np.int64)
    ts = frame / 30.0 - 0.5
    t_signal = 300.0 + 380.0 * (1 - np.exp(-np.clip(ts, 0, None) / 6.0))
    pick = frame[::15]
    offset = -0.4 - 0.01 * ts[pick]  # a slowly changing unevenness
    pixel = t_signal[pick] + offset
    out = mean_pixel_series(frame, ts, t_signal, pick, pixel)
    assert np.allclose(out[pick], pixel)
    # Between the pixel frames it follows the full-rate rise, offset by the difference.
    assert np.allclose(out - t_signal, np.interp(ts, ts[pick], offset))
    # Without the signal's temperature the 2 Hz values are interpolated within their span.
    alone = mean_pixel_series(frame, ts, np.full(ts.shape, np.nan), pick, pixel)
    assert np.allclose(alone[pick], pixel)
    assert np.isnan(alone[pick[-1] + 1 :]).all()
