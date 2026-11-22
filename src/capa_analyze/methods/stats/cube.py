"""Decimated stacks of IR images: frame choice, block means and a compact kelvin code.

Production's video image cache (``capa_video_ir_cache.py``) and its bonded-region
scripts read the IR record at about 2 Hz, each frame block-averaged 2 × 2 (the
camera's native 160 × 120 from the displayed 320 × 240, which upsamples it).
These helpers are shared by the pixel-temperature product and the composite
video's cube. Pure arrays in, arrays out.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SCALE_K = 0.02
"""Kelvin per step of the compact code."""
OFFSET_K = 200.0
"""Kelvin of step 0 (step 0 itself means no value)."""


def encode(kelvin: NDArray[np.floating]) -> NDArray[np.uint16]:
    """Kelvin to steps of ``SCALE_K`` above ``OFFSET_K`` (NaN to 0, the rest clipped)."""
    steps = np.rint((np.asarray(kelvin, dtype=np.float64) - OFFSET_K) / SCALE_K)
    steps = np.where(np.isfinite(steps), np.clip(steps, 1, 65535), 0)
    return steps.astype(np.uint16)


def decode(steps: NDArray[np.uint16]) -> NDArray[np.float32]:
    """Steps back to kelvin, NaN where the step is 0."""
    s = np.asarray(steps)
    out = np.float32(OFFSET_K) + np.float32(SCALE_K) * s.astype(np.float32)
    out[s == 0] = np.nan
    return out


def block_mean(stack: NDArray[np.generic], block: int) -> NDArray[np.float64]:
    """Average ``block`` × ``block`` pixels of each frame of a stack ``(n, h, w)``."""
    n, h, w = stack.shape
    h2, w2 = h // block, w // block
    cut = np.asarray(stack)[:, : h2 * block, : w2 * block].astype(np.float64)
    return cut.reshape(n, h2, block, w2, block).mean(axis=(2, 4))


def block_mask(mask: NDArray[np.bool_], block: int) -> NDArray[np.bool_]:
    """The blocks of which at least half the pixels lie in ``mask``."""
    h, w = mask.shape
    h2, w2 = h // block, w // block
    cut = np.asarray(mask, dtype=np.float64)[: h2 * block, : w2 * block]
    share = cut.reshape(h2, block, w2, block).mean(axis=(1, 3))
    return np.asarray(share >= 0.5, dtype=np.bool_)


def choose_frames(
    frame: NDArray[np.int64], time_s: NDArray[np.float64], rate_hz: float
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """The frame at or before each ``1 / rate_hz`` step, without repeats, in time order."""
    order = np.argsort(time_s, kind="stable")
    t, f = time_s[order], frame[order]
    if t.size == 0:
        return f, t
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate_hz)
    pick = np.unique(np.searchsorted(t, grid, side="right") - 1)
    return f[pick], t[pick]


__all__ = [
    "OFFSET_K",
    "SCALE_K",
    "block_mask",
    "block_mean",
    "choose_frames",
    "decode",
    "encode",
]
