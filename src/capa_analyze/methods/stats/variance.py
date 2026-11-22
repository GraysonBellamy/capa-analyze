"""Per-pixel statistics over a stack of frames, accumulated frame by frame.

The variance image is what the ellipse ROI detector reads. Production built it
with Welford's update in float32, one frame at a time over every timed frame
(capa-tools ``compute_frame_variance``); :class:`Welford32` repeats exactly
those operations, so the image and the region found from it are the same.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class Welford32:
    """Running mean and variance of frames, in float32.

    Args:
        shape: ``(height, width)`` of a frame.
    """

    def __init__(self, shape: tuple[int, int]) -> None:
        self.mean = np.zeros(shape, dtype=np.float32)
        self._ssd = np.zeros(shape, dtype=np.float32)
        self.count = 0
        self.maximum = np.full(shape, -np.inf, dtype=np.float32)
        self.minimum = np.full(shape, np.inf, dtype=np.float32)
        self.argmax = np.zeros(shape, dtype=np.int64)

    def add(self, frame: NDArray[np.generic], index: int | None = None) -> None:
        """Add one frame (converted to float32).

        Args:
            frame: Counts, ``(height, width)``.
            index: Frame number recorded where this frame holds the maximum.
        """
        f = np.asarray(frame, dtype=np.float32)
        self.count += 1
        delta = f - self.mean
        self.mean += delta / self.count
        self._ssd += delta * (f - self.mean)
        higher = f > self.maximum
        self.maximum = np.where(higher, f, self.maximum)
        if index is not None:
            self.argmax = np.where(higher, index, self.argmax)
        self.minimum = np.minimum(self.minimum, f)

    def add_stack(self, frames: NDArray[np.generic], first: int | None = None) -> None:
        """Add frames ``(n, height, width)`` in order."""
        for i, frame in enumerate(frames):
            self.add(frame, None if first is None else first + i)

    @property
    def variance(self) -> NDArray[np.float32]:
        """Sample variance (``n − 1``), float32."""
        return np.asarray(self._ssd / max(self.count - 1, 1), dtype=np.float32)

    @property
    def range(self) -> NDArray[np.float32]:
        """Maximum minus minimum."""
        out: NDArray[np.float32] = self.maximum - self.minimum
        return out


__all__ = ["Welford32"]
