"""The interface every IR frame source implements.

Raw ``.csq``, the packed file, Atlas-compressed ``.csq`` and simulated
cameras each provide one class with this shape. Code above ``ir`` talks to the
interface only.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from types import TracebackType
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

from capa_analyze.core.frames import FrameIndex
from capa_analyze.core.quality import QaItem
from capa_analyze.ir.fff import CameraHeader


class FrameSource(Protocol):
    """Constant-time access to the counts of any physical frame.

    Attributes:
        shape: ``(height, width)`` of a frame.
        index: Physical frames and their clock rows.
        header: Constants and identity of the first frame, or None.
        capabilities: What the source can provide, such as ``"counts"`` and
            ``"factory_constants"``.
        qa: Findings made while opening.
    """

    shape: tuple[int, int]
    index: FrameIndex
    header: CameraHeader | None
    capabilities: frozenset[str]
    qa: tuple[QaItem, ...]

    def counts(self, frame: int) -> NDArray[np.uint16]:
        """Raw counts of one physical frame, ``(height, width)``."""
        ...

    def blocks(
        self, frames: Sequence[int] | NDArray[np.int64], size: int = 64
    ) -> Iterator[NDArray[np.uint16]]:
        """Counts of ``frames`` in order, in stacks of up to ``size`` frames."""
        ...

    def camera_header(self, frame: int) -> CameraHeader | None:
        """The camera-info block of one frame (frame time, constants), or None."""
        ...

    def close(self) -> None:
        """Release the file."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...
