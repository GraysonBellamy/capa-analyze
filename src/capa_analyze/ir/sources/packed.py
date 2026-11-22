"""Frames of a packed IR file (``ir_cam0.irpack.h5``).

The packed file keeps the original's layout (record offsets, counters, frame
size, trailing bytes), so the frame index, the clock join and the profile
probe are exactly those of :class:`~capa_analyze.ir.sources.CsqRawSource` on
the original. Counts are decoded a chunk of 32 frames at a time and the last
chunk is kept, so reading frames in order decodes each chunk once.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from capa_analyze.core.frames import FrameIndex
from capa_analyze.core.quality import QaItem
from capa_analyze.ir import fff, profile
from capa_analyze.ir.index import PhysicalLayout, join_clock
from capa_analyze.ir.pack import PackedFile


class PackedSource:
    """Frames of a packed IR file. Use :meth:`open`; close it when done."""

    def __init__(
        self,
        packed: PackedFile,
        layout: PhysicalLayout,
        index: FrameIndex,
        header: fff.CameraHeader | None,
        capabilities: frozenset[str],
        qa: tuple[QaItem, ...],
    ) -> None:
        self.path = packed.path
        self.packed = packed
        self.layout = layout
        self.index = index
        self.header = header
        self.capabilities = capabilities
        self.qa = qa
        self.shape = (layout.height, layout.width)

    @classmethod
    def open(
        cls,
        path: Path,
        clock: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None,
        *,
        sidecar: Mapping[str, Any] | None = None,
        camera: str = "camera",
    ) -> PackedSource:
        """Open a packed file.

        Args:
            path: The packed file.
            clock: ``(frame_idx, t_ns)`` of the frame clock rows, or None.
            sidecar: The adapter's metadata sidecar of the original.
            camera: Camera name for messages.

        Raises:
            FileNotFoundError: The file does not exist.
            IrFormatError: It is not a packed IR file this version reads.
        """
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        packed = PackedFile(Path(path))
        try:
            layout = packed.layout()
            frame_idx, t_ns = clock if clock is not None else (None, None)
            index, qa = join_clock(layout, frame_idx, t_ns, camera)
            header = packed.camera_header(0)
            capabilities, profile_qa = profile.probe(
                profile.Observed(
                    header=header,
                    width=layout.width,
                    height=layout.height,
                    creator=layout.creator,
                    record_version=layout.version,
                    raw_subtype=layout.raw_subtype,
                    sidecar=sidecar,
                ),
                camera,
            )
        except BaseException:
            packed.close()
            raise
        return cls(packed, layout, index, header, capabilities, qa + profile_qa)

    def counts(self, frame: int) -> NDArray[np.uint16]:
        """Raw counts of one physical frame, ``(height, width)``, a fresh array."""
        if not 0 <= frame < self.index.n_physical:
            raise IndexError(f"frame {frame} is outside 0..{self.index.n_physical - 1}")
        return self.packed.counts(frame)

    def camera_header(self, frame: int) -> fff.CameraHeader | None:
        """The camera-info block of one frame (frame time, constants), or None."""
        if not 0 <= frame < self.index.n_physical:
            raise IndexError(f"frame {frame} is outside 0..{self.index.n_physical - 1}")
        return self.packed.camera_header(frame)

    def blocks(
        self, frames: Sequence[int] | NDArray[np.int64], size: int = 64
    ) -> Iterator[NDArray[np.uint16]]:
        """Counts of ``frames`` in order, in stacks of up to ``size`` frames."""
        wanted = [int(f) for f in frames]
        n = self.index.n_physical
        per_chunk = self.packed.chunk_frames
        for k in range(0, len(wanted), size):
            chunk = wanted[k : k + size]
            out = np.empty((len(chunk), *self.shape), dtype=np.uint16)
            for j, frame in enumerate(chunk):
                if not 0 <= frame < n:
                    raise IndexError(f"frame {frame} is outside 0..{n - 1}")
                c, i = divmod(frame, per_chunk)
                out[j] = self.packed.chunk(c)[i]
            yield out

    def close(self) -> None:
        """Close the packed file."""
        self.packed.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


__all__ = ["PackedSource"]
