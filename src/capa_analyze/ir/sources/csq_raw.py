"""Uncompressed ``.csq`` files, memory-mapped.

Opening walks the record headers (or loads the cached walk), attaches the
frame clock and probes the recording profile. Reading a frame checks the
record it touches: magic, frame size, byte order and the camera counter the
index recorded for it.
"""

from __future__ import annotations

import mmap
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from capa_analyze.core.errors import IrFormatError
from capa_analyze.core.frames import FrameIndex
from capa_analyze.core.quality import QaItem
from capa_analyze.ir import fff, profile
from capa_analyze.ir.index import PhysicalLayout, WalkProgress, join_clock, read_record, walk_cached


class CsqRawSource:
    """Frames of an uncompressed FLIR ``.csq``.

    Use :meth:`open`. Close it when done, or use it as a context manager.
    """

    def __init__(
        self,
        path: Path,
        layout: PhysicalLayout,
        index: FrameIndex,
        header: fff.CameraHeader | None,
        capabilities: frozenset[str],
        qa: tuple[QaItem, ...],
    ) -> None:
        self.path = path
        self.layout = layout
        self.index = index
        self.header = header
        self.capabilities = capabilities
        self.qa = qa
        self.shape = (layout.height, layout.width)
        self._npix = layout.width * layout.height
        self._file = path.open("rb")
        try:
            self._map: mmap.mmap | None = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError):
            self._file.close()
            raise
        if len(self._map) != layout.file_size:
            self.close()
            raise IrFormatError(f"{path} changed size since its frame index was built")

    @classmethod
    def open(
        cls,
        path: Path,
        clock: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None,
        *,
        sidecar: Mapping[str, Any] | None = None,
        camera: str = "camera",
        cache_dir: Path | None = None,
        cache_key: str | None = None,
        progress: WalkProgress | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> CsqRawSource:
        """Open an uncompressed ``.csq``.

        Args:
            path: The file.
            clock: ``(frame_idx, t_ns)`` of the frame clock rows, or None.
            sidecar: The adapter's metadata sidecar (Atlas version, compression).
            camera: Camera name for messages.
            cache_dir: Folder for the cached frame index; never the bundle.
            cache_key: Key of the cache entry; by default path, size and time.
            progress: Called with bytes done and total while walking.
            cancelled: Polled while walking.

        Raises:
            FileNotFoundError: The file does not exist.
            IrFormatError: The file is not an uncompressed FFF sequence.
        """
        if not path.is_file():
            raise FileNotFoundError(path)
        layout = walk_cached(path, cache_dir, cache_key, progress, cancelled)
        frame_idx, t_ns = clock if clock is not None else (None, None)
        index, qa = join_clock(layout, frame_idx, t_ns, camera)
        with path.open("rb", buffering=0) as fh:
            first = read_record(fh, 0, layout.file_size)
            header = None
            if first.camera_info is not None:
                fh.seek(first.camera_info.offset)
                header = fff.parse_camera_info(fh.read(first.camera_info.length))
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
        return cls(path, layout, index, header, capabilities, qa + profile_qa)

    # Access

    def _mapped(self) -> mmap.mmap:
        if self._map is None:
            raise ValueError(f"{self.path.name} is closed")
        return self._map

    def _check(self, frame: int) -> int:
        """Check the record of ``frame`` and return its pixel offset."""
        if not 0 <= frame < self.index.n_physical:
            raise IndexError(f"frame {frame} is outside 0..{self.index.n_physical - 1}")
        mm = self._mapped()
        start = int(self.layout.record_offsets[frame])
        pix = int(self.layout.pixel_offsets[frame])
        if mm[start : start + 4] != fff.MAGIC:
            raise IrFormatError(f"frame {frame}: no record at byte {start}")
        raw = fff.parse_raw_header(mm[pix - fff.RAW_HEADER_SIZE : pix])
        if (
            raw.byte_order != fff.LITTLE_ENDIAN_MARK
            or (raw.height, raw.width) != self.shape
            or raw.counter != self.layout.counters[frame]
        ):
            raise IrFormatError(f"frame {frame}: the record no longer matches the frame index")
        return pix

    def counts(self, frame: int) -> NDArray[np.uint16]:
        """Raw counts of one physical frame, ``(height, width)``, a fresh array."""
        pix = self._check(frame)
        flat = np.frombuffer(self._mapped(), dtype="<u2", count=self._npix, offset=pix)
        out = flat.astype(np.uint16, copy=True).reshape(self.shape)
        del flat
        return out

    def camera_header(self, frame: int) -> fff.CameraHeader | None:
        """The camera-info block of one frame (frame time, constants), or None."""
        self._check(frame)
        mm = self._mapped()
        start = int(self.layout.record_offsets[frame])
        with self.path.open("rb", buffering=0) as fh:
            rec = read_record(fh, start, len(mm))
        if rec.camera_info is None:
            return None
        info = rec.camera_info
        return fff.parse_camera_info(mm[start + info.offset : start + info.end])

    def blocks(
        self, frames: Sequence[int] | NDArray[np.int64], size: int = 64
    ) -> Iterator[NDArray[np.uint16]]:
        """Counts of ``frames`` in order, in stacks of up to ``size`` frames."""
        wanted = [int(f) for f in frames]
        for k in range(0, len(wanted), size):
            chunk = wanted[k : k + size]
            out = np.empty((len(chunk), *self.shape), dtype=np.uint16)
            for j, frame in enumerate(chunk):
                pix = self._check(frame)
                flat = np.frombuffer(self._mapped(), dtype="<u2", count=self._npix, offset=pix)
                out[j] = flat.reshape(self.shape)
                del flat
            yield out

    # Lifetime

    def close(self) -> None:
        """Release the memory map and the file."""
        if self._map is not None:
            self._map.close()
            self._map = None
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
