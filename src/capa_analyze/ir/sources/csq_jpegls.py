"""Atlas-compressed ``.csq`` files: each frame's counts are a JPEG-LS stream.

Atlas can record with compression switched on (one boolean in capa's
``flir_ir`` camera config). The records keep their layout; the raw frame's
32-byte header is followed by a lossless JPEG-LS stream instead of the plain
counts. Opening walks the records as the raw reader does, accepting a raw
frame of any length; reading a frame decodes its stream with imagecodecs (the
``jpegls`` extra) and checks the size and bit depth.

No compressed recording from the lab's Atlas version has been seen. The reader
is tested on records written with imagecodecs' own encoder, and a real
compressed file opens as raw counts only (``IR_PROFILE_UNQUALIFIED``: the
sidecar says ``compression: true``) until it has passed its own check against
the FLIR SDK.
"""

from __future__ import annotations

import mmap
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from capa_analyze.core.errors import IrFormatError, MissingCapabilityError
from capa_analyze.core.frames import FrameIndex
from capa_analyze.core.install import extra_remedy
from capa_analyze.core.quality import QaItem
from capa_analyze.ir import fff, profile
from capa_analyze.ir.index import PhysicalLayout, WalkProgress, join_clock, read_record, walk_cached

REMEDY = extra_remedy("jpegls")


def _codec() -> ModuleType:
    try:
        import imagecodecs  # noqa: PLC0415 (the jpegls extra)
    except ImportError as exc:
        raise MissingCapabilityError("jpegls", REMEDY) from exc
    return imagecodecs


class CsqJpegLsSource:
    """Frames of an Atlas-compressed ``.csq``. Use :meth:`open`; close it when done."""

    def __init__(
        self,
        path: Path,
        layout: PhysicalLayout,
        index: FrameIndex,
        header: fff.CameraHeader | None,
        capabilities: frozenset[str],
        qa: tuple[QaItem, ...],
    ) -> None:
        if layout.payload_lengths is None:
            raise IrFormatError(f"{path.name} was not walked as a compressed file")
        self._codec = _codec()
        self.path = path
        self.layout = layout
        self.payload_lengths: NDArray[np.int64] = layout.payload_lengths
        self.index = index
        self.header = header
        self.capabilities = capabilities
        self.qa = qa
        self.shape = (layout.height, layout.width)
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
    ) -> CsqJpegLsSource:
        """Open an Atlas-compressed ``.csq``.

        Args:
            path: The file.
            clock: ``(frame_idx, t_ns)`` of the frame clock rows, or None.
            sidecar: The adapter's metadata sidecar (Atlas version, compression).
            camera: Camera name for messages.
            cache_dir: Folder for the cached frame index; never the bundle.
            cache_key: Key of the cache entry.
            progress: Called with bytes done and total while walking.
            cancelled: Polled while walking.

        Raises:
            FileNotFoundError: The file does not exist.
            MissingCapabilityError: imagecodecs is not installed.
            IrFormatError: The file is not an FFF sequence.
        """
        _codec()
        if not path.is_file():
            raise FileNotFoundError(path)
        layout = walk_cached(path, cache_dir, cache_key, progress, cancelled, compressed=True)
        frame_idx, t_ns = clock if clock is not None else (None, None)
        index, qa = join_clock(layout, frame_idx, t_ns, camera)
        with path.open("rb", buffering=0) as fh:
            first = read_record(fh, 0, layout.file_size, compressed=True)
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

    def _mapped(self) -> mmap.mmap:
        if self._map is None:
            raise ValueError(f"{self.path.name} is closed")
        return self._map

    def counts(self, frame: int) -> NDArray[np.uint16]:
        """Raw counts of one physical frame, ``(height, width)``, decoded.

        Raises:
            IrFormatError: The frame's data is not a JPEG-LS stream of a
                ``height × width`` 16-bit image.
        """
        if not 0 <= frame < self.index.n_physical:
            raise IndexError(f"frame {frame} is outside 0..{self.index.n_physical - 1}")
        mm = self._mapped()
        start = int(self.layout.pixel_offsets[frame])
        stop = start + int(self.payload_lengths[frame])
        data = mm[start:stop]
        if not data.startswith(fff.JPEGLS_MARK):
            raise IrFormatError(f"frame {frame}: its data is not a JPEG-LS stream")
        try:
            image = np.asarray(self._codec.jpegls_decode(data))
        except Exception as exc:  # the codec raises its own error types
            raise IrFormatError(
                f"frame {frame}: its JPEG-LS stream does not decode: {exc}"
            ) from exc
        if image.shape != self.shape or image.dtype.itemsize > 2 or image.dtype.kind != "u":
            raise IrFormatError(
                f"frame {frame} decodes to {image.shape} {image.dtype}, not {self.shape} uint16"
            )
        out: NDArray[np.uint16] = image.astype(np.uint16, copy=False)
        return out

    def camera_header(self, frame: int) -> fff.CameraHeader | None:
        """The camera-info block of one frame (frame time, constants), or None."""
        if not 0 <= frame < self.index.n_physical:
            raise IndexError(f"frame {frame} is outside 0..{self.index.n_physical - 1}")
        start = int(self.layout.record_offsets[frame])
        mm = self._mapped()
        with self.path.open("rb", buffering=0) as fh:
            rec = read_record(fh, start, len(mm), compressed=True)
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
                out[j] = self.counts(frame)
            yield out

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


__all__ = ["REMEDY", "CsqJpegLsSource"]
