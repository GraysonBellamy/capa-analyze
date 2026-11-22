"""The packed IR file: a lossless copy of a ``.csq`` in about a quarter of the space.

A ``.csq`` is a run of self-contained records, each a few kilobytes of
headers followed by the frame's counts. The packed file (HDF5, format
version 1) splits the original into the counts and everything else:

- ``/counts``: ``(frames, height, width)`` uint16, every physical frame, in
  chunks of 32 frames. Within a chunk every frame but the first is stored as
  its difference from the previous frame (uint16 wraparound, so a cumulative
  sum restores it exactly). Consecutive frames differ by a few counts while
  neighbouring pixels differ by hundreds, so the differences compress far
  better (3.4 to 4 times smaller on the lab's runs). Filters: bitshuffle with zstd, then a
  Fletcher-32 checksum per chunk.
- ``/record_bytes``: every byte that is not a count, as one stream of
  ``frames + 1`` segments: the bytes before the first frame's counts, the
  bytes between each frame's counts and the next frame's, and the bytes after
  the last frame's counts (including any trailing partial record). A segment
  as long as ``/record_template`` is stored as its byte-wise XOR with it; only
  the frame time and counter change between records, so the stream is
  almost all zeros and zstd shrinks it to a few megabytes.
- ``/layout``: ``segment_lengths`` (frames + 1), ``record_offsets`` and
  ``counters`` (the camera's frame counter of each record), so the frame
  index can be rebuilt without the original.
- Attributes on the root: the format name and version, the source's name,
  size and SHA-256, the frame size, the first record's camera constants,
  the transforms and filters, and the versions of the tools that wrote it.

The original is rebuilt by writing, for each frame, its segment and then its
counts as little-endian uint16, and finally the last segment. Any HDF5 tool
with the bitshuffle filter plugin can read it; the restore is a cumulative
sum and an XOR.

Imports ``capa_analyze.core`` and ``capa_analyze.ir`` only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

import h5py
import hdf5plugin
import numpy as np
from numpy.typing import NDArray

from capa_analyze.core.errors import IrFormatError, JobCancelledError
from capa_analyze.ir import fff
from capa_analyze.ir.index import PhysicalLayout

FORMAT = "capa-analyze irpack"
FORMAT_VERSION = 1
SUFFIX = ".irpack.h5"
"""Packed files are named after the original: ``ir_cam0.csq`` → ``ir_cam0.irpack.h5``."""
PARTIAL = ".partial"
"""Suffix of a packed file while it is written and checked."""
CHUNK_FRAMES = 32
ZSTD_LEVEL = 5
_RECORD_CHUNK = 1 << 20
_READ_BUFFER = 8 << 20
_CACHE_BYTES = 64 << 20
COUNTS_TRANSFORM = "difference from the previous frame within each chunk, uint16 wraparound"
RECORD_TRANSFORM = "segments as long as /record_template are XORed with it"

Progress = Callable[[int, int], None]
"""``progress(bytes_done, bytes_total)``."""


def packed_name(original: str) -> str:
    """The packed file's name for an original file name (``ir_cam0.csq`` → ``ir_cam0.irpack.h5``)."""
    return Path(original).stem + SUFFIX


def estimate_packed_size(source_size: int) -> int:
    """Disk space to reserve for packing a file of ``source_size`` bytes.

    Packed files measured 3.3 to 4.0 times smaller than their originals; half
    the original plus 64 MB leaves room for the least compressible recording.
    """
    return source_size // 2 + (64 << 20)


@dataclass(frozen=True, slots=True)
class PackInfo:
    """What a packed file says about itself.

    Attributes:
        path: The packed file.
        format_version: Version of the packed format.
        source_name: File name of the original.
        source_size: Size of the original, bytes.
        source_sha256: SHA-256 of the original.
        frames: Number of physical frames.
        width: Frame width, pixels.
        height: Frame height, pixels.
        created_utc: When it was written.
        tool: What wrote it.
        packed_size: Size of the packed file, bytes.
    """

    path: Path
    format_version: int
    source_name: str
    source_size: int
    source_sha256: str
    frames: int
    width: int
    height: int
    created_utc: str
    tool: str
    packed_size: int

    @property
    def ratio(self) -> float:
        """Original size over packed size."""
        return self.source_size / self.packed_size if self.packed_size else float("nan")


def _segment_lengths(layout: PhysicalLayout) -> NDArray[np.int64]:
    nbytes = layout.width * layout.height * 2
    pix = layout.pixel_offsets
    ends = pix + nbytes
    lengths = np.empty(layout.n_records + 1, dtype=np.int64)
    lengths[0] = pix[0]
    lengths[1:-1] = pix[1:] - ends[:-1]
    lengths[-1] = layout.file_size - ends[-1]
    if (lengths < 0).any():
        raise IrFormatError("frames overlap in the frame index; the file cannot be packed")
    return lengths


def _camera_json(prefix: bytes) -> str:
    header = fff.parse_header(prefix[: fff.HEADER_SIZE])
    entries = fff.parse_directory(
        prefix[header.directory_offset : header.directory_offset + header.entries * fff.ENTRY_SIZE],
        header.entries,
    )
    for e in entries:
        if e.type == fff.TYPE_CAMERA_INFO and e.end <= len(prefix):
            return json.dumps(asdict(fff.parse_camera_info(prefix[e.offset : e.end])))
    return "null"


def _versions() -> dict[str, str]:
    return {
        "h5py": h5py.__version__,
        "hdf5": h5py.version.hdf5_version,
        "hdf5plugin": hdf5plugin.version,
        "numpy": np.__version__,
    }


def pack(
    source: Path,
    target: Path,
    layout: PhysicalLayout,
    *,
    tool: str = "capa-analyze",
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> str:
    """Write the packed file of ``source`` to ``target``.

    The source is read once, front to back, and hashed on the way.

    Args:
        source: The original ``.csq``.
        target: Where to write (overwritten).
        layout: The source's walked layout.
        tool: Name and version of the program, for the file's attributes.
        progress: Called with bytes read and the source size.
        cancelled: Polled once per chunk of frames.

    Returns:
        SHA-256 of the source.

    Raises:
        IrFormatError: The source changed size or ended early.
        JobCancelledError: ``cancelled`` returned True. ``target`` is left for
            the caller to remove.
    """
    size = source.stat().st_size
    if size != layout.file_size:
        raise IrFormatError(f"{source.name} changed size since its frame index was built")
    n, h, w = layout.n_records, layout.height, layout.width
    nbytes = h * w * 2
    seg_len = _segment_lengths(layout)
    template_len = int(seg_len[1]) if n > 1 else int(seg_len[0])
    digest = hashlib.sha256()
    done = 0

    def read(fh: BinaryIO, count: int) -> bytes:
        nonlocal done
        data = fh.read(count)
        if len(data) != count:
            raise IrFormatError(f"{source.name} ended at byte {done + len(data)}, before its end")
        digest.update(data)
        done += count
        return data

    with (
        source.open("rb", buffering=_READ_BUFFER) as fh,
        h5py.File(target, "w", rdcc_nbytes=_CACHE_BYTES) as out,
    ):
        counts = out.create_dataset(
            "counts",
            shape=(n, h, w),
            dtype=np.uint16,
            chunks=(min(CHUNK_FRAMES, n), h, w),
            fletcher32=True,
            **hdf5plugin.Bitshuffle(cname="zstd", clevel=ZSTD_LEVEL),
        )
        records = out.create_dataset(
            "record_bytes",
            shape=(0,),
            maxshape=(None,),
            dtype=np.uint8,
            chunks=(_RECORD_CHUNK,),
            fletcher32=True,
            **hdf5plugin.Zstd(clevel=ZSTD_LEVEL),
        )
        pending = bytearray()
        template: NDArray[np.uint8] | None = None
        first_prefix = b""

        def flush(final: bool = False) -> None:
            if not pending or (len(pending) < 4 * _RECORD_CHUNK and not final):
                return
            start = records.shape[0]
            records.resize((start + len(pending),))
            records[start:] = np.frombuffer(pending, dtype=np.uint8)
            pending.clear()

        def put_segment(data: bytes) -> None:
            # The rule is the reader's: any segment as long as the template is XORed.
            assert template is not None
            arr = np.frombuffer(data, dtype=np.uint8)
            if arr.size == template_len:
                arr = np.bitwise_xor(arr, template)
            pending.extend(arr.tobytes())

        block = np.empty((min(CHUNK_FRAMES, n), h, w), dtype=np.uint16)
        held: list[bytes] = []
        for k in range(n):
            segment = read(fh, int(seg_len[k]))
            if k == 0:
                first_prefix = segment
            held.append(segment)
            j = k % CHUNK_FRAMES
            block[j] = np.frombuffer(read(fh, nbytes), dtype="<u2").reshape(h, w)
            if j == CHUNK_FRAMES - 1 or k == n - 1:
                m = j + 1
                diffs = block[:m].copy()
                diffs[1:] -= block[: m - 1]
                counts[k - j : k + 1] = diffs
                if template is None:
                    # Segment 1 (between the first two frames) is read with the first chunk.
                    template = np.frombuffer(held[1 if n > 1 else 0], dtype=np.uint8).copy()
                for seg in held:
                    put_segment(seg)
                held.clear()
                flush()
                if progress is not None:
                    progress(done, size)
                if cancelled is not None and cancelled():
                    raise JobCancelledError("packing was cancelled")
        put_segment(read(fh, int(seg_len[n])))
        if fh.read(1):
            raise IrFormatError(f"{source.name} grew while it was packed")
        flush(final=True)
        out.create_dataset("record_template", data=template if template is not None else [])
        lay = out.create_group("layout")
        for name, values in (
            ("segment_lengths", seg_len),
            ("record_offsets", layout.record_offsets),
            ("counters", layout.counters),
        ):
            lay.create_dataset(name, data=values, **hdf5plugin.Zstd(clevel=ZSTD_LEVEL))
        sha = digest.hexdigest()
        attrs: dict[str, Any] = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "source_name": source.name,
            "source_size": size,
            "source_sha256": sha,
            "frames": n,
            "width": w,
            "height": h,
            "chunk_frames": CHUNK_FRAMES,
            "counts_transform": COUNTS_TRANSFORM,
            "counts_filters": f"bitshuffle + zstd level {ZSTD_LEVEL}, fletcher32",
            "record_bytes_transform": RECORD_TRANSFORM,
            "creator": layout.creator,
            "record_version": layout.version,
            "raw_subtype": layout.raw_subtype,
            "tail_bytes": layout.tail_bytes,
            "tail_error": layout.tail_error or "",
            "camera": _camera_json(first_prefix),
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "tool": tool,
            "versions": json.dumps(_versions()),
        }
        out.attrs.update(attrs)
    if progress is not None:
        progress(size, size)
    return sha


class PackedFile:
    """A packed file opened for reading.

    Args:
        path: The packed file.

    Raises:
        IrFormatError: It is not a packed IR file of a version this package reads.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        try:
            self._h5: h5py.File | None = h5py.File(self.path, "r", rdcc_nbytes=_CACHE_BYTES)
        except OSError as exc:
            raise IrFormatError(f"{self.path} is not a readable HDF5 file: {exc}") from exc
        try:
            self._load()
        except (KeyError, ValueError, TypeError) as exc:
            self.close()
            raise IrFormatError(f"{self.path} is not a packed IR file: {exc}") from exc

    def _load(self) -> None:
        f = self._file()
        a = f.attrs
        if a.get("format") != FORMAT:
            raise ValueError(f"its format is {a.get('format')!r}, not {FORMAT!r}")
        version = int(a["format_version"])
        if version != FORMAT_VERSION:
            raise ValueError(
                f"format version {version}; this version of capa-analyze reads {FORMAT_VERSION}"
            )
        self.width, self.height = int(a["width"]), int(a["height"])
        self.frames = int(a["frames"])
        self.chunk_frames = int(a["chunk_frames"])
        self._counts = f["counts"]
        self._records = f["record_bytes"]
        self._template = np.asarray(f["record_template"][...], dtype=np.uint8)
        self.segment_lengths = np.asarray(f["layout/segment_lengths"][...], dtype=np.int64)
        self._seg_start = np.concatenate(([0], np.cumsum(self.segment_lengths)))
        nbytes = self.width * self.height * 2
        self.pixel_offsets = self._seg_start[1:-1] + nbytes * np.arange(self.frames, dtype=np.int64)
        if self._counts.shape != (self.frames, self.height, self.width):
            raise ValueError(f"/counts is {self._counts.shape}")
        if self.segment_lengths.size != self.frames + 1:
            raise ValueError("/layout/segment_lengths does not match the frame count")
        if int(self._seg_start[-1]) != self._records.shape[0]:
            raise ValueError("/record_bytes is not as long as its segments")
        self.info = PackInfo(
            path=self.path,
            format_version=version,
            source_name=str(a["source_name"]),
            source_size=int(a["source_size"]),
            source_sha256=str(a["source_sha256"]),
            frames=self.frames,
            width=self.width,
            height=self.height,
            created_utc=str(a["created_utc"]),
            tool=str(a["tool"]),
            packed_size=self.path.stat().st_size,
        )
        expected = int(self._seg_start[-1]) + nbytes * self.frames
        if expected != self.info.source_size:
            raise ValueError(
                f"its parts add up to {expected} bytes, the original had {self.info.source_size}"
            )
        self._cached: tuple[int, NDArray[np.uint16]] | None = None

    def _file(self) -> h5py.File:
        if self._h5 is None:
            raise ValueError(f"{self.path.name} is closed")
        return self._h5

    @property
    def attrs(self) -> dict[str, Any]:
        """The root attributes, as plain values."""
        out: dict[str, Any] = {}
        for k, v in self._file().attrs.items():
            out[k] = v.item() if isinstance(v, np.generic) else v
        return out

    def layout(self) -> PhysicalLayout:
        """The original file's layout, as a walk of the original would give it."""
        f = self._file()
        a = f.attrs
        record_offsets = np.asarray(f["layout/record_offsets"][...], dtype=np.int64)
        counters = np.asarray(f["layout/counters"][...], dtype=np.int64)
        return PhysicalLayout(
            file_size=self.info.source_size,
            width=self.width,
            height=self.height,
            record_offsets=record_offsets,
            pixel_offsets=self.pixel_offsets.copy(),
            counters=counters,
            tail_bytes=int(a["tail_bytes"]),
            tail_error=str(a["tail_error"]) or None,
            creator=str(a["creator"]),
            version=int(a["record_version"]),
            raw_subtype=int(a["raw_subtype"]),
        )

    # Counts

    def chunk(self, c: int) -> NDArray[np.uint16]:
        """The decoded counts of chunk ``c`` (frames ``c·32`` up to 32 more)."""
        if self._cached is not None and self._cached[0] == c:
            return self._cached[1]
        start = c * self.chunk_frames
        stop = min(start + self.chunk_frames, self.frames)
        if not 0 <= start < stop:
            raise IndexError(f"chunk {c} is outside the file")
        diffs = np.asarray(self._counts[start:stop], dtype=np.uint16)
        decoded: NDArray[np.uint16] = np.cumsum(diffs, axis=0, dtype=np.uint16)
        self._cached = (c, decoded)
        return decoded

    def counts(self, frame: int) -> NDArray[np.uint16]:
        """Counts of one physical frame, a fresh ``(height, width)`` array."""
        if not 0 <= frame < self.frames:
            raise IndexError(f"frame {frame} is outside 0..{self.frames - 1}")
        c, j = divmod(frame, self.chunk_frames)
        out: NDArray[np.uint16] = self.chunk(c)[j].copy()
        return out

    # Record bytes

    def segments(self, start: int, stop: int) -> list[bytes]:
        """Segments ``start`` to ``stop - 1``, decoded (``0 ≤ start < stop ≤ frames + 1``)."""
        lo, hi = int(self._seg_start[start]), int(self._seg_start[stop])
        raw = np.asarray(self._records[lo:hi], dtype=np.uint8)
        out = []
        pos = 0
        for k in range(start, stop):
            length = int(self.segment_lengths[k])
            seg = raw[pos : pos + length]
            pos += length
            if length == self._template.size and length:
                seg = np.bitwise_xor(seg, self._template)
            out.append(seg.tobytes())
        return out

    def record_prefix(self, frame: int) -> bytes:
        """The bytes of a frame's record before its counts (header, directory, camera info)."""
        record_offsets = self._file()["layout/record_offsets"]
        start = int(record_offsets[frame])
        seg = self.segments(frame, frame + 1)[0]
        keep = int(self.pixel_offsets[frame]) - start
        if not 0 < keep <= len(seg):
            raise IrFormatError(f"frame {frame}: its record does not lie where the layout says")
        return seg[len(seg) - keep :]

    def camera_header(self, frame: int) -> fff.CameraHeader | None:
        """The camera-info block of one frame, or None when its record has none."""
        prefix = self.record_prefix(frame)
        header = fff.parse_header(prefix[: fff.HEADER_SIZE])
        entries = fff.parse_directory(
            prefix[
                header.directory_offset : header.directory_offset + header.entries * fff.ENTRY_SIZE
            ],
            header.entries,
        )
        for e in entries:
            if e.type == fff.TYPE_CAMERA_INFO and e.end <= len(prefix):
                return fff.parse_camera_info(prefix[e.offset : e.end])
        return None

    def raw_header(self, frame: int) -> fff.RawHeader:
        """The raw-frame header of one frame (the 32 bytes before its counts)."""
        return fff.parse_raw_header(self.record_prefix(frame)[-fff.RAW_HEADER_SIZE :])

    # The original

    def iter_original(
        self,
        progress: Progress | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[bytes]:
        """The original file's bytes, in order, a few megabytes at a time.

        Raises:
            JobCancelledError: ``cancelled`` returned True.
        """
        total = self.info.source_size
        done = 0
        n_chunks = -(-self.frames // self.chunk_frames)
        for c in range(n_chunks):
            start = c * self.chunk_frames
            stop = min(start + self.chunk_frames, self.frames)
            frames = self.chunk(c).astype("<u2", copy=False)
            segs = self.segments(start, stop)
            parts = []
            for j in range(stop - start):
                parts.append(segs[j])
                parts.append(frames[j].tobytes())
            data = b"".join(parts)
            done += len(data)
            yield data
            if progress is not None:
                progress(done, total)
            if cancelled is not None and cancelled():
                raise JobCancelledError("restoring the original was cancelled")
        tail = self.segments(self.frames, self.frames + 1)[0]
        done += len(tail)
        if tail:
            yield tail
        if progress is not None:
            progress(done, total)

    def restore(
        self,
        sink: BinaryIO | None = None,
        progress: Progress | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> tuple[str, int]:
        """Rebuild the original, hash it and optionally write it to ``sink``.

        Returns:
            SHA-256 and size of the rebuilt bytes.
        """
        digest = hashlib.sha256()
        size = 0
        for data in self.iter_original(progress, cancelled):
            digest.update(data)
            size += len(data)
            if sink is not None:
                sink.write(data)
        return digest.hexdigest(), size

    # Lifetime

    def close(self) -> None:
        """Close the file."""
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
        self._cached = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def read_info(path: Path) -> PackInfo:
    """The attributes of a packed file, without reading its frames."""
    with PackedFile(path) as packed:
        return packed.info


__all__ = [
    "CHUNK_FRAMES",
    "FORMAT",
    "FORMAT_VERSION",
    "PARTIAL",
    "SUFFIX",
    "PackInfo",
    "PackedFile",
    "estimate_packed_size",
    "pack",
    "packed_name",
    "read_info",
]
