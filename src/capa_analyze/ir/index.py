"""The frame index of an IR file.

:func:`walk` reads each record's header, directory and raw-frame header once
(about 4 kB per frame, no pixels), checks every record and returns where each
frame's counts are. It never assumes the record spacing. :func:`join_clock`
attaches the frame clock: physical frames and frames with a clock row are kept
apart. The walk is cached as a small ``.npz`` file in a cache folder the caller
names, never beside the bundle.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

from capa_analyze.core.errors import IrFormatError, JobCancelledError
from capa_analyze.core.frames import CLOCK_GAP_NS, NO_CLOCK, FrameIndex
from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.core.time import NS_PER_S
from capa_analyze.ir import fff

STAGE = "ir"
CACHE_FORMAT = 1
EXPECTED_TRAILING_FRAMES = 2
"""Frames after the last clock row that are expected and not reported."""
_READ = 4096

WalkProgress = Callable[[int, int], None]
"""``progress(bytes_done, bytes_total)`` during a walk."""


@dataclass(frozen=True, eq=False)
class PhysicalLayout:
    """Where each record and its counts are in one IR file.

    Attributes:
        file_size: Size of the file when it was walked.
        width: Frame width, pixels.
        height: Frame height, pixels.
        record_offsets: Byte offset of each record.
        pixel_offsets: Byte offset of each record's first count.
        counters: The camera's 16-bit frame counter of each record.
        tail_bytes: Bytes after the last complete record (0 for a clean file).
        tail_error: Why the bytes after the last record could not be read.
        creator: Creator field of the first record.
        version: Format version of the first record.
        raw_subtype: Raw-frame entry subtype of the first record.
        payload_lengths: Bytes of each frame's counts when they are compressed
            (a JPEG-LS stream from ``pixel_offsets``); None for uncompressed counts.
    """

    file_size: int
    width: int
    height: int
    record_offsets: NDArray[np.int64]
    pixel_offsets: NDArray[np.int64]
    counters: NDArray[np.int64]
    tail_bytes: int
    tail_error: str | None
    creator: str
    version: int
    raw_subtype: int
    payload_lengths: NDArray[np.int64] | None = None

    @property
    def n_records(self) -> int:
        """Number of complete records (physical frames)."""
        return int(self.record_offsets.shape[0])


def _read_at(fh: BinaryIO, offset: int, size: int) -> bytes:
    fh.seek(offset)
    return fh.read(size)


def read_record(
    fh: BinaryIO, offset: int, file_size: int, *, compressed: bool = False
) -> fff.Record:
    """Read and check the record that starts at ``offset``.

    ``compressed`` accepts a raw frame of any length (a JPEG-LS stream).

    Raises:
        IrFormatError: The bytes there are not a complete, well-formed record.
    """
    if file_size - offset < fff.HEADER_SIZE:
        raise IrFormatError(f"{file_size - offset} bytes at byte {offset} cannot hold a record")
    chunk = _read_at(fh, offset, _READ)
    header = fff.parse_header(chunk[: fff.HEADER_SIZE])
    dir_size = header.entries * fff.ENTRY_SIZE
    dir_end = header.directory_offset + dir_size
    if offset + dir_end > file_size:
        raise IrFormatError(f"record at byte {offset}: its directory runs past the end of the file")
    if dir_end <= len(chunk):
        dir_buf = chunk[header.directory_offset : dir_end]
    else:
        dir_buf = _read_at(fh, offset + header.directory_offset, dir_size)
    entries = fff.parse_directory(dir_buf, header.entries)
    for e in entries:
        if offset + e.end > file_size:
            raise IrFormatError(f"record at byte {offset}: an entry runs past the end of the file")
    raws = [e for e in entries if e.type == fff.TYPE_RAW]
    if len(raws) != 1:
        raise IrFormatError(f"record at byte {offset} has {len(raws)} raw-frame entries")
    raw = raws[0]
    if raw.offset + fff.RAW_HEADER_SIZE <= len(chunk):
        raw_buf = chunk[raw.offset : raw.offset + fff.RAW_HEADER_SIZE]
    else:
        raw_buf = _read_at(fh, offset + raw.offset, fff.RAW_HEADER_SIZE)
    return fff.check_record(offset, header, entries, raw_buf, compressed=compressed)


def walk(
    path: Path,
    progress: WalkProgress | None = None,
    cancelled: Callable[[], bool] | None = None,
    *,
    compressed: bool = False,
) -> PhysicalLayout:
    """Walk every record header of an IR file once.

    A file that ends inside a record (a recording cut short) keeps the frames
    before it; the rest is reported in ``tail_bytes`` and ``tail_error``.
    ``compressed`` walks a file whose counts are JPEG-LS streams and records
    each stream's length.

    Raises:
        IrFormatError: The first record cannot be read, or records disagree on
            the frame size.
        JobCancelledError: ``cancelled`` returned True.
    """
    size = path.stat().st_size
    records: list[int] = []
    pixels: list[int] = []
    counters: list[int] = []
    payloads: list[int] = []
    tail_error: str | None = None
    offset = 0
    with path.open("rb", buffering=0) as fh:
        first = read_record(fh, 0, size, compressed=compressed)
        width, height = first.raw_header.width, first.raw_header.height
        record: fff.Record | None = first
        while record is not None:
            rh = record.raw_header
            if (rh.width, rh.height) != (width, height):
                raise IrFormatError(
                    f"record at byte {offset} is {rh.width}×{rh.height}, the first is "
                    f"{width}×{height}"
                )
            records.append(offset)
            pixels.append(record.pixel_offset)
            counters.append(rh.counter)
            payloads.append(record.raw.length - fff.RAW_HEADER_SIZE)
            offset += record.length
            if len(records) % 2048 == 0:
                if progress is not None:
                    progress(offset, size)
                if cancelled is not None and cancelled():
                    raise JobCancelledError("building the frame index was cancelled")
            if offset >= size:
                break
            try:
                record = read_record(fh, offset, size, compressed=compressed)
            except IrFormatError as exc:
                tail_error = str(exc)
                record = None
    if progress is not None:
        progress(size, size)
    return PhysicalLayout(
        file_size=size,
        width=width,
        height=height,
        record_offsets=np.asarray(records, dtype=np.int64),
        pixel_offsets=np.asarray(pixels, dtype=np.int64),
        counters=np.asarray(counters, dtype=np.int64),
        tail_bytes=size - offset if offset < size else 0,
        tail_error=tail_error,
        creator=first.header.creator,
        version=first.header.version,
        raw_subtype=first.subtype,
        payload_lengths=np.asarray(payloads, dtype=np.int64) if compressed else None,
    )


def first_record_compressed(path: Path) -> bool:
    """True when the first record's counts are a JPEG-LS stream, not plain counts.

    Raises:
        IrFormatError: The first record cannot be read even as a compressed one.
    """
    size = path.stat().st_size
    with path.open("rb", buffering=0) as fh:
        rec = read_record(fh, 0, size, compressed=True)
        expected = fff.RAW_HEADER_SIZE + rec.raw_header.width * rec.raw_header.height * 2
        if rec.raw.length == expected:
            return False
        fh.seek(rec.pixel_offset)
        return fh.read(len(fff.JPEGLS_MARK)) == fff.JPEGLS_MARK


def join_clock(
    layout: PhysicalLayout,
    frame_idx: NDArray[np.int64] | None,
    t_ns: NDArray[np.int64] | None,
    camera: str = "camera",
) -> tuple[FrameIndex, tuple[QaItem, ...]]:
    """The frame index of a file with its clock rows attached.

    Args:
        layout: The walked file.
        frame_idx: Frame number of each clock row (the physical frame), or None
            when the camera has no clock.
        t_ns: Run time of each clock row.
        camera: Camera name for messages.

    Returns:
        The index and the QA items it raised.
    """
    n = layout.n_records
    clock_row = np.full(n, NO_CLOCK, dtype=np.int64)
    times = np.zeros(n, dtype=np.int64)
    qa: list[QaItem] = []
    if layout.tail_bytes:
        qa.append(
            QaItem(
                QaCode.IR_TRUNCATED_RECORD,
                Severity.WARNING,
                f"{camera}: the last {layout.tail_bytes} bytes of the file are not a complete "
                f"frame ({layout.tail_error}). The {n} frames before them are usable.",
                value=layout.tail_bytes,
                stage=STAGE,
            )
        )
    if frame_idx is not None and t_ns is not None:
        rows = np.arange(frame_idx.shape[0], dtype=np.int64)
        inside = (frame_idx >= 0) & (frame_idx < n)
        clock_row[frame_idx[inside]] = rows[inside]
        times[frame_idx[inside]] = t_ns[inside]
        outside = int(np.count_nonzero(~inside))
        if outside:
            qa.append(
                QaItem(
                    QaCode.IR_CLOCK_ROWS_WITHOUT_FRAME,
                    Severity.WARNING,
                    f"{camera}: {outside} clock row(s) name frames the file does not hold.",
                    value=outside,
                    stage=STAGE,
                )
            )
    index = FrameIndex(
        offsets=layout.record_offsets,
        clock_row=clock_row,
        t_ns=times,
        counter=layout.counters,
        counter_modulus=fff.COUNTER_MODULUS,
    )
    untimed = index.untimed
    last_timed = int(index.timed[-1]) if index.n_timed else -1
    trailing = bool(untimed.size) and bool(untimed[0] > last_timed)
    # The camera often writes one frame after the last clock row as recording
    # stops (3 of 19 IR files under data/capa). That is expected and not reported.
    if untimed.size and not (trailing and untimed.size <= EXPECTED_TRAILING_FRAMES):
        where = (
            f"the frame clock ends {untimed.size} frames before the file"
            if trailing
            else "some of them inside the record"
        )
        qa.append(
            QaItem(
                QaCode.IR_FRAMES_WITHOUT_CLOCK,
                Severity.WARNING,
                f"{camera}: {untimed.size} of {n} frames have no clock row ({where}). They "
                "stay in the index and are left out of the analysis.",
                value=int(untimed.size),
                limit=EXPECTED_TRAILING_FRAMES,
                stage=STAGE,
            )
        )
    qa += _gap_findings(index, camera)
    return index, tuple(qa)


def _gap_findings(index: FrameIndex, camera: str) -> list[QaItem]:
    out = []
    gaps = index.gaps(CLOCK_GAP_NS)
    # Shutter recalibrations (the camera skips frames, every 5 min or so) are
    # expected in every recording; they are drawn on the timeline, not reported.
    stalls = [g for g in gaps if not g.is_shutter]
    if stalls:
        seconds = [g.duration_ns / NS_PER_S for g in stalls]
        out.append(
            QaItem(
                QaCode.IR_CLOCK_GAPS,
                Severity.WARNING,
                f"{camera}: {len(stalls)} gap(s) of {min(seconds):.2f} to {max(seconds):.2f} s "
                "in the frame clock where the camera did not skip frames (first after frame "
                f"{stalls[0].before_frame}). The frames there may have arrived late, so their "
                "times are less certain.",
                value=len(stalls),
                limit=CLOCK_GAP_NS / NS_PER_S,
                stage=STAGE,
            )
        )
    if index.counter is not None and index.n_timed > 1:
        timed = index.timed
        consecutive = np.diff(timed) == 1
        steps = np.diff(index.counter[timed]) % fff.COUNTER_MODULUS
        gap_after = {g.before_frame for g in gaps}
        odd = [
            int(timed[k])
            for k in np.flatnonzero(consecutive & (steps != 1))
            if int(timed[k]) not in gap_after
        ]
        if odd:
            out.append(
                QaItem(
                    QaCode.IR_COUNTER_MISMATCH,
                    Severity.WARNING,
                    f"{camera}: the camera's frame counter skips after {len(odd)} frame(s) where "
                    f"the frame clock has no gap (first after frame {odd[0]}). Frames and clock "
                    "rows may not line up there.",
                    value=len(odd),
                    stage=STAGE,
                )
            )
    return out


# Cache


def default_cache_key(path: Path) -> str:
    """A key from the file's absolute path, size and modification time."""
    st = path.stat()
    text = f"{path.absolute()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _cache_file(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.irindex.npz"


def save_layout(layout: PhysicalLayout, cache_dir: Path, key: str) -> Path:
    """Write a walked layout to the cache, atomically."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": CACHE_FORMAT,
        "file_size": layout.file_size,
        "width": layout.width,
        "height": layout.height,
        "tail_bytes": layout.tail_bytes,
        "tail_error": layout.tail_error,
        "creator": layout.creator,
        "version": layout.version,
        "raw_subtype": layout.raw_subtype,
    }
    target = _cache_file(cache_dir, key)
    fd, tmp = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            arrays: dict[str, NDArray[Any]] = {
                "meta": np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
                "record_offsets": layout.record_offsets,
                "pixel_offsets": layout.pixel_offsets,
                "counters": layout.counters,
            }
            if layout.payload_lengths is not None:
                arrays["payload_lengths"] = layout.payload_lengths
            np.savez(fh, **arrays)  # type: ignore[arg-type]
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target


def load_layout(
    path: Path, cache_dir: Path, key: str, *, compressed: bool = False
) -> PhysicalLayout | None:
    """A cached layout for ``path``, or None when there is no usable one.

    The cached entry is used only when the file size matches, it was walked
    the same way (``compressed``), and the first and last records still parse
    at the cached offsets.
    """
    file = _cache_file(cache_dir, key)
    if not file.is_file():
        return None
    try:
        with np.load(file) as data:
            meta = json.loads(bytes(data["meta"]).decode())
            layout = PhysicalLayout(
                file_size=int(meta["file_size"]),
                width=int(meta["width"]),
                height=int(meta["height"]),
                record_offsets=data["record_offsets"].astype(np.int64),
                pixel_offsets=data["pixel_offsets"].astype(np.int64),
                counters=data["counters"].astype(np.int64),
                tail_bytes=int(meta["tail_bytes"]),
                tail_error=meta["tail_error"],
                creator=str(meta["creator"]),
                version=int(meta["version"]),
                raw_subtype=int(meta["raw_subtype"]),
                payload_lengths=(
                    data["payload_lengths"].astype(np.int64)
                    if "payload_lengths" in data.files
                    else None
                ),
            )
        if meta["format"] != CACHE_FORMAT or layout.n_records == 0:
            return None
        if compressed != (layout.payload_lengths is not None):
            return None
        size = path.stat().st_size
        if size != layout.file_size:
            return None
        with path.open("rb", buffering=0) as fh:
            for k in (0, layout.n_records - 1):
                rec = read_record(fh, int(layout.record_offsets[k]), size, compressed=compressed)
                if rec.pixel_offset != layout.pixel_offsets[k]:
                    return None
                if rec.raw_header.counter != layout.counters[k]:
                    return None
        return layout
    except (OSError, ValueError, KeyError, IrFormatError):
        return None


def walk_cached(
    path: Path,
    cache_dir: Path | None,
    key: str | None = None,
    progress: WalkProgress | None = None,
    cancelled: Callable[[], bool] | None = None,
    *,
    compressed: bool = False,
) -> PhysicalLayout:
    """:func:`walk`, reusing and filling a cache folder when one is given."""
    if cache_dir is None:
        return walk(path, progress, cancelled, compressed=compressed)
    key = key or default_cache_key(path)
    cached = load_layout(path, cache_dir, key, compressed=compressed)
    if cached is not None:
        return cached
    layout = walk(path, progress, cancelled, compressed=compressed)
    with contextlib.suppress(OSError):  # a cache that cannot be written only costs time
        save_layout(layout, cache_dir, key)
    return layout
