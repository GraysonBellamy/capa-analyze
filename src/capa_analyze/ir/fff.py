"""FLIR FFF records, as written by Atlas 2.19.0 with compression off.

A ``.csq`` is a sequence of self-contained records, one per frame:

- a 64-byte header, big-endian: magic ``FFF\\0`` (0x00), creator (0x04, 16
  bytes, ``UVC_ATLAS``), format version (0x14), directory offset (0x18) and
  number of directory entries (0x1C). On RO-70 bytes 0x34 to 0x3C hold the
  record length and, in the first record only, the number of frames in the
  file; they are read for diagnostics and not relied on;
- a directory of 32-byte big-endian entries: type (u16), subtype (u16),
  version (u32), id (u32), offset (u32), length (u32), then 12 bytes not used
  here. Offsets are from the start of the record. Type 0 marks an unused entry;
- a camera-info block (type 0x20), little-endian, holding the Planck and
  atmosphere constants, the range limits, camera and lens identity and the
  camera's frame time;
- the raw frame (type 1): a 32-byte little-endian header (byte-order mark 2,
  width, height at bytes 0 to 6; the camera's 16-bit frame counter at bytes 24
  to 26, which wraps at 65 536) followed by width × height little-endian
  uint16 counts. With Atlas compression switched on the counts are a JPEG-LS
  stream instead (``sources/csq_jpegls.py``); no such file has been seen yet.

A record ends where its last directory entry ends, and the next record starts
there. The first record's directory sits further in (byte 25 064 on RO-70
against 64 later), so the first record is longer. The offsets here come from
``tools/bench/sdk_vs_direct.py`` and were checked against the FLIR SDK
(counts identical on 304 RO-70 frames). The counter position was checked against the SDK's
``FrameNumber`` on RO-70.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from capa_analyze.core.errors import IrFormatError

MAGIC = b"FFF\x00"
HEADER_SIZE = 64
ENTRY_SIZE = 32
MAX_ENTRIES = 1024
TYPE_RAW = 1
TYPE_CAMERA_INFO = 0x20
RAW_HEADER_SIZE = 32
LITTLE_ENDIAN_MARK = 2
COUNTER_OFFSET = 24
COUNTER_MODULUS = 1 << 16
CAMERA_INFO_MIN_SIZE = 0x468
JPEGLS_MARK = b"\xff\xd8\xff\xf7"
"""Start of image and the JPEG-LS frame marker: how a compressed raw frame begins."""


@dataclass(frozen=True, slots=True)
class RecordHeader:
    """The 64-byte record header."""

    creator: str
    version: int
    directory_offset: int
    entries: int
    length_hint: int
    frame_count_hint: int


@dataclass(frozen=True, slots=True)
class DirEntry:
    """One used directory entry."""

    type: int
    subtype: int
    version: int
    id: int
    offset: int
    length: int

    @property
    def end(self) -> int:
        """Offset just past the entry's data, from the start of the record."""
        return self.offset + self.length


@dataclass(frozen=True, slots=True)
class RawHeader:
    """The 32-byte header of a raw frame."""

    byte_order: int
    width: int
    height: int
    counter: int


@dataclass(frozen=True, slots=True)
class CameraHeader:
    """Constants and identity from a camera-info block.

    Temperatures are kelvin, distance metres, humidity a fraction (0.2 is 20 %).
    ``frame_time_s`` is the camera's own clock, Unix seconds; it is kept for
    diagnostics only, because the camera clock runs behind the PC (about 0.2 s
    on RO-70). Frames are placed in time by the frame clock.
    """

    emissivity: float
    distance_m: float
    reflected_temperature_k: float
    atmosphere_temperature_k: float
    relative_humidity: float
    r1: float
    b: float
    f: float
    o: int
    r2: float
    alpha1: float
    alpha2: float
    beta1: float
    beta2: float
    x: float
    range_max_k: float
    range_min_k: float
    raw_min: int
    raw_max: int
    model: str
    serial: str
    lens: str
    frame_time_s: float
    frame_rate: int

    @property
    def factory_constants(self) -> dict[str, float]:
        """R1, R2, B, F and O, the constants the factory temperature uses."""
        return {"R1": self.r1, "R2": self.r2, "B": self.b, "F": self.f, "O": float(self.o)}


def parse_header(buf: bytes) -> RecordHeader:
    """Parse the 64-byte record header.

    Raises:
        IrFormatError: The magic is wrong or the directory size is implausible.
    """
    if len(buf) < HEADER_SIZE:
        raise IrFormatError(f"record header is {len(buf)} bytes, expected {HEADER_SIZE}")
    if buf[:4] != MAGIC:
        raise IrFormatError(f"record does not start with FFF (found {buf[:4]!r})")
    creator = buf[4:20].split(b"\0", 1)[0].decode("latin-1")
    version, dir_offset, entries = struct.unpack_from(">III", buf, 0x14)
    length_hint, count_hint = struct.unpack_from(">II", buf, 0x34)
    if not 0 < entries <= MAX_ENTRIES:
        raise IrFormatError(f"record directory has {entries} entries")
    if dir_offset < HEADER_SIZE:
        raise IrFormatError(f"record directory offset {dir_offset} lies inside the header")
    return RecordHeader(creator, version, dir_offset, entries, length_hint, count_hint)


def parse_directory(buf: bytes, entries: int) -> tuple[DirEntry, ...]:
    """The used entries of a record directory, in file order."""
    size = entries * ENTRY_SIZE
    if len(buf) < size:
        raise IrFormatError("record directory is cut short")
    return tuple(
        DirEntry(*fields) for fields in _ENTRY.iter_unpack(memoryview(buf)[:size]) if fields[0] != 0
    )


_ENTRY = struct.Struct(">HHIIII12x")


def parse_raw_header(buf: bytes) -> RawHeader:
    """Parse the 32-byte header of a raw frame."""
    if len(buf) < RAW_HEADER_SIZE:
        raise IrFormatError("raw frame header is cut short")
    order, width, height = struct.unpack_from("<HHH", buf, 0)
    (counter,) = struct.unpack_from("<H", buf, COUNTER_OFFSET)
    return RawHeader(order, width, height, counter)


def _text(buf: bytes, start: int, end: int) -> str:
    return buf[start:end].split(b"\0", 1)[0].decode("latin-1").strip()


def parse_camera_info(buf: bytes) -> CameraHeader:
    """Parse a camera-info block (little-endian)."""
    if len(buf) < CAMERA_INFO_MIN_SIZE:
        raise IrFormatError(f"camera-info block is {len(buf)} bytes, too short")

    def f32(off: int) -> float:
        return float(struct.unpack_from("<f", buf, off)[0])

    def u32(off: int) -> int:
        return int(struct.unpack_from("<I", buf, off)[0])

    def u16(off: int) -> int:
        return int(struct.unpack_from("<H", buf, off)[0])

    return CameraHeader(
        emissivity=f32(0x20),
        distance_m=f32(0x24),
        reflected_temperature_k=f32(0x28),
        atmosphere_temperature_k=f32(0x2C),
        relative_humidity=f32(0x3C),
        r1=f32(0x58),
        b=f32(0x5C),
        f=f32(0x60),
        alpha1=f32(0x70),
        alpha2=f32(0x74),
        beta1=f32(0x78),
        beta2=f32(0x7C),
        x=f32(0x80),
        range_max_k=f32(0x90),
        range_min_k=f32(0x94),
        model=_text(buf, 0xD4, 0xF4),
        serial=_text(buf, 0x104, 0x114),
        lens=_text(buf, 0x170, 0x190),
        o=int(struct.unpack_from("<i", buf, 0x308)[0]),
        r2=f32(0x30C),
        raw_min=u16(0x310),
        raw_max=u16(0x312),
        frame_time_s=u32(0x384) + u32(0x388) / 1000.0,
        frame_rate=u16(0x464),
    )


@dataclass(frozen=True, slots=True)
class Record:
    """One parsed record (no pixel data).

    Attributes:
        offset: Byte offset of the record in the file.
        length: Record length (end of its last directory entry).
        header: The record header.
        raw: The raw-frame directory entry.
        raw_header: The raw frame's own header.
        camera_info: The camera-info directory entry, or None.
    """

    offset: int
    length: int
    header: RecordHeader
    raw: DirEntry
    raw_header: RawHeader
    camera_info: DirEntry | None

    @property
    def pixel_offset(self) -> int:
        """Absolute byte offset of the first count."""
        return self.offset + self.raw.offset + RAW_HEADER_SIZE

    @property
    def subtype(self) -> int:
        """Subtype of the raw-frame entry (2 for uncompressed counts on RO-70)."""
        return self.raw.subtype


def check_record(
    offset: int,
    header: RecordHeader,
    entries: tuple[DirEntry, ...],
    raw_header_buf: bytes,
    *,
    compressed: bool = False,
) -> Record:
    """Check one record's structure and return it.

    The caller has read the header, the directory and the raw header.

    Args:
        offset: Where the record starts in the file.
        header: Its header.
        entries: Its used directory entries.
        raw_header_buf: The 32 bytes of its raw-frame header.
        compressed: Accept a raw frame of any length (Atlas compression: the
            counts are a JPEG-LS stream, checked when it is decoded).

    Raises:
        IrFormatError: Anything does not fit: no raw entry, an entry that
            overlaps the directory, a byte order or payload length that does not
            match uncompressed counts (or, with ``compressed``, an empty payload).
    """
    dir_end = header.directory_offset + header.entries * ENTRY_SIZE
    raws = [e for e in entries if e.type == TYPE_RAW]
    infos = [e for e in entries if e.type == TYPE_CAMERA_INFO]
    if len(raws) != 1:
        raise IrFormatError(f"record at byte {offset} has {len(raws)} raw-frame entries")
    if len(infos) > 1:
        raise IrFormatError(f"record at byte {offset} has {len(infos)} camera-info entries")
    for e in entries:
        if e.offset < dir_end and e.end > header.directory_offset:
            raise IrFormatError(f"record at byte {offset}: an entry overlaps the directory")
    raw = raws[0]
    rh = parse_raw_header(raw_header_buf)
    if rh.byte_order != LITTLE_ENDIAN_MARK:
        raise IrFormatError(
            f"record at byte {offset}: raw frame byte-order mark is {rh.byte_order}, expected 2"
        )
    if rh.width == 0 or rh.height == 0:
        raise IrFormatError(f"record at byte {offset}: raw frame is {rh.width}×{rh.height}")
    expected = RAW_HEADER_SIZE + rh.width * rh.height * 2
    if compressed:
        if raw.length <= RAW_HEADER_SIZE:
            raise IrFormatError(f"record at byte {offset}: the raw frame holds no data")
    elif raw.length != expected:
        raise IrFormatError(
            f"record at byte {offset}: raw frame holds {raw.length} bytes, but "
            f"{rh.width}×{rh.height} uncompressed counts need {expected}. The file may be "
            "compressed, which this reader does not support."
        )
    length = max(dir_end, *(e.end for e in entries))
    return Record(offset, length, header, raw, rh, infos[0] if infos else None)
