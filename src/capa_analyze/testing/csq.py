"""Write small FLIR ``.csq`` files with the RO-70 record layout.

The byte positions here are written out from the facts in
``tools/bench/sdk_vs_direct.py``, not
taken from the reader's constants, so a reader bug cannot hide behind the same
mistake in the writer.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FIRST_DIRECTORY_OFFSET = 25_064
LATER_DIRECTORY_OFFSET = 64
ENTRIES = 31
CAMERA_INFO_LENGTH = 2_476

CAMERA_INFO_VALUES: dict[str, float | int | str] = {
    "emissivity": 0.9,
    "distance": 1.0,
    "reflected": 296.14,
    "atmosphere": 295.15,
    "humidity": 0.2,
    "R1": 16318.311,
    "B": 1415.8,
    "F": 1.25,
    "alpha1": 0.006569,
    "alpha2": 0.01262,
    "beta1": -0.002276,
    "beta2": -0.00667,
    "X": 1.9,
    "range_max": 923.15,
    "range_min": 273.15,
    "model": "FLIR E40",
    "serial": "49033158",
    "lens": "FOL18",
    "O": -7814,
    "R2": 0.0951,
    "raw_min": 8038,
    "raw_max": 60827,
    "frame_rate": 30,
}
"""The RO-70 camera-info values, used for every synthetic frame by default."""


def _header(directory_offset: int, record_length: int, frame_count: int) -> bytes:
    buf = bytearray(64)
    buf[0:4] = b"FFF\x00"
    buf[4:20] = b"UVC_ATLAS".ljust(16, b"\x00")
    struct.pack_into(">IIII", buf, 0x14, 101, directory_offset, ENTRIES, 0x20)
    struct.pack_into(">II", buf, 0x34, record_length, frame_count)
    return bytes(buf)


def _directory(info_offset: int, raw_offset: int, raw_length: int) -> bytes:
    buf = bytearray(ENTRIES * 32)
    struct.pack_into(">HHIIII", buf, 0, 0x20, 0, 113, 1, info_offset, CAMERA_INFO_LENGTH)
    struct.pack_into(">HHIIII", buf, 32, 1, 2, 101, 2, raw_offset, raw_length)
    return bytes(buf)


def camera_info(
    width: int, height: int, frame_time_s: float, values: dict[str, float | int | str]
) -> bytes:
    """A little-endian camera-info block."""
    buf = bytearray(CAMERA_INFO_LENGTH)
    struct.pack_into("<HHH", buf, 0, 2, width, height)
    floats = {
        0x20: "emissivity",
        0x24: "distance",
        0x28: "reflected",
        0x2C: "atmosphere",
        0x3C: "humidity",
        0x58: "R1",
        0x5C: "B",
        0x60: "F",
        0x70: "alpha1",
        0x74: "alpha2",
        0x78: "beta1",
        0x7C: "beta2",
        0x80: "X",
        0x90: "range_max",
        0x94: "range_min",
        0x30C: "R2",
    }
    for offset, key in floats.items():
        struct.pack_into("<f", buf, offset, float(values[key]))
    for offset, key, size in ((0xD4, "model", 32), (0x104, "serial", 16), (0x170, "lens", 32)):
        text = str(values[key]).encode("latin-1")[: size - 1]
        buf[offset : offset + len(text)] = text
    struct.pack_into("<i", buf, 0x308, int(values["O"]))
    struct.pack_into("<HH", buf, 0x310, int(values["raw_min"]), int(values["raw_max"]))
    seconds = int(frame_time_s)
    struct.pack_into("<II", buf, 0x384, seconds, round((frame_time_s - seconds) * 1000))
    struct.pack_into("<H", buf, 0x464, int(values["frame_rate"]))
    return bytes(buf)


def raw_header(width: int, height: int, counter: int) -> bytes:
    """The 32-byte header of a raw frame."""
    buf = bytearray(32)
    struct.pack_into("<HHH", buf, 0, 2, width, height)
    struct.pack_into("<HH", buf, 12, width - 1, height - 1)
    struct.pack_into("<H", buf, 18, 2)
    struct.pack_into("<HH", buf, 24, counter % 65536, 4)
    return bytes(buf)


def jpegls(counts: NDArray[np.uint16]) -> bytes:
    """The counts as a lossless JPEG-LS stream (needs imagecodecs, the ``jpegls`` extra)."""
    import imagecodecs  # noqa: PLC0415 (the jpegls extra)

    return bytes(imagecodecs.jpegls_encode(np.ascontiguousarray(counts, dtype=np.uint16)))


def record(
    counts: NDArray[np.uint16],
    counter: int,
    frame_time_s: float,
    *,
    first: bool,
    frame_count: int,
    values: dict[str, float | int | str] | None = None,
    compressed: bool = False,
) -> bytes:
    """One complete record holding ``counts``; ``compressed`` stores them as JPEG-LS.

    How Atlas lays out a compressed record has not been seen (no compressed
    recording exists); this writer keeps the uncompressed layout and puts the
    JPEG-LS stream where the counts would be.
    """
    height, width = counts.shape
    directory_offset = FIRST_DIRECTORY_OFFSET if first else LATER_DIRECTORY_OFFSET
    info_offset = directory_offset + ENTRIES * 32
    raw_offset = info_offset + CAMERA_INFO_LENGTH
    payload = jpegls(counts) if compressed else np.ascontiguousarray(counts, dtype="<u2").tobytes()
    raw_length = 32 + len(payload)
    length = raw_offset + raw_length
    body = bytearray(length)
    body[0:64] = _header(directory_offset, length, frame_count if first else 0)
    body[directory_offset:info_offset] = _directory(info_offset, raw_offset, raw_length)
    body[info_offset:raw_offset] = camera_info(
        width, height, frame_time_s, values or CAMERA_INFO_VALUES
    )
    body[raw_offset : raw_offset + 32] = raw_header(width, height, counter)
    body[raw_offset + 32 :] = payload
    return bytes(body)


def write_csq(
    path: Path,
    frames: int,
    counts: Callable[[int], NDArray[np.uint16]],
    counters: Sequence[int],
    frame_times_s: Sequence[float],
    values: dict[str, float | int | str] | None = None,
    *,
    compressed: bool = False,
) -> list[int]:
    """Write ``frames`` records and return the byte offset of each."""
    offsets = []
    with path.open("wb") as fh:
        for i in range(frames):
            offsets.append(fh.tell())
            fh.write(
                record(
                    counts(i),
                    counters[i],
                    frame_times_s[i],
                    first=i == 0,
                    frame_count=frames,
                    values=values,
                    compressed=compressed,
                )
            )
    return offsets
