"""Compare a direct read of a bundle .csq with the FLIR File Science SDK.

Run from the capa-tools environment (the only place the SDK wheel installs):

    cd ~/Documents/git/capa-tools && .venv/bin/python <this file> <bundle>/video/ir_cam0.csq

Checks, on a spread of frames: raw counts, frame time, the factory constants,
and the SDK's factory temperature against the standard FLIR formula evaluated
from the constants stored in each frame header.

File layout found (FLIR Atlas 2.19.0, compression off, E40 320x240):
  frame 0 starts at byte 0 and is 182164 bytes long; every later frame is
  157164 bytes. Each frame is one "FFF" record: 64-byte big-endian header,
  a record directory, a camera-info record (type 0x20, 2476 bytes,
  little-endian fields) and a raw-data record (type 1: 32-byte header then
  320*240 little-endian uint16 counts).
"""

from __future__ import annotations

import datetime
import os
import struct
import sys
import time

import fnv
import fnv.file
import numpy as np

PATH = sys.argv[1]
FIRST, STRIDE = 182164, 157164
H, W = 240, 320

fh = open(PATH, "rb")


def base(i: int) -> int:
    return 0 if i == 0 else FIRST + (i - 1) * STRIDE


def records(i: int) -> dict[int, bytes]:
    b = base(i)
    fh.seek(b)
    head = fh.read(64)
    assert head[:4] == b"FFF\0", i
    _version, dir_offset, n = struct.unpack(">III", head[20:32])
    fh.seek(b + dir_offset)
    directory = fh.read(32 * n)
    out = {}
    for k in range(n):
        typ, _sub, _ver, _idx, off, length = struct.unpack(">HHIIII", directory[32 * k : 32 * k + 20])
        if typ:
            fh.seek(b + off)
            out[typ] = fh.read(length)
    return out


def counts(i: int) -> np.ndarray:
    r = records(i)[1]
    _order, w, h = struct.unpack("<HHH", r[:6])
    return np.frombuffer(r[32 : 32 + w * h * 2], dtype="<u2").reshape(h, w)


def camera_info(i: int) -> dict:
    ci = records(i)[0x20]

    def g(fmt: str, off: int):
        return struct.unpack("<" + fmt, ci[off : off + struct.calcsize(fmt)])[0]

    return dict(
        eps=g("f", 0x20), dist=g("f", 0x24), trefl=g("f", 0x28), tatm=g("f", 0x2C), rh=g("f", 0x3C),
        R1=g("f", 0x58), B=g("f", 0x5C), F=g("f", 0x60),
        a1=g("f", 0x70), a2=g("f", 0x74), b1=g("f", 0x78), b2=g("f", 0x7C), X=g("f", 0x80),
        range_max_k=g("f", 0x90), range_min_k=g("f", 0x94),
        model=ci[0xD4:0xF4].split(b"\0")[0].decode(), serial=ci[0x104:0x114].split(b"\0")[0].decode(),
        lens=ci[0x170:0x190].split(b"\0")[0].decode(),
        O=g("i", 0x308), R2=g("f", 0x30C), raw_min=g("H", 0x310), raw_max=g("H", 0x312),
        t_unix=g("I", 0x384) + g("I", 0x388) / 1000.0, fps=g("H", 0x464),
    )


def formula_temperature(s: np.ndarray, c: dict) -> np.ndarray:
    tc = c["tatm"] - 273.15
    h2o = c["rh"] * np.exp(1.5587 + 0.06939 * tc - 0.00027816 * tc**2 + 0.00000068455 * tc**3)
    tau = c["X"] * np.exp(-np.sqrt(c["dist"]) * (c["a1"] + c["b1"] * np.sqrt(h2o))) + (1 - c["X"]) * np.exp(
        -np.sqrt(c["dist"]) * (c["a2"] + c["b2"] * np.sqrt(h2o))
    )

    def signal(t):
        return c["R1"] / (c["R2"] * (np.exp(c["B"] / t) - c["F"])) - c["O"]

    s_obj = (s.astype(float) - (1 - c["eps"]) * tau * signal(c["trefl"]) - (1 - tau) * signal(c["tatm"])) / (c["eps"] * tau)
    return c["B"] / np.log(c["R1"] / (c["R2"] * (s_obj + c["O"])) + c["F"])


n_by_size = 1 + (os.path.getsize(PATH) - FIRST) // STRIDE
im = fnv.file.ImagerFile(PATH)
print(f"frames: by file size {n_by_size}, SDK {im.num_frames}; has_nuc {im.has_nuc}, has_bp {im.has_bp}")
c0 = camera_info(0)
print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in c0.items()})

rng = np.random.default_rng(0)
idx = sorted({0, 1, 2, n_by_size // 2, n_by_size - 2, *rng.integers(0, n_by_size - 1, 300).tolist()})

im.unit = fnv.Unit.COUNTS
worst = 0
for flag in (True, False):
    im.apply_nuc = flag
    im.apply_bp = flag
    for i in idx:
        im.get_frame(i)
        a = np.asarray(im.final).reshape(H, W).astype(np.int64)
        worst = max(worst, int(np.abs(a - counts(i).astype(np.int64)).max()))
print(f"counts: max |SDK - direct| over {len(idx)} frames = {worst}")

dt_worst = 0.0
for i in idx[:60]:
    im.get_frame(i)
    s = [e for e in im.frame_info if e["name"] == "Time"][0]["value"]
    doy, hh, mm_, ss = s.split(":")
    t_sdk = (int(doy) - 1) * 86400 + int(hh) * 3600 + int(mm_) * 60 + float(ss)
    d = datetime.datetime.fromtimestamp(camera_info(i)["t_unix"], datetime.UTC)
    t_dir = (d.timetuple().tm_yday - 1) * 86400 + d.hour * 3600 + d.minute * 60 + d.second + d.microsecond / 1e6
    dt_worst = max(dt_worst, abs(t_sdk - t_dir))
print(f"frame time: max |SDK - direct| = {dt_worst} s")

im.unit = fnv.Unit.TEMPERATURE_FACTORY
im.temp_type = fnv.TempType.KELVIN
for i in (0, 20000, 50000, 70000, n_by_size - 2):
    im.get_frame(i)
    t_sdk = np.asarray(im.final, dtype=float).reshape(H, W)
    t_own = formula_temperature(counts(i), camera_info(i))
    print(f"factory temperature frame {i}: {np.nanmin(t_sdk):.2f}..{np.nanmax(t_sdk):.2f} K, max |SDK - formula| {np.nanmax(np.abs(t_sdk - t_own)):.8f} K")

keys = ("R1", "R2", "B", "F", "O", "a1", "a2", "b1", "b2", "X", "range_max_k", "range_min_k")
print("constants identical first / middle / last:", all(camera_info(i)[k] == c0[k] for i in (1, n_by_size // 2, n_by_size - 2) for k in keys))

im.unit = fnv.Unit.COUNTS
t0 = time.perf_counter()
for i in range(40000, 40300):
    im.get_frame(i)
    _ = np.asarray(im.final)
t_sdk = time.perf_counter() - t0
mm = np.memmap(PATH, dtype=np.uint8, mode="r")
t0 = time.perf_counter()
for i in range(40000, 40300):
    b = base(i) + 3532 + 32
    _ = np.frombuffer(mm[b : b + H * W * 2], dtype="<u2").copy()
print(f"300 frames: SDK {t_sdk:.3f} s, direct {time.perf_counter() - t0:.3f} s")
