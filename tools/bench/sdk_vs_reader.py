"""Compare capa_analyze's IR reader with the FLIR File Science SDK.

The SDK installs only in the capa-tools environment (Linux, Python 3.12), so
the check runs in two steps, on the frames ``sdk_vs_direct.py`` uses (frames
0, 1, 2, the middle, the second last and 300 drawn with seed 0):

1. In this repository, write the reader's counts, counters and frame times:

       uv run python tools/bench/sdk_vs_reader.py dump <bundle> out.npz

2. In capa-tools, read the same frames with the SDK and compare:

       cd ../capa-tools && .venv/bin/python <this file> compare <bundle> out.npz

Counts must match exactly, the camera counter must equal the SDK's
FrameNumber, and the frame times must agree.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def frames_used(n_physical: int) -> list[int]:
    """The frames of sdk_vs_direct.py."""
    rng = np.random.default_rng(0)
    drawn = rng.integers(0, n_physical - 1, 300).tolist()
    return sorted({0, 1, 2, n_physical // 2, n_physical - 2, *drawn})


def dump(bundle: Path, out: Path) -> None:
    from capa_analyze.bundle import Run
    from capa_analyze.ir.sources import CsqRawSource

    cam = Run.open(bundle).camera("ir_cam0")
    clock = cam.clock()
    assert cam.container is not None
    with CsqRawSource.open(cam.container, (clock.frame_idx, clock.t_ns), sidecar=cam.meta()) as src:
        idx = frames_used(src.index.n_physical)
        counts = np.stack([src.counts(i) for i in idx])
        counters = np.array([src.layout.counters[i] for i in idx])
        times = []
        for i in idx[:60]:
            header = src.camera_header(i)
            assert header is not None
            times.append(header.frame_time_s)
        np.savez_compressed(
            out,
            frames=np.array(idx),
            counts=counts,
            counters=counters,
            frame_time_s=np.array(times),
            n_physical=src.index.n_physical,
        )
    print(f"wrote {len(idx)} frames of {src.index.n_physical} to {out}")


def compare(bundle: Path, reader_out: Path) -> int:
    import datetime

    import fnv
    import fnv.file

    data = np.load(reader_out)
    im = fnv.file.ImagerFile(str(bundle / "video" / "ir_cam0.csq"))
    print(f"frames: SDK {im.num_frames}, reader {int(data['n_physical'])}")
    im.unit = fnv.Unit.COUNTS
    worst = 0
    counter_bad = 0
    time_worst = 0.0
    for flag in (True, False):
        im.apply_nuc = flag
        im.apply_bp = flag
        for k, i in enumerate(data["frames"].tolist()):
            im.get_frame(i)
            h, w = data["counts"].shape[1:]
            sdk = np.asarray(im.final).reshape(h, w).astype(np.int64)
            worst = max(worst, int(np.abs(sdk - data["counts"][k].astype(np.int64)).max()))
            info = {e["name"]: e["value"] for e in im.frame_info}
            counter_bad += int(int(info["FrameNumber"]) != int(data["counters"][k]))
            if flag and k < data["frame_time_s"].shape[0]:
                doy, hh, mm, ss = info["Time"].split(":")
                t_sdk = (int(doy) - 1) * 86400 + int(hh) * 3600 + int(mm) * 60 + float(ss)
                d = datetime.datetime.fromtimestamp(float(data["frame_time_s"][k]), datetime.UTC)
                t_own = (
                    (d.timetuple().tm_yday - 1) * 86400
                    + d.hour * 3600
                    + d.minute * 60
                    + d.second
                    + d.microsecond / 1e6
                )
                time_worst = max(time_worst, abs(t_sdk - t_own))
    n = len(data["frames"])
    print(f"counts: max |SDK - reader| over {n} frames, corrections on and off = {worst}")
    print(f"counter vs SDK FrameNumber: {counter_bad} disagreements")
    print(f"frame time: max |SDK - reader| = {time_worst:.6f} s")
    ok = worst == 0 and counter_bad == 0 and time_worst < 1e-3
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("dump", "compare"):
        sys.exit(__doc__)
    if sys.argv[1] == "dump":
        dump(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit(compare(Path(sys.argv[2]), Path(sys.argv[3])))
