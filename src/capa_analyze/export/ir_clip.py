"""An IR clip: the frames of a time window, as HDF5 or as a ``.csq``.

- **HDF5** (``<run_id>_ir_<start>-<end>s.h5``): ``/counts`` (frames, height,
  width) uint16 raw counts with bitshuffle + zstd, ``/frame`` (the physical
  frame numbers), ``/t_s`` (run time of each frame's clock row), ``/counter``
  (the camera's frame counter), and attributes with the run, the camera, the
  first frame's constants, the window and the source file's seal entry.
  Counts only: a temperature needs the registry's calibration.
- **csq** (``<run_id>_ir_<start>-<end>s.csq``): each frame's record copied
  byte for byte from the original (or rebuilt from the packed copy, which
  gives the same bytes). Every record is self-contained, but the clip's first
  record has a later record's short header, so whether FLIR's software opens
  it is not verified.

Only frames with a clock row are taken.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
from numpy.typing import NDArray

from capa_analyze import __version__
from capa_analyze.bundle import Run
from capa_analyze.bundle.integrity import read_seal
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.time import NS_PER_S
from capa_analyze.ir.sources import CsqRawSource, FrameSource, PackedSource
from capa_analyze.pipeline.sources import open_ir

FORMATS = ("h5", "csq")


def clip_frames(source: FrameSource, start_s: float, end_s: float) -> NDArray[np.int64]:
    """Physical frames whose clock row lies in ``[start_s, end_s]`` (run seconds)."""
    timed = source.index.timed
    t = source.index.t_ns[timed] / NS_PER_S
    return np.asarray(timed[(t >= start_s) & (t <= end_s)], dtype=np.int64)


def _record_end(source: CsqRawSource | PackedSource, i: int) -> int:
    lay = source.layout
    if i + 1 < lay.n_records:
        return int(lay.record_offsets[i + 1])
    return lay.file_size - lay.tail_bytes


def record_bytes(source: FrameSource, i: int) -> bytes:
    """The bytes of physical frame ``i``'s record, as in the original file."""
    if isinstance(source, CsqRawSource):
        start = int(source.layout.record_offsets[i])
        with source.path.open("rb") as fh:
            fh.seek(start)
            return fh.read(_record_end(source, i) - start)
    if isinstance(source, PackedSource):
        nbytes = source.shape[0] * source.shape[1] * 2
        pix_end = int(source.layout.pixel_offsets[i]) + nbytes
        after = _record_end(source, i) - pix_end
        suffix = source.packed.segments(i + 1, i + 2)[0][:after] if after else b""
        counts = source.counts(i).astype("<u2").tobytes()
        return source.packed.record_prefix(i) + counts + suffix
    raise CapaAnalyzeError("a .csq clip needs an uncompressed or packed IR file")


def _name(run: Run, start_s: float, end_s: float, fmt: str) -> str:
    return f"{run.run_id}_ir_{start_s:g}-{end_s:g}s.{fmt}"


def write_clip(
    run: Run,
    folder: Path,
    start_s: float,
    end_s: float,
    *,
    fmt: str = "h5",
    camera: str = "ir_cam0",
    cache_dir: Path | None = None,
) -> Path:
    """Write the frames of ``[start_s, end_s]`` (run seconds) as a clip.

    Raises:
        CapaAnalyzeError: An unknown format, an empty window, or a ``.csq`` clip
            of a compressed file.
    """
    if fmt not in FORMATS:
        raise CapaAnalyzeError(f"unknown clip format {fmt!r}; known: {', '.join(FORMATS)}")
    if end_s <= start_s:
        raise CapaAnalyzeError("the clip's end must be after its start")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / _name(run, start_s, end_s, fmt)
    with open_ir(run, camera, cache_dir) as source:
        frames = clip_frames(source, start_s, end_s)
        if frames.size == 0:
            raise CapaAnalyzeError(f"no IR frame has a clock row between {start_s} and {end_s} s")
        if fmt == "csq":
            with path.open("wb") as out:
                for i in frames:
                    out.write(record_bytes(source, int(i)))
            return path
        h, w = source.shape
        seal = read_seal(run.path) or {}
        cam = run.camera(camera)
        with h5py.File(path, "w") as f:
            counts = f.create_dataset(
                "counts",
                shape=(frames.size, h, w),
                dtype=np.uint16,
                chunks=(min(32, frames.size), h, w),
                **hdf5plugin.Bitshuffle(cname="zstd", clevel=5),
            )
            for k, block in enumerate(source.blocks(frames, 32)):
                counts[k * 32 : k * 32 + len(block)] = block
            f.create_dataset("frame", data=frames)
            f.create_dataset("t_s", data=source.index.t_ns[frames] / NS_PER_S)
            if source.index.counter is not None:
                f.create_dataset("counter", data=source.index.counter[frames])
            f.attrs.update(
                {
                    "run_id": run.run_id,
                    "camera": camera,
                    "start_s": start_s,
                    "end_s": end_s,
                    "units": "raw camera counts",
                    "source_file": cam.container_rel,
                    "source_sha256": seal.get(cam.container_rel, ""),
                    "constants": json.dumps(asdict(source.header)) if source.header else "null",
                    "tool": f"capa-analyze {__version__}",
                    "note": "Counts only; a temperature needs the instrument registry's calibration.",
                }
            )
    return path


__all__ = ["FORMATS", "clip_frames", "record_bytes", "write_clip"]
