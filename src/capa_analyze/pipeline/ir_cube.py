"""A decimated cube of object-temperature images, for the composite video.

Architecture section 9.4's decimated cube, as production's video image cache
(``capa_video_ir_cache.py``) made it: for each step of ``1 / rate_hz`` (2 Hz
by default) from the first to the last timed frame, the timed frame at or
before that time, block-averaged 2 × 2 (the camera's native 160 × 120 from the
displayed 320 × 240) and converted pixel by pixel to object temperature, each
pixel with its own ε(T), with that frame's background from the revision
(:mod:`capa_analyze.pipeline.ir_images`). Frames are placed by their clock
rows, never by the nominal frame rate.

The cube is stored as ``uint16`` steps of 0.02 K above 200 K (0 means no
value) in the project's disposable cache, named by the run revision it came
from: a revision never changes, so neither does its cube. RO-70 at 2 Hz is
5 400 images, about 200 MB.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError
from capa_analyze.methods.stats.cube import (
    OFFSET_K,
    SCALE_K,
    block_mean,
    choose_frames,
    decode,
    encode,
)
from capa_analyze.pipeline.ir_images import PixelRetrieval, pixel_retrieval
from capa_analyze.pipeline.process import PRODUCT
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import Revision
from capa_analyze.pipeline.sources import open_ir

CUBE_VERSION = 2
Report = Callable[[int, int, str], None]


@dataclass(frozen=True)
class IrCube:
    """Object-temperature images at a fixed rate.

    Attributes:
        time_s: Exposure time of each image's frame, s.
        frame: Its physical frame number.
        steps: ``(n, h, w)`` uint16; kelvin = ``OFFSET_K + SCALE_K * steps``, 0 = none.
        block: Pixels averaged along each side (2: 320 × 240 → 160 × 120).
    """

    time_s: NDArray[np.float64]
    frame: NDArray[np.int64]
    steps: NDArray[np.uint16]
    block: int = 2

    def __len__(self) -> int:
        return int(self.time_s.size)

    def kelvin(self, i: int) -> NDArray[np.float32]:
        """Image ``i`` in kelvin, NaN where it has no value."""
        return decode(self.steps[i])

    def at(self, t_s: float, hold_s: float = 0.3) -> int | None:
        """The last image at or before ``t_s + hold_s``, or None before the first."""
        i = int(np.searchsorted(self.time_s, t_s + hold_s, side="right")) - 1
        return i if i >= 0 else None


def build_cube(
    run: Run,
    revision: Revision,
    *,
    rate_hz: float = 2.0,
    block: int = 2,
    retrieval: PixelRetrieval | None = None,
    cache_dir: Path | None = None,
    report: Report | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> IrCube:
    """Read the cube's frames from the IR file and convert them.

    Raises:
        CapaAnalyzeError: The revision has no per-frame temperature.
        JobCancelledError: ``cancelled`` returned True.
    """
    if PRODUCT not in revision.manifest.get("files", {}):
        raise CapaAnalyzeError(f"Revision {revision.rev_id} has no IR frames; process the run.")
    table = revision.table(PRODUCT)
    if "eps" not in table.columns:
        raise CapaAnalyzeError(f"Revision {revision.rev_id} has no back-face temperature.")
    retrieval = retrieval or pixel_retrieval(run, revision)
    frames, times = choose_frames(
        table["frame"].to_numpy().astype(np.int64), table["time_s"].to_numpy(), rate_hz
    )
    rows = {int(f): i for i, f in enumerate(table["frame"].to_numpy())}
    background = table["background_k"].to_numpy()
    camera = Recipe.from_toml(revision.text("recipe.resolved.toml")).ir.camera
    source = open_ir(run, camera, cache_dir)
    try:
        h, w = source.shape
        steps = np.zeros((frames.size, h // block, w // block), dtype=np.uint16)
        done = 0
        for stack in source.blocks(frames, 64):
            means = block_mean(stack, block)
            for j in range(len(stack)):
                row = rows[int(frames[done + j])]
                if np.isfinite(background[row]):
                    kelvin, _ = retrieval.own_emissivity(means[j], float(background[row]))
                    steps[done + j] = encode(kelvin)
            done += len(stack)
            if report is not None:
                report(done, int(frames.size), "IR images for the video")
            if cancelled is not None and cancelled():
                raise JobCancelledError("IR images cancelled")
    finally:
        source.close()
    return IrCube(times.astype(np.float64), frames, steps, block)


def cube_path(cache_dir: Path, revision: Revision, rate_hz: float, block: int) -> Path:
    """Where a revision's cube is kept in a cache folder."""
    tag = f"{revision.run.run_id}|{revision.rev_id}|{rate_hz}|{block}|{CUBE_VERSION}"
    digest = hashlib.sha256(tag.encode()).hexdigest()[:16]
    return cache_dir / "ir_cube" / f"{revision.run.run_id}_{digest}.npz"


def load_or_build(
    run: Run,
    revision: Revision,
    cache_dir: Path | None,
    *,
    rate_hz: float = 2.0,
    block: int = 2,
    report: Report | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> IrCube:
    """The revision's cube from the cache, else built (and kept when there is a cache)."""
    path = None if cache_dir is None else cube_path(cache_dir, revision, rate_hz, block)
    if path is not None and path.is_file():
        with np.load(path) as data:
            return IrCube(data["time_s"], data["frame"], data["steps"], int(data["block"]))
    cube = build_cube(
        run,
        revision,
        rate_hz=rate_hz,
        block=block,
        cache_dir=cache_dir,
        report=report,
        cancelled=cancelled,
    )
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial.npz")
        np.savez(tmp, time_s=cube.time_s, frame=cube.frame, steps=cube.steps, block=block)
        os.replace(tmp, path)
    return cube


__all__ = [
    "CUBE_VERSION",
    "OFFSET_K",
    "SCALE_K",
    "IrCube",
    "block_mean",
    "build_cube",
    "choose_frames",
    "cube_path",
    "encode",
    "load_or_build",
]
