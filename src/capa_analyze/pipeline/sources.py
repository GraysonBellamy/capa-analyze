"""Join a bundle's camera description to an IR frame source.

``ir`` opens a file from a path and a clock; ``bundle`` describes the files.
This is where the two meet.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

from capa_analyze.bundle import Run
from capa_analyze.bundle.integrity import read_repack, read_seal
from capa_analyze.core.errors import BundleError, BundleFileMissingError
from capa_analyze.ir.index import WalkProgress, first_record_compressed
from capa_analyze.ir.sources import CsqJpegLsSource, CsqRawSource, FrameSource, PackedSource


def index_cache_key(run: Run, camera: str) -> str | None:
    """Cache key for a camera's frame index: its seal entry, so a moved copy reuses it."""
    cam = run.camera(camera)
    seal = read_seal(run.path) or {}
    entry = seal.get(cam.container_rel)
    if entry is None or cam.container is None or not cam.container.is_file():
        return None
    size = cam.container.stat().st_size
    return hashlib.sha256(f"{entry}|{size}".encode()).hexdigest()[:32]


def packed_copy(run: Run, camera: str = "ir_cam0") -> Path | None:
    """The packed copy of a camera's IR file that ``repack.json`` names, if it is there."""
    cam = run.camera(camera)
    rel = read_repack(run.path).get(cam.container_rel)
    if rel is None:
        return None
    path = Path(rel) if Path(rel).is_absolute() else run.path / rel
    return path if path.is_file() else None


def open_ir(
    run: Run,
    camera: str = "ir_cam0",
    cache_dir: Path | None = None,
    progress: WalkProgress | None = None,
    cancelled: Callable[[], bool] | None = None,
    *,
    packed: Path | None = None,
) -> FrameSource:
    """Open the frames of one IR camera of a run.

    The original ``.csq`` is read when it is there (the faster read); a run
    whose original was replaced by a packed copy is read from that copy, with
    the same frame index and counts. An Atlas-compressed ``.csq`` (its first
    frame is a JPEG-LS stream) is read with the ``jpegls`` extra, as raw counts
    only until qualified.

    Args:
        run: The run.
        camera: The IR camera.
        cache_dir: Folder for the frame index cache (raw files only).
        progress: Called while walking a raw file.
        cancelled: Polled while walking a raw file.
        packed: Read this packed copy instead (one made with ``ir pack --out``,
            or the bundle's own to compare the two reads).

    Raises:
        KeyError: The run has no such camera.
        BundleError: The camera is not an IR camera or did not record.
        BundleFileMissingError: Its file (and any packed copy) or its frame
            clock is missing.
        IrFormatError: The file cannot be read.
        MissingCapabilityError: The file is compressed and the ``jpegls`` extra
            is not installed.
    """
    cam = run.camera(camera)
    if cam.kind != "ir":
        raise BundleError(f"camera {camera} is a {cam.kind} camera, not an IR camera")
    if not cam.recorded or cam.container is None:
        raise BundleError(f"camera {camera} did not record in this run")
    if packed is None and not cam.container.is_file():
        packed = packed_copy(run, camera)
        if packed is None:
            raise BundleFileMissingError(f"the IR file of {camera} is missing: {cam.container}")
    clock = cam.clock()
    if packed is not None:
        return PackedSource.open(
            packed, (clock.frame_idx, clock.t_ns), sidecar=cam.meta(), camera=camera
        )
    meta = cam.meta()
    # The records decide how to read; the sidecar's flag only feeds the profile check.
    opener = CsqJpegLsSource.open if first_record_compressed(cam.container) else CsqRawSource.open
    return opener(
        cam.container,
        (clock.frame_idx, clock.t_ns),
        sidecar=meta,
        camera=camera,
        cache_dir=cache_dir,
        cache_key=index_cache_key(run, camera),
        progress=progress,
        cancelled=cancelled,
    )
