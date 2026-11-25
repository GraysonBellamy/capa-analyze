"""Packing a run's IR file, restoring it and checking it.

``pack_ir`` is the one operation that writes into a sealed bundle:

1. Refuse a bundle without a seal, an IR file the seal does not list, or a
   file that is missing; check the free space.
2. Pack the original into ``<name>.irpack.h5.partial``, hashing it in the same
   read. A source that fails its own seal entry is never packed.
3. Rebuild the original bytes from the partial file in a stream and compare
   their SHA-256 with the seal entry.
4. Rename the partial file and record the pack in ``repack.json`` at the
   bundle root.
5. Only with ``replace``: delete the original.

A cancelled or failed pack removes the partial file and leaves the original
untouched; a partial file left by a killed process is removed by the next
pack. ``manifest.json`` and ``manifest.sha256`` are never edited. With
``out_dir`` the packed file and its record go to ``out_dir/<run_id>/``
instead, and the bundle is not written at all.

``unpack_ir`` restores the original (checked against the seal before it takes
its name); ``verify_packed`` repeats step 3; ``ir_info`` describes a camera's
files and pack state.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from capa_analyze import __version__
from capa_analyze.app.settings import user_name
from capa_analyze.bundle import Run
from capa_analyze.bundle.integrity import hash_file, read_repack_entries, read_seal
from capa_analyze.bundle.layout import REPACK, refuse_inside_bundle
from capa_analyze.bundle.video import CameraInfo
from capa_analyze.core.errors import BundleError, BundleFileMissingError, IrFormatError
from capa_analyze.ir import pack as irpack
from capa_analyze.ir.index import walk_cached
from capa_analyze.pipeline.revision import write_atomic

REPACK_FORMAT = "capa-analyze repack"
REPACK_VERSION = 1

StepProgress = Callable[[str, int, int], None]
"""``progress(step, bytes_done, bytes_total)``; steps are ``pack``, ``check``, ``restore``."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class PackOutcome:
    """What a pack did.

    Attributes:
        run_id: The run.
        camera: The camera.
        original: The original file.
        packed: The packed file.
        record: The ``repack.json`` entry written.
        record_path: Where the entry was written.
        seconds: Wall time, s.
        replaced: True when the original was deleted.
        stale_partial: True when a partial file from an interrupted pack was removed.
        already_packed: True when the file was packed before and only checked.
    """

    run_id: str
    camera: str
    original: Path
    packed: Path
    record: dict[str, Any]
    record_path: Path
    seconds: float
    replaced: bool
    stale_partial: bool = False
    already_packed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Plain data for ``--json``."""
        return {
            "run_id": self.run_id,
            "camera": self.camera,
            "original": str(self.original),
            "packed": str(self.packed),
            "record_path": str(self.record_path),
            "seconds": round(self.seconds, 1),
            "replaced": self.replaced,
            "stale_partial_removed": self.stale_partial,
            "already_packed": self.already_packed,
            "record": self.record,
        }


@dataclass(frozen=True, slots=True)
class _Target:
    run: Run
    camera: CameraInfo
    rel: str
    original: Path
    seal_entry: str
    entries: list[dict[str, Any]] = field(default_factory=list)


def _target(run: Run, camera: str) -> _Target:
    cam = run.camera(camera)
    if cam.kind != "ir":
        raise BundleError(f"camera {camera} is a {cam.kind} camera, not an IR camera")
    if not cam.recorded or cam.container is None:
        raise BundleError(f"camera {camera} did not record in this run")
    if cam.external:
        raise BundleError(
            f"the IR file of {camera} lies outside the bundle ({cam.container}); only files "
            "inside a sealed bundle are packed"
        )
    seal = read_seal(run.path)
    if seal is None:
        raise BundleError(
            f"{run.run_id} is not sealed (no manifest.sha256); only sealed bundles are packed"
        )
    entry = seal.get(cam.container_rel)
    if entry is None:
        raise BundleError(f"the seal of {run.run_id} does not list {cam.container_rel}")
    return _Target(run, cam, cam.container_rel, cam.container, entry, read_repack_entries(run.path))


def _entry_for(entries: list[dict[str, Any]], rel: str) -> dict[str, Any] | None:
    for e in entries:
        if e.get("original", {}).get("path") == rel:
            return e
    return None


def _write_repack(root: Path, entries: list[dict[str, Any]]) -> Path:
    path = root / REPACK
    if not entries:
        path.unlink(missing_ok=True)
        return path
    data = {"format": REPACK_FORMAT, "version": REPACK_VERSION, "entries": entries}
    write_atomic(path, json.dumps(data, indent=2) + "\n")
    return path


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _check_free(folder: Path, needed: int, what: str) -> None:
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise BundleError(
            f"{what} needs about {needed / 1e9:.1f} GB free in {folder}; there are "
            f"{free / 1e9:.1f} GB. Free some space or choose another folder."
        )


def _restore_check(
    packed: Path,
    expected: str,
    progress: StepProgress | None,
    cancelled: Callable[[], bool] | None,
    step: str = "check",
) -> tuple[str, int]:
    def report(done: int, total: int) -> None:
        if progress is not None:
            progress(step, done, total)

    with irpack.PackedFile(packed) as pf:
        digest, size = pf.restore(None, report, cancelled)
    if digest != expected:
        raise IrFormatError(
            f"the bytes rebuilt from {packed.name} do not match the seal (SHA-256 {digest}, "
            f"sealed {expected})"
        )
    return digest, size


def pack_ir(
    path: str | Path | Run,
    camera: str = "ir_cam0",
    *,
    out_dir: Path | None = None,
    replace: bool = False,
    operator: str | None = None,
    cache_dir: Path | None = None,
    progress: StepProgress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> PackOutcome:
    """Pack a run's IR file and check the packed copy against the seal.

    Args:
        path: The bundle folder, or an open run.
        camera: The IR camera.
        out_dir: Write the packed file and its record to ``out_dir/<run_id>/``
            instead of beside the original; the bundle is not written.
        replace: Delete the original once the packed copy has been checked.
            Not allowed with ``out_dir``. On a bundle packed before, the packed
            copy is checked again first.
        operator: Who packs it; default the login name.
        cache_dir: Folder for the frame index cache.
        progress: Called with the step, bytes done and bytes total.
        cancelled: Polled while reading; True stops and removes the partial file.

    Raises:
        BundleError: The bundle is not sealed, the seal does not list the file,
            the file is already packed (without ``replace``), the target exists,
            or there is not enough space.
        BundleFileMissingError: The IR file is missing.
        IrFormatError: The original fails its seal, or the rebuilt bytes do not
            match it.
        JobCancelledError: ``cancelled`` returned True.
    """
    started = time.monotonic()
    run = path if isinstance(path, Run) else Run.open(Path(path))
    t = _target(run, camera)
    if replace and out_dir is not None:
        raise BundleError(
            "--replace deletes the original from the bundle, so the packed copy must be in the "
            "bundle too; pack without --out"
        )
    existing = _entry_for(t.entries, t.rel)
    if existing is not None and out_dir is None:
        return _pack_again(t, existing, replace, started, progress, cancelled)
    if not t.original.is_file():
        raise BundleFileMissingError(
            f"the IR file of {camera} is missing: the manifest records {t.rel}, but the bundle "
            "does not hold it"
        )
    if out_dir is None:
        folder = t.original.parent
        record_root = run.path
    else:
        refuse_inside_bundle(out_dir, "A packed copy made with --out")
        folder = Path(out_dir).expanduser().absolute() / run.run_id
        folder.mkdir(parents=True, exist_ok=True)
        record_root = folder
    target = folder / irpack.packed_name(t.original.name)
    partial = target.with_name(target.name + irpack.PARTIAL)
    if target.exists():
        raise BundleError(
            f"{target} already exists; check it with ir verify, or remove it to pack again"
        )
    stale = partial.exists()
    partial.unlink(missing_ok=True)
    size = t.original.stat().st_size
    _check_free(folder, irpack.estimate_packed_size(size), f"Packing {t.original.name}")

    def report(done: int, total: int) -> None:
        if progress is not None:
            progress("pack", done, total)

    try:
        layout = walk_cached(t.original, cache_dir, cancelled=cancelled)
        sha = irpack.pack(
            t.original,
            partial,
            layout,
            tool=f"capa-analyze {__version__}",
            progress=report,
            cancelled=cancelled,
        )
        if sha != t.seal_entry:
            raise IrFormatError(
                f"{t.rel} fails its seal (SHA-256 {sha}, sealed {t.seal_entry}); a file that "
                "fails its seal is never packed. Run capa-analyze verify --full."
            )
        _restore_check(partial, t.seal_entry, progress, cancelled)
        packed_sha = hash_file(partial)
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    info = irpack.read_info(target)
    record: dict[str, Any] = {
        "original": {"path": t.rel, "size": size, "sha256": t.seal_entry},
        "packed": {
            "path": _relative(target, run.path),
            "size": info.packed_size,
            "sha256": packed_sha,
        },
        "format": irpack.FORMAT,
        "format_version": irpack.FORMAT_VERSION,
        "frames": info.frames,
        "tool": f"capa-analyze {__version__}",
        "packed_utc": _now(),
        "operator": operator or user_name(),
        "verification": {
            "method": "original rebuilt from the packed file; SHA-256 compared with the seal",
            "result": "passed",
            "verified_utc": _now(),
        },
        "replaced": False,
    }
    if out_dir is None:
        entries = [e for e in t.entries if e is not existing] + [record]
    else:
        record["bundle"] = str(run.path)
        entries = [record]
    record_path = _write_repack(record_root, entries)
    if replace:
        record = _replace(t, entries, record)
    return PackOutcome(
        run_id=run.run_id,
        camera=camera,
        original=t.original,
        packed=target,
        record=record,
        record_path=record_path,
        seconds=time.monotonic() - started,
        replaced=replace,
        stale_partial=stale,
    )


def _packed_path(t: _Target, entry: dict[str, Any]) -> Path:
    rel = entry.get("packed", {}).get("path")
    if not isinstance(rel, str):
        raise BundleError(f"{REPACK} of {t.run.run_id} names no packed file for {t.rel}")
    p = Path(rel)
    return p if p.is_absolute() else t.run.path / rel


def _replace(t: _Target, entries: list[dict[str, Any]], record: dict[str, Any]) -> dict[str, Any]:
    updated = {**record, "replaced": True, "replaced_utc": _now()}
    new_entries = [updated if e is record else e for e in entries]
    _write_repack(t.run.path, new_entries)
    t.original.unlink()
    return updated


def _pack_again(
    t: _Target,
    entry: dict[str, Any],
    replace: bool,
    started: float,
    progress: StepProgress | None,
    cancelled: Callable[[], bool] | None,
) -> PackOutcome:
    packed = _packed_path(t, entry)
    if not packed.is_file():
        raise BundleFileMissingError(
            f"{REPACK} names {packed}, which is missing. Restore it from a copy, or remove "
            f"its entry from {REPACK} to pack again."
        )
    if not replace:
        raise BundleError(
            f"{t.rel} is already packed as {packed.name}. Check it with ir verify; replace the "
            "original with ir pack --replace."
        )
    if not t.original.is_file():
        raise BundleError(f"{t.rel} was already replaced by {packed.name}")
    _restore_check(packed, t.seal_entry, progress, cancelled)
    record = _replace(t, [*t.entries], entry)
    return PackOutcome(
        run_id=t.run.run_id,
        camera=t.camera.name,
        original=t.original,
        packed=packed,
        record=record,
        record_path=t.run.path / REPACK,
        seconds=time.monotonic() - started,
        replaced=True,
        already_packed=True,
    )


def _find_packed(t: _Target, packed: Path | None) -> tuple[Path, dict[str, Any] | None]:
    if packed is not None:
        return Path(packed), _entry_for(t.entries, t.rel)
    entry = _entry_for(t.entries, t.rel)
    if entry is None:
        raise BundleError(f"{t.rel} of {t.run.run_id} has not been packed ({REPACK} has no entry)")
    p = _packed_path(t, entry)
    if not p.is_file():
        raise BundleFileMissingError(f"the packed copy {p} named in {REPACK} is missing")
    return p, entry


def verify_packed(
    path: str | Path | Run,
    camera: str = "ir_cam0",
    *,
    packed: Path | None = None,
    progress: StepProgress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Rebuild the original from its packed copy and compare it with the seal.

    Args:
        path: The bundle, or an open run.
        camera: The IR camera.
        packed: A packed file elsewhere (made with ``out_dir``); default the
            one ``repack.json`` names.

    Returns:
        ``{"ok", "packed", "sha256", "sealed", "size", "seconds", ...}``. Nothing
        is written.
    """
    started = time.monotonic()
    run = path if isinstance(path, Run) else Run.open(Path(path))
    t = _target(run, camera)
    file, entry = _find_packed(t, packed)
    with irpack.PackedFile(file) as pf:

        def report(done: int, total: int) -> None:
            if progress is not None:
                progress("check", done, total)

        digest, size = pf.restore(None, report, cancelled)
        info = pf.info
    return {
        "run_id": run.run_id,
        "camera": camera,
        "original": t.rel,
        "packed": str(file),
        "ok": digest == t.seal_entry,
        "sha256": digest,
        "sealed": t.seal_entry,
        "size": size,
        "packed_size": info.packed_size,
        "ratio": round(info.ratio, 3),
        "replaced": bool(entry and entry.get("replaced")) and not t.original.is_file(),
        "seconds": round(time.monotonic() - started, 1),
    }


def unpack_ir(
    path: str | Path | Run,
    camera: str = "ir_cam0",
    *,
    remove_packed: bool = False,
    progress: StepProgress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Restore the original IR file from its packed copy, checked against the seal.

    The bytes go to ``<original>.partial`` first and take the original's name
    only when their SHA-256 equals the seal entry.

    Args:
        path: The bundle, or an open run.
        camera: The IR camera.
        remove_packed: Also delete the packed copy and its ``repack.json`` entry.

    With ``remove_packed`` and the original already there, the original is
    checked against the seal first, and the packed copy is kept when it fails.

    Raises:
        BundleError: The file was not packed, or the original is already there.
        IrFormatError: The rebuilt bytes do not match the seal, or the original
            that is already there fails it.
    """
    started = time.monotonic()
    run = path if isinstance(path, Run) else Run.open(Path(path))
    t = _target(run, camera)
    file, entry = _find_packed(t, None)
    assert entry is not None
    restored = False
    if t.original.is_file():
        if not remove_packed:
            raise BundleError(f"{t.rel} is already present; there is nothing to restore")
        # The packed copy may be the only good one: delete it only when the
        # original is whole.
        size = t.original.stat().st_size
        done = 0

        def hashed(n: int) -> None:
            nonlocal done
            done += n
            if progress is not None:
                progress("check", done, size)

        sha = hash_file(t.original, hashed, cancelled)
        if sha != t.seal_entry:
            raise IrFormatError(
                f"{t.rel} fails its seal (SHA-256 {sha}, sealed {t.seal_entry}), so the packed "
                f"copy {file.name} may be the only good one; it was kept. Move the damaged "
                "file out of the bundle, then run ir unpack again to restore it."
            )
    else:
        with irpack.PackedFile(file) as pf:
            size = pf.info.source_size
        _check_free(t.original.parent, size + (64 << 20), f"Restoring {t.original.name}")
        partial = t.original.with_name(t.original.name + irpack.PARTIAL)

        def report(done: int, total: int) -> None:
            if progress is not None:
                progress("restore", done, total)

        try:
            with irpack.PackedFile(file) as pf, partial.open("wb") as sink:
                digest, _ = pf.restore(sink, report, cancelled)
            if digest != t.seal_entry:
                raise IrFormatError(
                    f"the bytes rebuilt from {file.name} do not match the seal (SHA-256 {digest}, "
                    f"sealed {t.seal_entry}); the original was not restored"
                )
            os.replace(partial, t.original)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        restored = True
    entries = list(t.entries)
    if remove_packed:
        file.unlink()
        entries = [e for e in entries if e is not entry]
    else:
        updated = {**entry, "replaced": False, "restored_utc": _now()}
        entries = [updated if e is entry else e for e in entries]
    _write_repack(run.path, entries)
    return {
        "run_id": run.run_id,
        "camera": camera,
        "original": str(t.original),
        "restored": restored,
        "packed": str(file),
        "packed_removed": remove_packed,
        "seconds": round(time.monotonic() - started, 1),
    }


def ir_info(path: str | Path, camera: str = "ir_cam0") -> dict[str, Any]:
    """A camera's IR file and pack state, or a packed file's attributes, as plain data.

    Args:
        path: A bundle folder, or a packed file.
        camera: The IR camera of a bundle.
    """
    p = Path(path)
    if p.is_file():
        with irpack.PackedFile(p) as pf:
            info = pf.info
            attrs = pf.attrs
        return {
            "packed": str(p),
            "format_version": info.format_version,
            "source_name": info.source_name,
            "source_size": info.source_size,
            "source_sha256": info.source_sha256,
            "frames": info.frames,
            "frame_size": [info.height, info.width],
            "packed_size": info.packed_size,
            "ratio": round(info.ratio, 3),
            "created_utc": info.created_utc,
            "tool": info.tool,
            "filters": attrs.get("counts_filters"),
        }
    run = Run.open(p)
    t = _target(run, camera)
    entry = _entry_for(t.entries, t.rel)
    out: dict[str, Any] = {
        "run_id": run.run_id,
        "camera": camera,
        "original": t.rel,
        "original_present": t.original.is_file(),
        "original_size": t.original.stat().st_size if t.original.is_file() else None,
        "sealed_sha256": t.seal_entry,
        "packed": None,
    }
    if entry is not None:
        packed = _packed_path(t, entry)
        out["packed"] = {
            "path": str(packed),
            "present": packed.is_file(),
            "size": entry.get("packed", {}).get("size"),
            "ratio": round(entry["original"]["size"] / entry["packed"]["size"], 3)
            if entry.get("packed", {}).get("size")
            else None,
            "replaced": bool(entry.get("replaced")),
            "packed_utc": entry.get("packed_utc"),
            "operator": entry.get("operator"),
            "verification": entry.get("verification"),
        }
    partial = t.original.parent / (irpack.packed_name(t.original.name) + irpack.PARTIAL)
    out["stale_partial"] = partial.exists()
    return out


__all__ = [
    "REPACK_FORMAT",
    "REPACK_VERSION",
    "PackOutcome",
    "ir_info",
    "pack_ir",
    "unpack_ir",
    "verify_packed",
]
