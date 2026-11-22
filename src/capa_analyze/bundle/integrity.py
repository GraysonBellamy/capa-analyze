"""The seal: ``manifest.sha256`` against what is on disk.

The seal lists a SHA-256 for every file capa wrote (in ``sha256sum`` format).
Three findings are kept apart:

- **failed**: a file whose bytes no longer match its seal entry;
- **missing**: a file the seal lists that is not on disk;
- **extra**: a file on disk no seal lists (photos copied in by hand).

Files that addenda cover (``addenda/<id>/addendum.sha256``, see
``bundle.addenda``) are checked against those seals the same way. SQLite side
files (``-shm``, ``-wal``) beside a sealed database are listed apart: a
program that opened the database without the immutable flag left them, and
they hold no run data. An IR file replaced by a verified packed copy (named in
``repack.json`` at the bundle root) is reported as replaced, not missing, and
the packed copy is not an extra file; a full verify checks the replaced file
through its packed copy (``capa_analyze.app.storage``).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capa_analyze.bundle.layout import REPACK, SEAL
from capa_analyze.core.errors import BundleError, JobCancelledError

HASH_CHUNK = 1 << 20

ProgressCallback = Callable[[int, int, str], None]
"""``progress(bytes_done, bytes_total, current_file)``."""

CancelCheck = Callable[[], bool]
"""Returns True when the caller wants the work to stop."""


SQLITE_SIDE_SUFFIXES = ("-shm", "-wal", "-journal")


def is_sqlite_side_file(rel: str, seal: Mapping[str, str]) -> bool:
    """True for ``x.sqlite-shm``, ``-wal`` or ``-journal`` beside a sealed ``x.sqlite``."""
    return any(rel.endswith(sfx) and rel[: -len(sfx)] in seal for sfx in SQLITE_SIDE_SUFFIXES)


def parse_seal(text: str) -> dict[str, str]:
    """``{relative path: hex digest}`` from ``sha256sum`` lines.

    Raises:
        BundleError: A line is not ``<64 hex>  <path>``.
    """
    out: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 1)
        digest = parts[0].lower()
        if len(parts) != 2 or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise BundleError(f"{SEAL} line {number} is not a sha256sum line: {line!r}")
        out[parts[1].removeprefix("*")] = digest
    return out


def read_seal(root: Path) -> dict[str, str] | None:
    """The seal entries of a bundle, or None when it has no seal file."""
    path = root / SEAL
    if not path.is_file():
        return None
    return parse_seal(path.read_text(encoding="utf-8"))


def seal_digest(root: Path) -> str | None:
    """SHA-256 of the seal file's bytes, or None when there is none."""
    path = root / SEAL
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def list_files(root: Path) -> list[str]:
    """Every regular file in the bundle as a relative POSIX path, sorted.

    The seal file itself and symbolic links are left out, as capa does when
    sealing.
    """
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        base = Path(dirpath)
        for name in filenames:
            path = base / name
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel != SEAL:
                out.append(rel)
    return sorted(out)


def read_repack_entries(root: Path) -> list[dict[str, Any]]:
    """The entries of ``repack.json`` (one per packed file), empty when there is none.

    The file is ``{"format": "capa-analyze repack", "version": 1, "entries":
    [...]}``; a bare entry or a list of entries is read too.

    Raises:
        BundleError: The file is not valid JSON.
    """
    path = root / REPACK
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleError(f"{REPACK} is not valid JSON: {exc}") from exc
    if isinstance(data, dict) and isinstance(data.get("entries"), list):
        data = data["entries"]
    entries = data if isinstance(data, list) else [data]
    return [e for e in entries if isinstance(e, dict)]


def read_repack(root: Path) -> dict[str, str]:
    """``{original path: packed path}`` from ``repack.json``, empty when there is none."""
    out = {}
    for entry in read_repack_entries(root):
        original = entry.get("original", {}).get("path")
        packed = entry.get("packed", {}).get("path")
        if isinstance(original, str) and isinstance(packed, str):
            out[original] = packed
    return out


@dataclass(frozen=True, slots=True)
class SealReport:
    """Result of comparing a bundle with its seal.

    Attributes:
        sealed: True when the bundle has a seal file.
        listed: Number of files the seal lists.
        missing: Listed files that are not on disk (packed originals excluded).
        extra: Files on disk that no seal lists (packed copies, addenda
            bookkeeping and SQLite side files excluded).
        replaced: ``{original: packed copy}`` for IR files replaced by packing.
        failed: Files whose bytes do not match the seal.
        checked: Files whose hash was computed and compared.
        not_checked: Present, listed files that were not hashed (quick mode).
        full: True when every present file was hashed.
        side_files: SQLite side files beside a sealed database.
        addenda_listed: Number of files the addenda seals list.
    """

    sealed: bool
    listed: int
    missing: tuple[str, ...]
    extra: tuple[str, ...]
    replaced: dict[str, str]
    failed: tuple[str, ...] = ()
    checked: tuple[str, ...] = ()
    not_checked: tuple[str, ...] = ()
    full: bool = False
    side_files: tuple[str, ...] = ()
    addenda_listed: int = 0

    @property
    def ok(self) -> bool:
        """True when sealed, nothing failed and nothing is missing."""
        return self.sealed and not self.failed and not self.missing


def compare(
    root: Path,
    seal: dict[str, str] | None,
    expected: Iterable[str] = (),
    addenda_seal: Mapping[str, str] | None = None,
    bookkeeping: Iterable[str] = (),
) -> SealReport:
    """Missing and extra files, without hashing anything.

    Args:
        root: Bundle folder.
        seal: Recording seal entries, or None for an unsealed bundle.
        expected: Further paths the manifest names; reported missing when absent.
        addenda_seal: Entries of the valid addenda seals.
        bookkeeping: Addenda seal files, which no seal lists.
    """
    present = set(list_files(root))
    recording = seal or {}
    added = dict(addenda_seal or {})
    repack = read_repack(root)

    def packed_present(packed: str) -> bool:
        return packed in present or (Path(packed).is_absolute() and Path(packed).is_file())

    # An original counts as replaced only while its packed copy is there;
    # with both gone it is missing.
    replaced = {k: v for k, v in repack.items() if k not in present and packed_present(v)}
    listed = set(recording) | set(expected) | set(added)
    missing = sorted(p for p in listed if p not in present and p not in replaced)
    known = set(recording) | set(added) | set(bookkeeping) | set(repack.values()) | {REPACK}
    unknown = sorted(p for p in present if p not in known)
    side = tuple(p for p in unknown if is_sqlite_side_file(p, recording))
    extra = tuple(p for p in unknown if seal is not None and p not in side)
    return SealReport(
        sealed=seal is not None,
        listed=len(recording),
        missing=tuple(missing),
        extra=extra,
        replaced=replaced,
        side_files=side,
        addenda_listed=len(added),
    )


def hash_file(
    path: Path,
    progress: Callable[[int], None] | None = None,
    cancelled: CancelCheck | None = None,
) -> str:
    """Streaming SHA-256 of one file.

    Raises:
        JobCancelledError: ``cancelled`` returned True.
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(HASH_CHUNK):
            digest.update(chunk)
            if progress is not None:
                progress(len(chunk))
            if cancelled is not None and cancelled():
                raise JobCancelledError("verification cancelled")
    return digest.hexdigest()


def verify(
    root: Path,
    seal: dict[str, str] | None,
    *,
    skip: Iterable[str] = (),
    expected: Iterable[str] = (),
    addenda_seal: Mapping[str, str] | None = None,
    bookkeeping: Iterable[str] = (),
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> SealReport:
    """Hash the present files the seals list and compare.

    Args:
        root: Bundle folder.
        seal: Recording seal entries, or None for an unsealed bundle (nothing is
            hashed).
        skip: Recording files not to hash (quick mode passes the camera files).
            Addenda files are always hashed.
        expected: Further paths the manifest names.
        addenda_seal: Entries of the valid addenda seals.
        bookkeeping: Addenda seal files.
        progress: Called with bytes done, bytes total and the current file.
        cancelled: Polled between chunks; True stops with
            :class:`~capa_analyze.core.errors.JobCancelledError`.
    """
    base = compare(root, seal, expected, addenda_seal, bookkeeping)
    if seal is None:
        return base
    entries = {**dict(addenda_seal or {}), **seal}
    skipped = set(skip) & set(seal)
    present = [p for p in sorted(entries) if p not in base.missing and p not in base.replaced]
    to_hash = [p for p in present if p not in skipped]
    total = sum((root / p).stat().st_size for p in to_hash)
    done = 0
    failed = []
    for rel in to_hash:

        def advance(n: int, rel: str = rel) -> None:
            nonlocal done
            done += n
            if progress is not None:
                progress(done, total, rel)

        if hash_file(root / rel, advance, cancelled) != entries[rel]:
            failed.append(rel)
    return SealReport(
        sealed=True,
        listed=base.listed,
        missing=base.missing,
        extra=base.extra,
        replaced=base.replaced,
        failed=tuple(failed),
        checked=tuple(to_hash),
        not_checked=tuple(p for p in present if p in skipped),
        full=not any(p in skipped for p in present),
        side_files=base.side_files,
        addenda_listed=base.addenda_listed,
    )
