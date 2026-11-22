"""Record a folder's state, to prove a session left a bundle unchanged."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class FileState:
    """What is recorded about one file.

    Attributes:
        size: Size in bytes.
        mtime_ns: Modification time.
        ctime_ns: Status-change time (changes on any write on POSIX).
        sha256: Content hash, or None when the file was larger than the limit.
    """

    size: int
    mtime_ns: int
    ctime_ns: int
    sha256: str | None


def snapshot(root: Path, hash_limit: int | None = None) -> dict[str, FileState]:
    """The state of every file and folder under ``root``.

    Args:
        root: Folder to record.
        hash_limit: Files larger than this many bytes are recorded by size and
            times only. None hashes everything.

    Returns:
        ``{relative path: state}``; folders end with ``/`` and have no hash.
    """
    out: dict[str, FileState] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        for name in dirnames:
            st = (base / name).stat()
            rel = (base / name).relative_to(root).as_posix() + "/"
            out[rel] = FileState(0, st.st_mtime_ns, st.st_ctime_ns, None)
        for name in filenames:
            path = base / name
            st = path.stat()
            digest = None
            if hash_limit is None or st.st_size <= hash_limit:
                h = hashlib.sha256()
                with path.open("rb") as fh:
                    while chunk := fh.read(1 << 20):
                        h.update(chunk)
                digest = h.hexdigest()
            out[path.relative_to(root).as_posix()] = FileState(
                st.st_size, st.st_mtime_ns, st.st_ctime_ns, digest
            )
    return out


def differences(before: dict[str, FileState], after: dict[str, FileState]) -> list[str]:
    """Plain-word list of what changed between two snapshots."""
    out = [f"added {p}" for p in sorted(set(after) - set(before))]
    out += [f"removed {p}" for p in sorted(set(before) - set(after))]
    out += [f"changed {p}" for p in sorted(set(before) & set(after)) if before[p] != after[p]]
    return out
