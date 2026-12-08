"""Revisions: complete, immutable results of one processing run.

A revision is written into ``staging/<rev_id>/``, validated (every file listed
with its hash, tables with their row counts and columns) and renamed into
``revisions/<rev_id>/`` in one step. A job that fails, is cancelled or is
killed leaves at most a staging folder; ``revisions/`` and ``current`` are not
touched. ``current`` names the accepted revision and is replaced atomically,
after checking that nobody accepted another one in the meantime.

```
analysis/<run_id>/
├── current                names the accepted revision
├── revisions/<rev_id>/    immutable once published
└── staging/<rev_id>/      work in progress; never read as a result
```
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from capa_analyze.core.errors import ConflictError, ProjectError
from capa_analyze.core.identity import RunIdentity

REVISION_FORMAT = 1
MANIFEST = "manifest.json"
CURRENT = "current"

LOCKED_WHILE_REPLACED = os.name == "nt"
"""Windows refuses, for a moment, to open a file that is being replaced, and to
replace a file that another thread has open; both raise PermissionError."""

_LOCK_WAIT_S = 0.05
_LOCK_TRIES = 40  # two seconds in all


def _while_locked[T](step: Callable[[], T]) -> T:
    """Run ``step``, trying again while Windows holds the file for a replace."""
    for attempt in range(_LOCK_TRIES):
        try:
            return step()
        except PermissionError:
            if not LOCKED_WHILE_REPLACED or attempt == _LOCK_TRIES - 1:
                raise
            time.sleep(_LOCK_WAIT_S)
    raise AssertionError("unreachable")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def new_revision_id(now: datetime | None = None) -> str:
    """A new revision id: UTC time to the second and six random hex digits."""
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H%M%S")
    return f"{stamp}_{secrets.token_hex(3)}"


def write_atomic(path: Path, text: str) -> None:
    """Replace a small text file in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        _while_locked(lambda: os.replace(tmp, path))
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class Revision:
    """A published revision.

    Attributes:
        rev_id: Revision id.
        path: Its folder.
        manifest: Contents of its ``manifest.json``.
    """

    rev_id: str
    path: Path
    manifest: Mapping[str, Any]

    @property
    def run(self) -> RunIdentity:
        """The run the revision was computed from.

        Raises:
            ProjectError: It is a group's revision, made from several runs.
        """
        run = self.manifest.get("run")
        if run is None:
            raise ProjectError(f"revision {self.rev_id} is a group's, not a run's")
        return RunIdentity(run["run_id"], run["seal_digest"])

    @property
    def kind(self) -> str:
        """``run``, ``group`` or ``region_counts``."""
        return str(self.manifest.get("kind", ""))

    @property
    def group_id(self) -> str | None:
        """The group of a group revision, else None."""
        group = self.manifest.get("group")
        return None if group is None else str(group["id"])

    def table(self, name: str) -> pl.DataFrame:
        """A Parquet table of the revision."""
        return pl.read_parquet(self.path / name)

    def json(self, name: str) -> Any:
        """A JSON file of the revision."""
        return json.loads((self.path / name).read_text(encoding="utf-8"))

    @property
    def background(self) -> dict[str, Any]:
        """The reflected background actually used, from the run's processing record."""
        if "provenance.json" not in self.manifest.get("files", {}):
            return {}
        return dict(
            self.json("provenance.json").get("inputs", {}).get("ir", {}).get("background", {})
        )

    def text(self, name: str) -> str:
        """A text file of the revision."""
        return (self.path / name).read_text(encoding="utf-8")

    def arrays(self, name: str) -> dict[str, np.ndarray]:
        """The named arrays of an ``.npz`` file of the revision."""
        with np.load(self.path / name) as data:
            return {key: data[key] for key in data.files}


class StagedRevision:
    """A revision being written. Use :meth:`RevisionStore.stage`."""

    def __init__(self, store: RevisionStore, rev_id: str, path: Path) -> None:
        self.store = store
        self.rev_id = rev_id
        self.path = path
        self._files: dict[str, dict[str, Any]] = {}

    def write_text(self, name: str, text: str) -> Path:
        """Write a text file into the revision."""
        target = self.path / name
        target.write_text(text, encoding="utf-8", newline="\n")
        self._files[name] = {}
        return target

    def write_json(self, name: str, value: Any) -> Path:
        """Write a JSON file into the revision."""
        return self.write_text(name, json.dumps(value, indent=2, default=str) + "\n")

    def write_arrays(self, name: str, arrays: Mapping[str, np.ndarray]) -> Path:
        """Write named arrays as a compressed ``.npz`` file into the revision."""
        target = self.path / name
        with target.open("wb") as fh:
            np.savez_compressed(fh, **dict(arrays))  # type: ignore[arg-type]
        self._files[name] = {"arrays": sorted(arrays)}
        return target

    def write_table(self, name: str, table: pl.DataFrame, required: Sequence[str]) -> Path:
        """Write a Parquet table and record its row count and required columns."""
        missing = [c for c in required if c not in table.columns]
        if missing:
            raise ValueError(f"{name} lacks columns {missing}")
        target = self.path / name
        table.write_parquet(target)
        self._files[name] = {"rows": table.height, "columns": list(required)}
        return target

    def publish(self, run: RunIdentity | None, kind: str, extra: Mapping[str, Any]) -> Revision:
        """Write the manifest, validate and rename the revision into place.

        ``run`` is None for a group's revision; ``extra`` then names the group.

        Raises:
            ProjectError: Validation failed; nothing is published.
        """
        files = {}
        for name, facts in sorted(self._files.items()):
            path = self.path / name
            files[name] = {"sha256": _sha256(path), "bytes": path.stat().st_size, **facts}
        manifest = {
            "format": REVISION_FORMAT,
            "rev_id": self.rev_id,
            "kind": kind,
            "status": "complete",
            "created_utc": datetime.now(UTC).isoformat(),
            **({} if run is None else {"run": run.to_dict()}),
            "files": files,
            **extra,
        }
        (self.path / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        validate(self.path)
        target = self.store.revisions_dir / self.rev_id
        self.store.revisions_dir.mkdir(parents=True, exist_ok=True)
        os.replace(self.path, target)
        return Revision(self.rev_id, target, manifest)

    def discard(self) -> None:
        """Remove the staging folder."""
        shutil.rmtree(self.path, ignore_errors=True)


def validate(folder: Path) -> dict[str, Any]:
    """Check a revision folder against its manifest.

    Raises:
        ProjectError: A file is missing, its hash or row count differs, or a
            required column is absent.
    """
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectError(f"revision {folder.name} has no readable manifest: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ProjectError(f"revision {folder.name}: the manifest lists no files")
    for name, facts in manifest["files"].items():
        path = folder / name
        if not path.is_file():
            raise ProjectError(f"revision {folder.name}: {name} is missing")
        if _sha256(path) != facts["sha256"]:
            raise ProjectError(f"revision {folder.name}: {name} does not match its hash")
        if "rows" in facts:
            table = pl.read_parquet(path)
            if table.height != facts["rows"]:
                raise ProjectError(f"revision {folder.name}: {name} has the wrong row count")
            absent = [c for c in facts.get("columns", []) if c not in table.columns]
            if absent:
                raise ProjectError(f"revision {folder.name}: {name} lacks columns {absent}")
    return manifest


class RevisionStore:
    """The revisions of one run in a project.

    Args:
        run_dir: ``analysis/<run_id>/`` of the project.
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.revisions_dir = run_dir / "revisions"
        self.staging_dir = run_dir / "staging"

    def stage(self, rev_id: str | None = None) -> StagedRevision:
        """Start a new revision in the staging folder."""
        rev_id = rev_id or new_revision_id()
        path = self.staging_dir / rev_id
        path.mkdir(parents=True, exist_ok=False)
        return StagedRevision(self, rev_id, path)

    def ids(self) -> list[str]:
        """Published revision ids, oldest first."""
        if not self.revisions_dir.is_dir():
            return []
        return sorted(p.name for p in self.revisions_dir.iterdir() if (p / MANIFEST).is_file())

    def load(self, rev_id: str) -> Revision:
        """A published revision.

        Raises:
            ProjectError: There is no such revision.
        """
        path = self.revisions_dir / rev_id
        if not (path / MANIFEST).is_file():
            raise ProjectError(f"there is no revision {rev_id}")
        manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
        return Revision(rev_id, path, manifest)

    def current(self) -> str | None:
        """The accepted revision id, or None."""
        path = self.run_dir / CURRENT
        if not path.is_file():
            return None
        return _while_locked(lambda: path.read_text(encoding="utf-8")).strip() or None

    def accept(self, rev_id: str, expected_current: str | None) -> None:
        """Make ``rev_id`` the accepted revision.

        Args:
            rev_id: A published revision.
            expected_current: The accepted revision when the caller last looked.

        Raises:
            ConflictError: Someone accepted another revision in the meantime.
            ProjectError: ``rev_id`` is not published.
        """
        self.load(rev_id)
        now = self.current()
        if now != expected_current:
            raise ConflictError(
                f"revision {now} was accepted for this run while you worked "
                f"(you started from {expected_current or 'none'})."
            )
        write_atomic(self.run_dir / CURRENT, rev_id + "\n")

    def staging_leftovers(self) -> list[str]:
        """Staging folders left by jobs that did not finish."""
        if not self.staging_dir.is_dir():
            return []
        return sorted(p.name for p in self.staging_dir.iterdir())
