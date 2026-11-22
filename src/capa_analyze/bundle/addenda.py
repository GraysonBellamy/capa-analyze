"""Additions to a sealed bundle after the run.

Post-test photos, weighings and observations often exist only after the run.
They go into the bundle as **addenda**, each in its own folder with its own
seal. The recording's seal and every recorded file stay as they were:

```
<bundle>/addenda/<id>/
├── addendum.json      who, when, why; the files, measurements and observations
├── addendum.sha256    sha256sum lines (paths from the bundle root) for
│                      addendum.json and every file the addendum covers
└── files/             files added by this addendum
```

An addendum names the seal digest of the bundle it was written for, so it
cannot be mistaken for one written to another copy. A file already in the
bundle but not sealed (photos copied in by hand) can be **adopted** in place:
the addendum records its hash and the file is then covered by that seal.
Addenda are never edited; a correction is a new addendum. Check one from the
bundle root with ``sha256sum -c addenda/<id>/addendum.sha256``.

Writing goes to ``addenda/.staging-<id>/`` and is renamed into place when
complete, so a failed write never leaves a half addendum under a real id.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from capa_analyze.bundle.integrity import hash_file, is_sqlite_side_file, parse_seal
from capa_analyze.bundle.layout import MANIFEST, REPACK, SEAL, resolve
from capa_analyze.core.errors import BundleError

ADDENDA = "addenda"
ADDENDUM_JSON = "addendum.json"
ADDENDUM_SEAL = "addendum.sha256"
STAGING_PREFIX = ".staging-"
FORMAT = 1

_PHOTO = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".bmp"}
_DATA = {".csv", ".xlsx", ".xls", ".txt", ".json", ".toml", ".parquet"}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ +-]+")


class AddendumFile(BaseModel):
    """A file an addendum covers."""

    model_config = ConfigDict(frozen=True, extra="allow")

    path: str
    sha256: str
    bytes: int
    kind: str = "file"
    note: str | None = None
    origin: str = "added"


class Measurement(BaseModel):
    """A number measured after the run, such as a residue mass."""

    model_config = ConfigDict(frozen=True, extra="allow")

    name: str = Field(min_length=1)
    value: float
    unit: str = Field(min_length=1)
    uncertainty: float | None = None
    note: str | None = None

    def describe(self) -> str:
        """One line for people."""
        sigma = f" ± {self.uncertainty:g}" if self.uncertainty is not None else ""
        note = f" ({self.note})" if self.note else ""
        return f"{self.name}: {self.value:g}{sigma} {self.unit}{note}"


class Observation(BaseModel):
    """Something a person saw or noted, optionally at a run time."""

    model_config = ConfigDict(frozen=True, extra="allow")

    text: str = Field(min_length=1)
    run_time_s: float | None = None


class Addendum(BaseModel):
    """``addendum.json``."""

    model_config = ConfigDict(frozen=True, extra="allow")

    format: int = FORMAT
    id: str
    run_id: str
    seal_digest: str
    created_utc: datetime
    author: str
    reason: str = ""
    tool: dict[str, Any] = Field(default_factory=dict)
    files: tuple[AddendumFile, ...] = ()
    measurements: tuple[Measurement, ...] = ()
    observations: tuple[Observation, ...] = ()


@dataclass(frozen=True, slots=True)
class AddendumRecord:
    """An addendum as found on disk.

    Attributes:
        id: Folder name.
        folder: The addendum folder.
        addendum: Its contents, or None when they could not be read.
        seal: ``{bundle-relative path: digest}`` from ``addendum.sha256``.
        error: Why the addendum is not valid, or None.
    """

    id: str
    folder: Path
    addendum: Addendum | None
    seal: Mapping[str, str] = field(default_factory=dict)
    error: str | None = None

    @property
    def valid(self) -> bool:
        """True when the addendum can be trusted as far as its own files go."""
        return self.error is None and self.addendum is not None

    @property
    def seal_path(self) -> str:
        """Bundle-relative path of its seal file."""
        return f"{ADDENDA}/{self.id}/{ADDENDUM_SEAL}"


@dataclass(frozen=True, slots=True)
class NewFile:
    """A file to copy into an addendum.

    Attributes:
        source: The file on this computer, outside the bundle.
        kind: ``photo``, ``data`` or ``file``; guessed from the suffix when None.
        note: A line about the file.
    """

    source: Path
    kind: str | None = None
    note: str | None = None


def guess_kind(name: str) -> str:
    """``photo``, ``data`` or ``file`` from a file name."""
    suffix = Path(name).suffix.lower()
    if suffix in _PHOTO:
        return "photo"
    if suffix in _DATA:
        return "data"
    return "file"


def read_addenda(
    root: Path, seal_digest: str | None, recording_seal: Mapping[str, str]
) -> tuple[AddendumRecord, ...]:
    """Every addendum of a bundle, oldest first, each checked for consistency.

    Hashes are not computed here; :func:`~capa_analyze.bundle.integrity.verify`
    does that. An addendum is invalid when its files cannot be read, it was
    written for another seal, it lists a file of the recording seal or a path
    outside the bundle, or its seal does not cover its own ``addendum.json``.
    """
    folder = root / ADDENDA
    if not folder.is_dir():
        return ()
    out = []
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        if sub.name.startswith("."):
            continue
        out.append(_read_one(root, sub, seal_digest, recording_seal))
    return tuple(out)


def _read_one(
    root: Path, folder: Path, seal_digest: str | None, recording_seal: Mapping[str, str]
) -> AddendumRecord:
    rid = folder.name
    try:
        data = json.loads((folder / ADDENDUM_JSON).read_text(encoding="utf-8"))
        addendum = Addendum.model_validate(data)
        seal = parse_seal((folder / ADDENDUM_SEAL).read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError, BundleError) as exc:
        return AddendumRecord(rid, folder, None, {}, f"cannot be read: {exc}")
    problem = None
    own_json = f"{ADDENDA}/{rid}/{ADDENDUM_JSON}"
    if addendum.id != rid:
        problem = f"its id {addendum.id!r} does not match its folder"
    elif addendum.seal_digest != seal_digest:
        problem = "it was written for another copy or version of this run (seal digest differs)"
    elif own_json not in seal:
        problem = f"its seal does not cover {ADDENDUM_JSON}"
    else:
        for rel in seal:
            try:
                resolve(root, rel)
            except BundleError:
                problem = f"it names a path outside the bundle: {rel}"
                break
            if rel in recording_seal or rel in (MANIFEST, SEAL):
                problem = f"it covers a file of the recording's own seal: {rel}"
                break
    return AddendumRecord(rid, folder, addendum, seal, problem)


def _new_id(now: datetime) -> str:
    return f"{now.strftime('%Y-%m-%dT%H%M%S')}_{secrets.token_hex(3)}"


def _safe_name(name: str, taken: set[str]) -> str:
    stem = _SAFE_NAME.sub("_", Path(name).stem).strip(" ._") or "file"
    suffix = _SAFE_NAME.sub("", Path(name).suffix)
    candidate = f"{stem}{suffix}"
    n = 2
    while candidate.lower() in taken:
        candidate = f"{stem}_{n}{suffix}"
        n += 1
    taken.add(candidate.lower())
    return candidate


def adoptable(rel: str, recording_seal: Mapping[str, str], covered: Iterable[str]) -> str | None:
    """Why a file in the bundle cannot be adopted, or None when it can."""
    path = PurePosixPath(rel)
    if rel in recording_seal:
        return "it is part of the recording's own seal"
    if rel in set(covered):
        return "an earlier addendum already covers it"
    if rel in (MANIFEST, SEAL, REPACK) or (path.parts and path.parts[0] == ADDENDA):
        return "it is part of the bundle's bookkeeping"
    if is_sqlite_side_file(rel, recording_seal):
        return "it is a SQLite side file, not data"
    return None


def write_addendum(
    root: Path,
    *,
    run_id: str,
    seal_digest: str | None,
    recording_seal: Mapping[str, str] | None,
    covered: Iterable[str],
    author: str,
    reason: str = "",
    add: Sequence[NewFile] = (),
    adopt: Sequence[str] = (),
    measurements: Sequence[Measurement] = (),
    observations: Sequence[Observation] = (),
    tool: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> AddendumRecord:
    """Write a new addendum into a sealed bundle.

    Args:
        root: The bundle folder.
        run_id: The bundle's run id.
        seal_digest: SHA-256 of the bundle's ``manifest.sha256``.
        recording_seal: The recording's seal entries.
        covered: Paths earlier addenda already cover.
        author: Who adds it.
        reason: Why, in one line; optional.
        add: Files to copy in from outside the bundle.
        adopt: Bundle-relative paths of unsealed files already in the bundle.
        measurements: Numbers measured after the run.
        observations: Notes.
        tool: Name and version of the program writing it.
        now: Creation time; defaults to the current time.

    Raises:
        BundleError: The bundle is not sealed, there is nothing to add, a file
            cannot be added or adopted, or the bundle folder cannot be written.
    """
    if seal_digest is None or recording_seal is None:
        raise BundleError(
            'Only a sealed bundle can take additions. Run "capa finalize" on it first.'
        )
    reason = " ".join(reason.split())
    if not (add or adopt or measurements or observations):
        raise BundleError("There is nothing to add.")
    covered = set(covered)
    for rel in adopt:
        why = adoptable(rel, recording_seal, covered)
        if why is not None:
            raise BundleError(f"{rel} cannot be adopted: {why}.")
        if not resolve(root, rel).is_file():
            raise BundleError(f"{rel} is not a file in the bundle.")
    bundle = root.resolve()
    for item in add:
        source = item.source.expanduser().resolve()
        if not source.is_file():
            raise BundleError(f"{item.source} is not a file.")
        if source.is_relative_to(bundle):
            raise BundleError(
                f"{item.source} is already inside the bundle; adopt it instead of adding it."
            )

    created = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    rid = _new_id(created)
    final = root / ADDENDA / rid
    staging = root / ADDENDA / f"{STAGING_PREFIX}{rid}"
    try:
        (staging / "files").mkdir(parents=True)
    except OSError as exc:
        raise BundleError(f"The bundle folder cannot be written ({exc}).") from exc
    try:
        files: list[AddendumFile] = []
        taken: set[str] = set()
        for item in add:
            name = _safe_name(item.source.name, taken)
            target = staging / "files" / name
            shutil.copy2(item.source, target)
            files.append(
                AddendumFile(
                    path=f"{ADDENDA}/{rid}/files/{name}",
                    sha256=hash_file(target),
                    bytes=target.stat().st_size,
                    kind=item.kind or guess_kind(name),
                    note=item.note,
                    origin="added",
                )
            )
        for rel in adopt:
            path = resolve(root, rel)
            files.append(
                AddendumFile(
                    path=rel,
                    sha256=hash_file(path),
                    bytes=path.stat().st_size,
                    kind=guess_kind(rel),
                    origin="adopted",
                )
            )
        if not add:
            (staging / "files").rmdir()
        addendum = Addendum(
            id=rid,
            run_id=run_id,
            seal_digest=seal_digest,
            created_utc=created,
            author=author,
            reason=reason,
            tool=dict(tool or {}),
            files=tuple(files),
            measurements=tuple(measurements),
            observations=tuple(observations),
        )
        text = json.dumps(addendum.model_dump(mode="json"), indent=2) + "\n"
        (staging / ADDENDUM_JSON).write_text(text, encoding="utf-8", newline="\n")
        seal = {f"{ADDENDA}/{rid}/{ADDENDUM_JSON}": hashlib.sha256(text.encode()).hexdigest()}
        seal.update({f.path: f.sha256 for f in files})
        lines = "".join(f"{digest}  {rel}\n" for rel, digest in sorted(seal.items()))
        (staging / ADDENDUM_SEAL).write_text(lines, encoding="utf-8", newline="\n")
        os.replace(staging, final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    for rel, digest in seal.items():
        if hash_file(resolve(root, rel)) != digest:
            raise BundleError(f"{rel} changed while the addendum was written; check it.")
    return AddendumRecord(rid, final, addendum, seal)
