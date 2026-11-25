"""The lab-wide specimen database: a folder of small, append-only entry files.

```
<db>/
├── capa-specimens.toml        schema, name, [materials] name = prefix
└── specimens/<SPECIMEN_ID>/
    ├── entries/<entry id>.json   one entry each; the file name is the entry id
    └── files/                    photos, named by their SHA-256
```

Several lab computers may write to the database on a shared drive at the same
time, so no file is ever rewritten. A new specimen takes its folder with an
atomic ``mkdir``; when another computer took that number first, the next one
is used. An entry is written to a dot-file in its folder and renamed into
place, so readers see either nothing or the whole entry. Readers skip dot
files and report, rather than raise on, files they cannot read.

Entries are never edited or deleted. A correction is a new entry that
supersedes the wrong ones and says why.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import secrets
import shutil
import threading
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from capa_analyze.core.errors import SpecimenError
from capa_analyze.specimens.entries import (
    ENTRY_KINDS,
    SPECIMEN_ID,
    Entry,
    EntryBase,
    PhotoEntry,
    RegisteredEntry,
    TestedEntry,
    entry_from_json,
    entry_id_for,
    entry_to_json,
)
from capa_analyze.specimens.specimen import EntryRecord, Specimen, assemble

MARKER: Final = "capa-specimens.toml"
SPECIMENS: Final = "specimens"
ENTRIES: Final = "entries"
FILES: Final = "files"
DATABASE_SCHEMA: Final = 1

_PREFIX = re.compile(r"^[A-Z][A-Z0-9]*$")
_SAMPLE_TAIL = re.compile(r"([A-Za-z][A-Za-z0-9]*)-([0-9]+)\s*$")
_SUFFIX = re.compile(r"^\.[a-z0-9]{1,10}$")


class DatabaseInfo(BaseModel):
    """``capa-specimens.toml``.

    Attributes:
        schema_version: Schema number, written as ``schema``.
        name: The database's name, for people.
        materials: Each material's name and its id prefix, such as
            ``{"Red Oak": "RO"}``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_version: Literal[1] = Field(default=DATABASE_SCHEMA, alias="schema")
    name: str = Field(min_length=1)
    materials: dict[str, str] = Field(default_factory=dict)

    @field_validator("materials")
    @classmethod
    def _prefixes(cls, value: dict[str, str]) -> dict[str, str]:
        for material, prefix in value.items():
            if not material.strip():
                raise ValueError("a material name must not be blank")
            if not _PREFIX.match(prefix):
                raise ValueError(
                    f"prefix {prefix!r} of {material!r} must be capital letters and digits, "
                    "starting with a letter"
                )
        if len(set(value.values())) != len(value):
            raise ValueError("two materials share a prefix; give each its own")
        return value


@dataclass(frozen=True, slots=True)
class SpecimenMatch:
    """The specimen found for a run, and how it was found.

    Attributes:
        specimen: The specimen.
        how: ``tested_entry`` when a ``tested`` entry names the run;
            ``sample_id`` when the bundle's sample id ends in the specimen id
            and the material matches.
        warnings: Things to check, in plain words.
    """

    specimen: Specimen
    how: Literal["tested_entry", "sample_id"]
    warnings: tuple[str, ...] = ()


class _Clock:
    """UTC time that never repeats or goes back within this process.

    Entry ids start with the time they were recorded; two writes in the same
    microsecond would otherwise sort by their random suffix.
    """

    def __init__(self) -> None:
        self._last = datetime(1970, 1, 1, tzinfo=UTC)
        self._lock = threading.Lock()

    def now(self) -> datetime:
        with self._lock:
            now = datetime.now(UTC)
            if now <= self._last:
                now = self._last + timedelta(microseconds=1)
            self._last = now
            return now


_CLOCK = _Clock()


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _describe(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors()[:3]:
            loc = ".".join(str(p) for p in err["loc"])
            msg = str(err["msg"]).removeprefix("Value error, ")
            parts.append(f"{loc}: {msg}" if loc else msg)
        more = len(exc.errors()) - 3
        return "; ".join(parts) + (f"; and {more} more" if more > 0 else "")
    return str(exc)


def _same_material(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


REGISTER_FIRST = (
    "Register the specimen first: import its material's registry or workbook "
    '("capa-analyze specimens import"), or use Register specimen on the Specimens tab of the '
    "desktop app."
)
"""How to register a specimen, from either the command line or the desktop app."""


class SpecimenDatabase:
    """A specimen database folder.

    Open one with :meth:`open` or make one with :meth:`create`. The database
    reads every entry when opened and keeps them in memory; entries this object
    writes are added as they are written. Call :meth:`reload` to see what other
    computers wrote since.
    """

    def __init__(self, root: Path, info: DatabaseInfo) -> None:
        """Use :meth:`open` or :meth:`create` instead."""
        self.root = root
        self.info = info
        self._found: dict[str, list[tuple[Entry, str, Path]]] = {}
        self._specimens: dict[str, Specimen] = {}
        self._read_problems: dict[str, list[str]] = {}
        self._assembly_problems: dict[str, list[str]] = {}
        self._general: list[str] = []
        self.reload()

    @classmethod
    def create(
        cls, path: Path | str, name: str, materials: Mapping[str, str] | None = None
    ) -> SpecimenDatabase:
        """Make a new, empty database.

        Args:
            path: The folder. It must not exist yet, or be empty.
            name: The database's name, for people.
            materials: Each material's name and id prefix, such as
                ``{"Red Oak": "RO", "Douglas Fir": "DF"}``.

        Raises:
            SpecimenError: The folder holds files already, the materials are
                not valid, or the folder cannot be written.
        """
        root = Path(path)
        try:
            info = DatabaseInfo(name=name, materials=dict(materials or {}))
        except ValidationError as exc:
            raise SpecimenError(f"The database cannot be created: {_describe(exc)}.") from exc
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise SpecimenError(
                f"{root} is not an empty folder. Choose a new or empty folder for the database."
            )
        try:
            (root / SPECIMENS).mkdir(parents=True, exist_ok=True)
            text = tomli_w.dumps(info.model_dump(by_alias=True))
            tmp = root / f".{MARKER}.{secrets.token_hex(3)}"
            tmp.write_text(text, encoding="utf-8", newline="\n")
            os.replace(tmp, root / MARKER)
        except OSError as exc:
            raise SpecimenError(
                f"The database folder {root} cannot be written ({exc}). "
                "Check the drive and your permission to write there."
            ) from exc
        return cls(root, info)

    @classmethod
    def open(cls, path: Path | str) -> SpecimenDatabase:
        """Open an existing database.

        Raises:
            SpecimenError: The folder is not a specimen database, or its
                ``capa-specimens.toml`` cannot be used.
        """
        root = Path(path)
        marker = root / MARKER
        try:
            data = tomllib.loads(marker.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise SpecimenError(
                f"{root} is not a specimen database: it has no {MARKER}. Choose the database "
                "folder, or create a database there."
            ) from exc
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise SpecimenError(f"{marker} cannot be read ({exc}). Check the file.") from exc
        schema = data.get("schema")
        if isinstance(schema, int) and schema > DATABASE_SCHEMA:
            raise SpecimenError(
                f"{root} was written by a newer capa-analyze (database schema {schema}). "
                "Update capa-analyze to open it."
            )
        try:
            info = DatabaseInfo.model_validate(data)
        except ValidationError as exc:
            raise SpecimenError(f"{marker} is not valid: {_describe(exc)}.") from exc
        return cls(root, info)

    # Reading -------------------------------------------------------------------------

    @property
    def name(self) -> str:
        """The database's name."""
        return self.info.name

    @property
    def materials(self) -> dict[str, str]:
        """Each material's name and id prefix."""
        return dict(self.info.materials)

    @property
    def problems(self) -> tuple[str, ...]:
        """Files that could not be read and other inconsistencies, in plain words."""
        out = list(self._general)
        for sid in sorted(self._found, key=_specimen_sort_key):
            out.extend(self._read_problems.get(sid, ()))
            out.extend(self._assembly_problems.get(sid, ()))
        return tuple(out)

    def prefix(self, material: str) -> str:
        """The id prefix of a material.

        Raises:
            SpecimenError: The database does not list the material.
        """
        for name, prefix in self.info.materials.items():
            if _same_material(name, material):
                return prefix
        known = ", ".join(sorted(self.info.materials)) or "none"
        raise SpecimenError(
            f"The database does not list the material {material!r} (it lists: {known}). "
            f"Add it under [materials] in {self.root / MARKER}, or check the spelling."
        )

    def material_name(self, material: str) -> str:
        """The material's name as the database spells it.

        Raises:
            SpecimenError: The database does not list the material.
        """
        prefix = self.prefix(material)
        return next(name for name, p in self.info.materials.items() if p == prefix)

    def specimens(self) -> tuple[Specimen, ...]:
        """Every specimen, ordered by prefix and number."""
        return tuple(
            self._specimens[sid] for sid in sorted(self._specimens, key=_specimen_sort_key)
        )

    def get(self, specimen_id: str) -> Specimen:
        """One specimen.

        A specimen another computer registered since the last read is found too.

        Raises:
            KeyError: There is no such specimen.
        """
        if specimen_id not in self._specimens:
            folder = self.root / SPECIMENS / specimen_id
            if SPECIMEN_ID.match(specimen_id) and folder.is_dir():
                self._load(specimen_id)
        return self._specimens[specimen_id]

    def find_entry(self, entry_id: str) -> tuple[Specimen, EntryRecord]:
        """The specimen holding an entry, and the entry.

        Raises:
            KeyError: No specimen holds the entry.
        """
        for specimen in self._specimens.values():
            for record in specimen.entries:
                if record.id == entry_id:
                    return specimen, record
        raise KeyError(entry_id)

    def reload(self) -> None:
        """Read every specimen again, including what other computers wrote."""
        self._found.clear()
        self._specimens.clear()
        self._read_problems.clear()
        self._assembly_problems.clear()
        self._general = []
        base = self.root / SPECIMENS
        try:
            folders = sorted(base.iterdir())
        except OSError as exc:
            self._general.append(
                f"{base} cannot be read ({exc}). Check the drive and the database folder."
            )
            return
        for folder in folders:
            if folder.name.startswith("."):
                continue
            if not folder.is_dir() or not SPECIMEN_ID.match(folder.name):
                self._general.append(
                    f"{SPECIMENS}/{folder.name} is not a specimen folder and is left out. "
                    "Move it out of the database."
                )
                continue
            self._load(folder.name)

    def _load(self, specimen_id: str) -> None:
        folder = self.root / SPECIMENS / specimen_id
        found, problems = self._read_folder(folder)
        self._found[specimen_id] = found
        self._read_problems[specimen_id] = problems
        self._assemble(specimen_id)

    def _read_folder(self, folder: Path) -> tuple[list[tuple[Entry, str, Path]], list[str]]:
        found: list[tuple[Entry, str, Path]] = []
        problems: list[str] = []
        entries = folder / ENTRIES
        if not entries.is_dir():
            return found, problems
        try:
            paths = sorted(entries.iterdir())
        except OSError as exc:
            return found, [f"{entries} cannot be read ({exc}). Check the drive."]
        for path in paths:
            if path.name.startswith("."):
                continue
            rel = f"{SPECIMENS}/{folder.name}/{ENTRIES}/{path.name}"
            if path.suffix != ".json" or not path.is_file():
                problems.append(f"{rel} is not an entry file and is left out. Move it elsewhere.")
                continue
            try:
                data = path.read_bytes()
                entry = entry_from_json(data)
            except (OSError, ValueError) as exc:
                problems.append(
                    f"{rel} cannot be read and is left out ({_describe(exc)}). If it was written "
                    "by a newer capa-analyze, update; otherwise move the file out of the database."
                )
                continue
            if entry.id != path.stem or entry.specimen != folder.name:
                problems.append(
                    f"{rel} holds entry {entry.id or '(no id)'} of {entry.specimen} and is left "
                    "out: an entry's file name must be its id, in its specimen's folder. Move "
                    "the file back where it belongs."
                )
                continue
            if isinstance(entry, PhotoEntry) and not (folder / entry.file).is_file():
                problems.append(
                    f"{folder.name}: photo entry {entry.id} names {entry.file}, which is missing. "
                    "Copy the photo back into the specimen's files folder."
                )
            found.append((entry, hashlib.sha256(data).hexdigest(), path))
        return found, problems

    def _assemble(self, specimen_id: str) -> None:
        folder = self.root / SPECIMENS / specimen_id
        specimen, problems = assemble(specimen_id, folder, self._found.get(specimen_id, ()))
        self._assembly_problems[specimen_id] = problems
        self._specimens.pop(specimen_id, None)
        if specimen is None:
            return
        try:
            expected = f"{self.prefix(specimen.material)}-{specimen.number}"
        except SpecimenError as exc:
            problems.append(f"{specimen_id}: left out. {exc}")
            return
        if expected != specimen_id:
            problems.append(
                f"{specimen_id}: its registered entry says {specimen.material} number "
                f"{specimen.number}, which would be {expected}; it is left out. Supersede the "
                "registered entry with a correct one."
            )
            return
        self._specimens[specimen_id] = specimen

    # Writing -------------------------------------------------------------------------

    def register(
        self,
        material: str,
        *,
        number: int | None = None,
        by: str,
        at: date | datetime | None = None,
        **fields: Any,
    ) -> Specimen:
        """Register a new specimen and give it its id.

        Args:
            material: Material name, as listed in the database.
            number: The specimen number; None takes the next free number for
                the material (one more than the highest in use).
            by: Who registers it.
            at: When it was received or cut, if known.
            **fields: Other fields of :class:`~capa_analyze.specimens.entries.RegisteredEntry`
                (``form``, ``batch``, ``label``, ``nominal_diameter_mm``,
                ``nominal_thickness_mm``, ``tags``) and of every entry
                (``note``, ``source``).

        Raises:
            SpecimenError: The material is not listed, the number is taken, a
                field is not valid, or the database cannot be written.
        """
        name = self.material_name(material)
        prefix = self.prefix(name)
        try:
            RegisteredEntry(
                specimen=f"{prefix}-{number or 0}",
                material=name,
                number=number or 0,
                by=by,
                at=at,
                **fields,
            )
        except ValidationError as exc:
            raise SpecimenError(f"The specimen cannot be registered: {_describe(exc)}.") from exc
        number, folder = self._allocate(prefix, number)
        specimen_id = folder.name
        try:
            entry = RegisteredEntry(
                specimen=specimen_id, material=name, number=number, by=by, at=at, **fields
            )
            self._write(entry)
        except BaseException:
            shutil.rmtree(folder / ENTRIES, ignore_errors=True)
            with contextlib.suppress(OSError):
                folder.rmdir()  # only when empty: never remove what another computer wrote
            raise
        return self.get(specimen_id)

    def _allocate(self, prefix: str, number: int | None) -> tuple[int, Path]:
        base = self.root / SPECIMENS
        try:
            if number is not None:
                folder = base / f"{prefix}-{number}"
                try:
                    folder.mkdir()
                except FileExistsError:
                    raise SpecimenError(
                        f"{folder.name} is already in the database. Choose another number, or "
                        "leave the number out to take the next free one."
                    ) from None
                (folder / ENTRIES).mkdir()
                return number, folder
            n = self._highest_number(prefix) + 1
            while True:
                folder = base / f"{prefix}-{n}"
                try:
                    folder.mkdir()
                except FileExistsError:
                    n += 1  # another computer took it a moment ago
                    continue
                (folder / ENTRIES).mkdir()
                return n, folder
        except OSError as exc:
            raise SpecimenError(
                f"The database folder {base} cannot be written ({exc}). Check the drive and "
                "your permission to write there."
            ) from exc

    def _highest_number(self, prefix: str) -> int:
        highest = 0
        for path in (self.root / SPECIMENS).iterdir():
            m = SPECIMEN_ID.match(path.name)
            if m and m["prefix"] == prefix:
                highest = max(highest, int(m["number"]))
        return highest

    def add[E: EntryBase](self, entry: E) -> E:
        """Write a new entry of any kind.

        The entry's ``id`` and ``recorded_utc`` are set on writing; the values
        the given entry holds are replaced. To correct earlier entries use
        :meth:`supersede`, or set ``supersedes`` (and optionally ``reason``) here.

        Args:
            entry: The entry. Its specimen must be registered (use
                :meth:`register` for a new specimen).

        Returns:
            The entry as written.

        Raises:
            SpecimenError: The specimen is not registered, a superseded entry
                is not one of the specimen's, the run is already linked to
                another specimen, a photo's file is not in place, or the
                database cannot be written.
        """
        if type(entry) not in ENTRY_KINDS.values():
            raise SpecimenError(
                f"{type(entry).__name__} is not a kind of entry the database keeps."
            )
        try:
            specimen = self.get(entry.specimen)
        except KeyError:
            raise SpecimenError(f"{entry.specimen} is not registered. {REGISTER_FIRST}") from None
        missing = [old for old in entry.supersedes if not _has(specimen, old)]
        if missing:
            self._load(entry.specimen)  # another computer may have written them
            specimen = self.get(entry.specimen)
            missing = [old for old in entry.supersedes if not _has(specimen, old)]
        if missing:
            raise SpecimenError(
                f"{entry.specimen} has no entry {', '.join(missing)}. An entry can only "
                "supersede entries of its own specimen; check the ids."
            )
        self._check_kind(specimen, entry)
        stored, _ = self._write(entry)
        return stored

    def _check_kind(self, specimen: Specimen, entry: EntryBase) -> None:
        if isinstance(entry, RegisteredEntry):
            current = specimen.registration.id
            if current not in entry.supersedes:
                raise SpecimenError(
                    f"{specimen.id} is already registered. To correct its registration, "
                    f"supersede its registered entry {current}."
                )
            if entry.material != specimen.material or entry.number != specimen.number:
                raise SpecimenError(
                    f"A correction of {specimen.id}'s registration must keep material "
                    f"{specimen.material} and number {specimen.number}. A specimen with another "
                    "id is registered as a new specimen."
                )
        elif isinstance(entry, TestedEntry) and entry.run_id:
            for other in self._specimens.values():
                if other.id == specimen.id:
                    continue
                if entry.run_id in other.run_ids():
                    raise SpecimenError(
                        f"Run {entry.run_id} is already linked to {other.id}. If that is "
                        f"wrong, supersede {other.id}'s tested entry first."
                    )
        elif isinstance(entry, PhotoEntry):
            path = specimen.folder / entry.file
            if not path.is_file() or _hash_file(path) != entry.sha256:
                raise SpecimenError(
                    f"{entry.file} is not in {specimen.id}'s folder with that hash. Add photos "
                    "with add_photo, which copies the file in."
                )

    def supersede[E: EntryBase](
        self, old_ids: str | Iterable[str], new_entry: E, reason: str | None = None
    ) -> E:
        """Write an entry that corrects earlier ones.

        The earlier entries stay in the database, marked superseded, and no
        longer count in derived values.

        Args:
            old_ids: Id, or ids, of the entries the new one replaces. They must
                belong to the new entry's specimen.
            new_entry: The correcting entry. It may be of any kind, such as a
                note saying a weighing was wrong.
            reason: Why the earlier entries are wrong; optional.

        Returns:
            The entry as written.

        Raises:
            SpecimenError: As for :meth:`add`, or no ids are given.
        """
        ids = (old_ids,) if isinstance(old_ids, str) else tuple(old_ids)
        if not ids:
            raise SpecimenError("Name at least one entry to supersede.")
        merged = tuple(dict.fromkeys((*new_entry.supersedes, *ids)))
        try:
            entry = type(new_entry).model_validate(
                {
                    **new_entry.model_dump(),
                    "supersedes": merged,
                    "reason": " ".join((reason or "").split()) or new_entry.reason,
                }
            )
        except ValidationError as exc:
            raise SpecimenError(f"The correction cannot be written: {_describe(exc)}.") from exc
        return self.add(entry)

    def add_photo(
        self,
        specimen_id: str,
        path: Path | str,
        caption: str | None,
        by: str,
        *,
        at: date | datetime | None = None,
        note: str | None = None,
    ) -> PhotoEntry:
        """Copy a photo into the specimen's folder and record it.

        The copy is named by its SHA-256, so the same photo added twice is
        stored once.

        Args:
            specimen_id: The specimen.
            path: The photo on this computer.
            caption: What it shows.
            by: Who adds it.
            at: When it was taken, if known.
            note: Free text.

        Raises:
            SpecimenError: The specimen is not registered, the file cannot be
                read, or the database cannot be written.
        """
        try:
            specimen = self.get(specimen_id)
        except KeyError:
            raise SpecimenError(f"{specimen_id} is not registered. {REGISTER_FIRST}") from None
        source = Path(path)
        if not source.is_file():
            raise SpecimenError(f"{source} is not a file. Check the path.")
        suffix = source.suffix.lower()
        if not _SUFFIX.match(suffix):
            suffix = ""
        files = specimen.folder / FILES
        try:
            digest = _hash_file(source)
            target = files / f"{digest}{suffix}"
            if not target.is_file():
                files.mkdir(exist_ok=True)
                tmp = files / f".{digest}.{secrets.token_hex(3)}"
                try:
                    shutil.copyfile(source, tmp)
                    if _hash_file(tmp) != digest:
                        raise SpecimenError(f"{source} changed while it was copied. Add it again.")
                    os.replace(tmp, target)
                finally:
                    tmp.unlink(missing_ok=True)
        except OSError as exc:
            raise SpecimenError(
                f"The photo cannot be copied into the database ({exc}). Check the file and "
                "the drive."
            ) from exc
        try:
            entry = PhotoEntry(
                specimen=specimen.id,
                by=by,
                at=at,
                note=note,
                file=f"{FILES}/{target.name}",
                sha256=digest,
                caption=caption,
            )
        except ValidationError as exc:
            raise SpecimenError(f"The photo cannot be recorded: {_describe(exc)}.") from exc
        return self.add(entry)

    def _write[E: EntryBase](self, entry: E) -> tuple[E, Path]:
        folder = self.root / SPECIMENS / entry.specimen / ENTRIES
        try:
            folder.mkdir(exist_ok=True)
            while True:
                now = _CLOCK.now()
                entry_id = entry_id_for(now, secrets.token_hex(3))
                final = folder / f"{entry_id}.json"
                if not final.exists():
                    break
            try:
                stored = type(entry).model_validate(
                    {**entry.model_dump(), "id": entry_id, "recorded_utc": now}
                )
            except ValidationError as exc:
                raise SpecimenError(f"The entry is not valid: {_describe(exc)}.") from exc
            data = entry_to_json(stored)
            tmp = folder / f".{entry_id}.json.tmp"
            try:
                with tmp.open("xb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                os.rename(tmp, final)
            finally:
                tmp.unlink(missing_ok=True)
        except OSError as exc:
            raise SpecimenError(
                f"The entry cannot be written to {folder} ({exc}). Check the drive and your "
                "permission to write there."
            ) from exc
        parsed = entry_from_json(data)
        self._found.setdefault(entry.specimen, []).append(
            (parsed, hashlib.sha256(data).hexdigest(), final)
        )
        self._assemble(entry.specimen)
        return stored, final

    # Finding the specimen of a run -------------------------------------------------

    def find_for_run(
        self, run_id: str, sample_id: str | None, material: str | None
    ) -> SpecimenMatch | None:
        """The specimen a run tested, or None when it cannot be told.

        First a ``tested`` entry naming the run. Otherwise the trailing
        ``<PREFIX>-<number>`` of the bundle's sample id (``OX25_RO-70`` gives
        ``RO-70``), only when the bundle's material is the specimen's. Never
        by number alone: red oak and Douglas fir share numbers.

        Args:
            run_id: The run's id.
            sample_id: The bundle's sample (specimen) id as typed at the rig.
            material: The bundle's material.

        Raises:
            SpecimenError: More than one specimen has a ``tested`` entry for the run.
        """
        linked = [s for s in self._specimens.values() if run_id in s.run_ids()]
        if len(linked) > 1:
            names = ", ".join(sorted(s.id for s in linked))
            raise SpecimenError(
                f"Run {run_id} is linked to more than one specimen ({names}). Supersede the "
                "wrong tested entries."
            )
        if linked:
            specimen = linked[0]
            warnings = []
            if material and not _same_material(material, specimen.material):
                warnings.append(
                    f"The bundle says {material}, but {specimen.id} is {specimen.material}."
                )
            return SpecimenMatch(
                specimen, "tested_entry", self._status_warnings(specimen, warnings)
            )
        if not sample_id or not material:
            return None
        m = _SAMPLE_TAIL.search(sample_id)
        if m is None:
            return None
        try:
            prefix = self.prefix(material)
        except SpecimenError:
            return None
        if m[1].upper() != prefix:
            return None
        try:
            specimen = self.get(f"{prefix}-{int(m[2])}")
        except KeyError:
            return None
        if not _same_material(material, specimen.material):
            return None
        warnings = []
        others = [r for r in specimen.run_ids() if r != run_id]
        if others:
            warnings.append(
                f"{specimen.id} has a tested entry for another run ({', '.join(others)}); check "
                "that this bundle's sample id is right."
            )
        return SpecimenMatch(specimen, "sample_id", self._status_warnings(specimen, warnings))

    @staticmethod
    def _status_warnings(specimen: Specimen, warnings: list[str]) -> tuple[str, ...]:
        if specimen.status == "retired":
            warnings.append(f"{specimen.id} is retired.")
        return tuple(warnings)


def _has(specimen: Specimen, entry_id: str) -> bool:
    return any(r.id == entry_id for r in specimen.entries)


def _specimen_sort_key(specimen_id: str) -> tuple[str, int]:
    m = SPECIMEN_ID.match(specimen_id)
    return (m["prefix"], int(m["number"])) if m else (specimen_id, -1)
