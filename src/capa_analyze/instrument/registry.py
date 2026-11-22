"""Reading and resolving an instrument registry.

A registry is a folder of TOML entries (any depth), with an emissivity
entry's CSV table beside it. The package ships the UMD CAPA snapshot
(``data/umd_capa``); a project can name its own copy.

``Registry.resolve(on)`` picks, for each kind, the entry with the latest
``applies_from`` on or before the run date; a recipe can pin an entry by id
instead. The resolved set is checked for consistency: the emissivity curve
must have been extracted with the calibration and the reflectance in use.

Every entry has a content digest (its canonical JSON form plus, for an
emissivity entry, its table with line endings normalised) that goes into
product keys and provenance.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import ValidationError

from capa_analyze.core.errors import InstrumentError
from capa_analyze.instrument.models import (
    ENTRY_MODELS,
    KINDS,
    CameraEntry,
    EmissivityEntry,
    Entry,
    MirrorEntry,
    PaintRows,
    RigEntry,
    ThermocoupleEntry,
    TimelineEntry,
)

BUILTIN = Path(__file__).resolve().parent / "data" / "umd_capa"
"""The UMD CAPA snapshot shipped with the package."""

RHO_TOLERANCE = 1e-12
"""Largest accepted difference between the extraction's and the run's reflectance."""

_PAINT_REQUIRED = ("T_tc_K", "s_tot", "eps", "eps_1sigma", "T_amb_eff_K", "T_atm_K", "T_mirror_K")


@dataclass(frozen=True, eq=False)
class LoadedEntry:
    """An entry and where it came from.

    Attributes:
        entry: The typed entry.
        path: Its TOML file.
        digest: SHA-256 of its content (and table).
    """

    entry: Entry
    path: Path
    digest: str

    @property
    def id(self) -> str:
        """The entry id."""
        return self.entry.id


def _digest(entry: Entry, table: bytes | None) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(entry.model_dump(mode="json", by_alias=True), sort_keys=True).encode())
    if table is not None:
        h.update(b"\x00table\x00")
        h.update(table.replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _read_entry(path: Path) -> LoadedEntry:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise InstrumentError(f"Cannot read registry entry {path}: {exc}") from exc
    kind = data.get("kind")
    model = ENTRY_MODELS.get(str(kind))
    if model is None:
        raise InstrumentError(
            f"{path}: unknown entry kind {kind!r}; known kinds: {', '.join(KINDS)}"
        )
    try:
        entry = model.model_validate(data)
    except ValidationError as exc:
        raise InstrumentError(f"{path} is not a valid {kind} entry: {exc}") from exc
    table = None
    if isinstance(entry, EmissivityEntry):
        table_path = path.parent / entry.table
        try:
            table = table_path.read_bytes()
        except OSError as exc:
            raise InstrumentError(f"{path}: its table {table_path} cannot be read: {exc}") from exc
    return LoadedEntry(entry, path, _digest(entry, table))


def read_paint_rows(loaded: LoadedEntry) -> PaintRows:
    """The rows of an emissivity entry's table.

    Values are parsed with ``float`` from the printed text, so a table written
    with ``repr`` round-trips exactly.

    Raises:
        InstrumentError: The table is missing a column or has a bad value.
    """
    entry = loaded.entry
    if not isinstance(entry, EmissivityEntry):
        raise InstrumentError(f"{entry.id} is not an emissivity entry")
    path = loaded.path.parent / entry.table
    text = path.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    columns = list(reader.fieldnames or [])
    missing = [c for c in _PAINT_REQUIRED if c not in columns]
    if missing:
        raise InstrumentError(f"{path} lacks columns {', '.join(missing)}")
    values: dict[str, list[float]] = {c: [] for c in columns}
    try:
        for row in reader:
            for c in columns:
                values[c].append(float(row[c]))
    except (TypeError, ValueError) as exc:
        raise InstrumentError(f"{path}: a value is not a number ({exc})") from exc
    arrays = {c: np.asarray(v, dtype=np.float64) for c, v in values.items()}
    if arrays["eps"].size != entry.rows:
        raise InstrumentError(f"{path} has {arrays['eps'].size} rows; the entry says {entry.rows}")
    return PaintRows(
        t_tc_k=arrays.pop("T_tc_K"),
        s_tot=arrays.pop("s_tot"),
        eps=arrays.pop("eps"),
        eps_1sigma=arrays.pop("eps_1sigma"),
        t_amb_eff_k=arrays.pop("T_amb_eff_K"),
        t_atm_k=arrays.pop("T_atm_K"),
        t_mirror_k=arrays.pop("T_mirror_K"),
        extra=arrays,
    )


class Registry:
    """The entries of one registry folder.

    Args:
        root: The folder.

    Raises:
        InstrumentError: The folder has no entry, an entry is unreadable, or two
            entries share an id.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise InstrumentError(f"There is no instrument registry at {self.root}.")
        loaded = [_read_entry(p) for p in sorted(self.root.rglob("*.toml"))]
        if not loaded:
            raise InstrumentError(f"{self.root} holds no registry entry (*.toml).")
        by_id: dict[str, LoadedEntry] = {}
        for item in loaded:
            if item.id in by_id:
                raise InstrumentError(
                    f"Two registry entries have the id {item.id!r}: {by_id[item.id].path} "
                    f"and {item.path}"
                )
            by_id[item.id] = item
        self._by_id = by_id

    @classmethod
    def builtin(cls) -> Registry:
        """The UMD CAPA snapshot shipped with the package."""
        return cls(BUILTIN)

    def entries(self, kind: str | None = None) -> list[LoadedEntry]:
        """Entries, optionally of one kind, by kind then ``applies_from``."""
        items = [e for e in self._by_id.values() if kind is None or e.entry.kind == kind]
        return sorted(items, key=lambda e: (e.entry.kind, e.entry.applies_from, e.id))

    def get(self, entry_id: str) -> LoadedEntry:
        """The entry with this id.

        Raises:
            InstrumentError: No such entry.
        """
        try:
            return self._by_id[entry_id]
        except KeyError:
            known = ", ".join(sorted(self._by_id))
            raise InstrumentError(
                f"The instrument registry at {self.root} has no entry {entry_id!r}. "
                f"Entries: {known}."
            ) from None

    def pick(self, kind: str, on: date, *, camera_serial: str | None = None) -> LoadedEntry:
        """The entry of ``kind`` that applies on ``on``.

        Raises:
            InstrumentError: None applies.
        """
        items = [
            e
            for e in self.entries(kind)
            if e.entry.applies_from <= on
            and (
                camera_serial is None
                or not isinstance(e.entry, CameraEntry)
                or e.entry.camera.serial == camera_serial
            )
        ]
        if not items:
            which = f" for camera {camera_serial}" if camera_serial and kind == "camera" else ""
            raise InstrumentError(
                f"No {kind} entry{which} in {self.root} applies to a run on {on.isoformat()}. "
                "Add one, or pin an entry in the recipe."
            )
        return items[-1]

    def resolve(
        self,
        on: date,
        *,
        camera_serial: str | None = None,
        pins: Mapping[str, str] | None = None,
    ) -> Instruments:
        """The entries that apply to a run on ``on``.

        Args:
            on: The run date.
            camera_serial: The IR camera's serial number, when known.
            pins: ``{kind: entry id}`` chosen in the recipe instead of by date.

        Raises:
            InstrumentError: A kind has no entry that applies, or a pin names an
                entry of another kind.
        """
        pins = dict(pins or {})
        chosen: dict[str, LoadedEntry] = {}
        for kind in KINDS:
            if kind in pins:
                item = self.get(pins[kind])
                if item.entry.kind != kind:
                    raise InstrumentError(
                        f"{pins[kind]!r} is a {item.entry.kind} entry, not {kind}"
                    )
            else:
                item = self.pick(kind, on, camera_serial=camera_serial)
            chosen[kind] = item
        return Instruments(self.root, chosen)

    def check(self) -> list[str]:
        """Problems found across all entries: emissivity entries that name an
        unknown calibration, or whose reflectance no mirror entry has."""
        problems = []
        mirrors = [cast(MirrorEntry, e.entry).rho for e in self.entries("mirror")]
        for item in self.entries("emissivity"):
            em = cast(EmissivityEntry, item.entry)
            if em.calibration not in self._by_id:
                problems.append(
                    f"{em.id} names calibration {em.calibration!r}, not in the registry"
                )
            if not any(abs(em.rho - rho) <= RHO_TOLERANCE for rho in mirrors):
                problems.append(f"{em.id} was extracted at rho {em.rho}; no mirror entry has it")
            try:
                read_paint_rows(item)
            except InstrumentError as exc:
                problems.append(str(exc))
        return problems


class Instruments:
    """The entries resolved for one run.

    Args:
        root: The registry they came from.
        chosen: ``{kind: entry}``, one per kind.
    """

    def __init__(self, root: Path, chosen: Mapping[str, LoadedEntry]) -> None:
        self.root = root
        self._chosen = dict(chosen)

    def loaded(self, kind: str) -> LoadedEntry:
        """The resolved entry of a kind."""
        return self._chosen[kind]

    @property
    def camera(self) -> CameraEntry:
        """The camera response fit."""
        return cast(CameraEntry, self._chosen["camera"].entry)

    @property
    def mirror(self) -> MirrorEntry:
        """The mirror reflectance."""
        return cast(MirrorEntry, self._chosen["mirror"].entry)

    @property
    def emissivity(self) -> EmissivityEntry:
        """The emissivity extraction."""
        return cast(EmissivityEntry, self._chosen["emissivity"].entry)

    @property
    def thermocouples(self) -> ThermocoupleEntry:
        """The thermocouple corrections."""
        return cast(ThermocoupleEntry, self._chosen["thermocouples"].entry)

    @property
    def rig(self) -> RigEntry:
        """The rig profile."""
        return cast(RigEntry, self._chosen["rig"].entry)

    @property
    def timeline(self) -> TimelineEntry:
        """The dated apparatus facts."""
        return cast(TimelineEntry, self._chosen["timeline"].entry)

    @cached_property
    def paint_rows(self) -> PaintRows:
        """The emissivity extraction's rows."""
        return read_paint_rows(self._chosen["emissivity"])

    def digests(self) -> dict[str, dict[str, str]]:
        """``{kind: {"id", "sha256"}}`` for keys and provenance."""
        return {k: {"id": v.id, "sha256": v.digest} for k, v in sorted(self._chosen.items())}

    def problems(self) -> list[str]:
        """Consistency problems of this set (empty when consistent).

        The emissivity curve must have been extracted with this calibration and
        this mirror reflectance (production's ``CalCurve`` refuses otherwise).
        """
        out = []
        em, cam, mirror = self.emissivity, self.camera, self.mirror
        if em.calibration != cam.id:
            out.append(
                f"The emissivity curve {em.id} was extracted with calibration {em.calibration}, "
                f"not {cam.id}. Re-extract it, or pin the matching calibration."
            )
        if abs(em.rho - mirror.rho) > RHO_TOLERANCE:
            out.append(
                f"The emissivity curve {em.id} was extracted at mirror reflectance {em.rho}, "
                f"not {mirror.rho} ({mirror.id}). Re-extract it, or pin the matching mirror."
            )
        return out

    def require_consistent(self) -> None:
        """Raise when :meth:`problems` finds any.

        Raises:
            InstrumentError: The set is inconsistent.
        """
        problems = self.problems()
        if problems:
            raise InstrumentError(" ".join(problems))

    def to_dict(self) -> dict[str, Any]:
        """Entry ids and digests, plus the registry folder, for provenance."""
        return {"registry": str(self.root), "entries": self.digests()}


__all__ = ["BUILTIN", "Instruments", "LoadedEntry", "Registry", "read_paint_rows"]
