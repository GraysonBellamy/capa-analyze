"""View-model of the Specimens workspace: the lab's specimen database.

Holds the open database and turns what the forms collect into entries. Every
change is a new entry; a correction supersedes an entry with a reason. Foils
are specimens too; a mounting names its foil by the number written on it. The
database is the one the project names, else the user's default; opening or
creating one here makes it the user's default and, with a project open, the
project's.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from capa_analyze.app.session import Session
from capa_analyze.app.settings import user_name
from capa_analyze.core.errors import CapaAnalyzeError, SpecimenError
from capa_analyze.export.specimens_excel import export_specimens
from capa_analyze.specimens import Specimen, SpecimenDatabase
from capa_analyze.specimens.database import NEW_DATABASE_DEFAULTS, NEW_DATABASE_MATERIALS
from capa_analyze.specimens.entries import (
    QUANTITY_UNITS,
    ConditioningEntry,
    EntryBase,
    MeasurementEntry,
    MountedEntry,
    NoteEntry,
    OxidizedEntry,
    balance_resolution,
)
from capa_analyze.specimens.importers import ImportReport, import_registry, import_samples_workbook

_OXIDATION_FIELDS = ("temperature_c", "duration_h", "atmosphere", "furnace")
"""The fields of an oxidation step that the next one is offered with."""


def clock_time(at: date | datetime) -> datetime:
    """When something happened, as the clock read where it happened (no zone).

    A date with no time counts as the start of that day, as in the history's order.
    """
    return at.replace(tzinfo=None) if isinstance(at, datetime) else datetime.combine(at, time())


@dataclass(frozen=True)
class ChartPoint:
    """One measurement on a specimen's chart.

    Attributes:
        entry: The entry id.
        at: When it was made, as the entry gives it.
        when: :func:`clock_time` of ``at``.
        value: The mean of its readings.
        readings: Its readings.
        phase: Its phase, or None.
        instrument: Its instrument, or None.
        note: Its note, or None.
    """

    entry: str
    at: date | datetime
    when: datetime
    value: float
    readings: tuple[float, ...]
    phase: str | None
    instrument: str | None
    note: str | None


@dataclass(frozen=True)
class ChartMark:
    """A conditioning or oxidation step on a specimen's chart: when, and what in a few words."""

    when: datetime
    text: str


@dataclass(frozen=True)
class SpecimenChartData:
    """One quantity of one item of a specimen, against the date measured.

    Attributes:
        quantity: Such as ``mass``.
        item: Such as ``wood``.
        unit: The unit of the values.
        points: The active measurements with a date, in the order they were made.
        undated: How many active measurements have no date, so are not drawn.
        marks: The specimen's active conditioning and oxidation steps with a date.
    """

    quantity: str
    item: str
    unit: str
    points: tuple[ChartPoint, ...]
    undated: int
    marks: tuple[ChartMark, ...]


def chart_choices(specimen: Specimen) -> list[tuple[str, str]]:
    """Each quantity and item among a specimen's active measurements, as ``(quantity, item)``.

    Its own item (``wood``, or ``foil`` for a foil) comes first, then the others
    by name; within an item, mass, diameter, thickness, moisture content, then
    other quantities by name.
    """
    order = list(QUANTITY_UNITS)
    found = {(m.quantity, m.item) for m in specimen.measurements()}
    return sorted(
        found,
        key=lambda pair: (
            pair[1] != specimen.item,
            pair[1],
            order.index(pair[0]) if pair[0] in order else len(order),
            pair[0],
        ),
    )


def _step_text(entry: ConditioningEntry | OxidizedEntry) -> str:
    """A step in a few words: ``oven 103 °C 24 h``, ``oxidized 400 °C 2 h``."""
    name = "oxidized" if isinstance(entry, OxidizedEntry) else entry.method.replace("_", " ")
    parts = [name]
    if entry.temperature_c is not None:
        parts.append(f"{entry.temperature_c:g} °C")
    if entry.duration_h is not None:
        parts.append(f"{entry.duration_h:g} h")
    return " ".join(parts)


def chart_data(specimen: Specimen, quantity: str, item: str) -> SpecimenChartData:
    """A specimen's active measurements of one quantity and item, for its chart.

    Superseded entries are left out. Entries with no date cannot be placed on
    the time axis; they are counted in ``undated``.
    """
    measured = specimen.measurements(quantity, item)
    points = tuple(
        ChartPoint(
            entry=m.id,
            at=m.at,
            when=clock_time(m.at),
            value=m.value,
            readings=m.readings,
            phase=m.phase,
            instrument=m.instrument,
            note=m.note,
        )
        for m in measured
        if m.at is not None
    )
    marks = tuple(
        ChartMark(clock_time(r.entry.at), _step_text(r.entry))
        for r in specimen.active()
        if isinstance(r.entry, ConditioningEntry | OxidizedEntry) and r.entry.at is not None
    )
    unit = measured[0].unit if measured else QUANTITY_UNITS.get(quantity, "")
    return SpecimenChartData(quantity, item, unit, points, len(measured) - len(points), marks)


@dataclass(frozen=True)
class MeasurementInput:
    """What the measurement form collects.

    Attributes:
        quantity: ``mass``, ``diameter``, ``thickness``, ``moisture_content`` or other.
        item: What was measured, such as ``wood``.
        readings: One or more repeat readings.
        at: Date measured.
        instrument: Balance or caliper, or None.
        phase: ``preparation``, ``before_test``, ``after_test`` or None.
        note: A note, or None.
        unit: The readings' unit; None takes the known quantity's own.
    """

    quantity: str
    item: str
    readings: tuple[float, ...]
    at: date
    instrument: str | None = None
    phase: str | None = None
    note: str | None = None
    unit: str | None = None

    def entry(self, specimen: str) -> MeasurementEntry:
        """The measurement entry for one specimen."""
        unit = self.unit or QUANTITY_UNITS.get(self.quantity, "")
        return MeasurementEntry.model_validate(
            {
                "specimen": specimen,
                "quantity": self.quantity,
                "item": self.item,
                "readings": self.readings,
                "at": self.at,
                "instrument": self.instrument,
                "resolution": balance_resolution(self.instrument, unit),
                "phase": self.phase,
                "note": self.note,
                "unit": self.unit,
                "by": user_name(),
            }
        )


class SpecimensModel(QObject):
    """State and actions of the Specimens workspace."""

    databaseChanged = Signal()
    specimensChanged = Signal()

    def __init__(self, session: Session, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.db: SpecimenDatabase | None = None

    def load(self) -> None:
        """Open the project's or the user's specimen database, if one is set."""
        try:
            self.db = self.session.specimen_database()
        except CapaAnalyzeError:
            self.db = None
        self.databaseChanged.emit()

    def _remember(self, db: SpecimenDatabase) -> None:
        self.db = db
        self.session.settings.set_specimen_database(db.root)
        if self.session.project is not None:
            self.session.project.set_specimen_database(db.root)
        self.databaseChanged.emit()

    def open(self, folder: Path) -> None:
        """Use an existing database.

        Raises:
            SpecimenError: The folder is not a specimen database.
        """
        self._remember(SpecimenDatabase.open(folder))

    def create(self, folder: Path, name: str) -> None:
        """Create a database for red oak, Douglas fir and copper foil, and use it."""
        self._remember(
            SpecimenDatabase.create(
                folder, name, materials=NEW_DATABASE_MATERIALS, defaults=NEW_DATABASE_DEFAULTS
            )
        )

    def _require(self) -> SpecimenDatabase:
        if self.db is None:
            raise CapaAnalyzeError("Open or create a specimen database first.")
        return self.db

    def specimens(self, text: str = "") -> list[Specimen]:
        """Specimens whose id, material, status, tags or glued partner contain ``text``."""
        if self.db is None:
            return []
        self.db.reload()
        needle = text.strip().lower()
        out = []
        for s in self.db.specimens():
            hay = " ".join((s.id, s.material, s.status, *s.tags, self.glued_with(s) or "")).lower()
            if needle in hay:
                out.append(s)
        return out

    def specimen(self, specimen_id: str) -> Specimen:
        """One specimen."""
        return self._require().get(specimen_id)

    def glued_with(self, specimen: Specimen) -> str | None:
        """For a specimen, the foil it is glued to; for a foil, the specimen glued to it."""
        if self.db is None:
            return None
        if specimen.is_foil:
            partner = self.db.glued_to(specimen.id)
            return None if partner is None else partner.id
        mounting = specimen.mounting()
        return None if mounting is None else mounting.foil_label

    def foil_record(self, specimen: Specimen) -> Specimen | None:
        """The foil itself for a foil, the foil glued to it for a specimen, else None."""
        if specimen.is_foil:
            return specimen
        return None if self.db is None else self.db.foil_of(specimen.id)

    def all_foils(self, specimen_ids: Sequence[str]) -> bool:
        """Whether every one of the specimens is a foil."""
        try:
            return bool(specimen_ids) and all(self.specimen(s).is_foil for s in specimen_ids)
        except (KeyError, CapaAnalyzeError):
            return False

    def any_foil(self, specimen_ids: Sequence[str]) -> bool:
        """Whether any of the specimens is a foil."""
        try:
            return any(self.specimen(s).is_foil for s in specimen_ids)
        except (KeyError, CapaAnalyzeError):
            return False

    def materials(self) -> list[str]:
        """Materials the database lists."""
        return [] if self.db is None else list(self.db.materials)

    def material_defaults(self) -> dict[str, dict[str, Any]]:
        """For each material, what a new specimen is registered with by default."""
        if self.db is None:
            return {}
        return {m: self.db.material_defaults(m) for m in self.db.materials}

    def last_oxidation(self) -> dict[str, Any]:
        """The temperature, time, atmosphere and furnace of the latest oxidation logged."""
        if self.db is None:
            return {}
        latest: OxidizedEntry | None = None
        for s in self.db.specimens():
            step = s.oxidation()
            if step is not None and (latest is None or step.recorded_utc > latest.recorded_utc):
                latest = step
        if latest is None:
            return {}
        return {k: getattr(latest, k) for k in _OXIDATION_FIELDS}

    def ids(self) -> list[str]:
        """Every specimen id."""
        return [s.id for s in self.specimens()]

    def import_file(self, path: Path, material: str | None) -> ImportReport:
        """Import a specimen registry (.toml) or samples workbook (.xlsx)."""
        db = self._require()
        if path.suffix.lower() == ".toml":
            report = import_registry(db, path, by=user_name())
        else:
            if not material:
                raise CapaAnalyzeError("Choose the material of the workbook.")
            report = import_samples_workbook(db, path, material, by=user_name())
        self.specimensChanged.emit()
        return report

    def register(
        self, material: str, number: int | None, fields: dict[str, Any], count: int = 1
    ) -> list[Specimen]:
        """Register one new specimen, or several alike numbered from ``number`` on."""
        found = self._require().register_many(
            material, count, number=number, by=user_name(), **fields
        )
        self.specimensChanged.emit()
        return list(found)

    def log(self, specimen: str, value: MeasurementInput) -> str:
        """Log one measurement; returns the entry id."""
        written = self._require().add(value.entry(specimen))
        self.specimensChanged.emit()
        return written.id

    def _add_all(self, entries: Sequence[EntryBase]) -> int:
        """Write entries already checked, then report the change once."""
        db = self._require()
        for entry in entries:
            db.add(entry)
        self.specimensChanged.emit()
        return len(entries)

    def log_measurements(
        self, value: MeasurementInput, readings: Sequence[tuple[str, tuple[float, ...]]]
    ) -> int:
        """Log the same kind of measurement for several specimens.

        Returns:
            Entries written.
        """
        entries = [
            MeasurementInput(
                value.quantity,
                value.item,
                r,
                value.at,
                value.instrument,
                value.phase,
                value.note,
                value.unit,
            ).entry(specimen)
            for specimen, r in readings
        ]
        return self._add_all(entries)

    def log_conditioning(self, specimens: Sequence[str], fields: dict[str, Any]) -> int:
        """Log one drying or conditioning step for each specimen.

        Returns:
            Entries written.
        """
        return self._add_all([self.conditioning_entry(s, fields) for s in specimens])

    def oxidation_entry(self, specimen: str, fields: dict[str, Any]) -> OxidizedEntry:
        """The oxidation step of one foil."""
        return OxidizedEntry.model_validate({"specimen": specimen, "by": user_name(), **fields})

    def log_oxidation(self, specimens: Sequence[str], fields: dict[str, Any]) -> int:
        """Log one oxidation step for each foil.

        Returns:
            Entries written.
        """
        return self._add_all([self.oxidation_entry(s, fields) for s in specimens])

    def conditioning_entry(self, specimen: str, fields: dict[str, Any]) -> ConditioningEntry:
        """The conditioning step of one specimen."""
        return ConditioningEntry.model_validate({"specimen": specimen, "by": user_name(), **fields})

    def mounting_entry(self, specimen: str, fields: dict[str, Any]) -> MountedEntry:
        """The mounting of one specimen, its foil given as typed: ``12`` or ``CU-12``.

        A number names the foil of the database's foil material. In a database
        with no foil material it is kept as a bare foil number.

        Raises:
            SpecimenError: The foil cannot be told from what was typed.
        """
        db = self._require()
        values = dict(fields)
        typed = str(values.pop("foil", None) or "").strip()
        if typed and typed.isdecimal() and not db.foil_materials():
            values["foil_number"] = int(typed)
        elif typed:
            values["foil"] = db.resolve_foil(typed)
        return MountedEntry.model_validate({"specimen": specimen, "by": user_name(), **values})

    def log_mounting(self, rows: Sequence[tuple[str, dict[str, Any]]]) -> int:
        """Log the mounting (foil, adhesive, paint) of each specimen.

        Every row is checked before any is written, so a foil that cannot be
        used leaves nothing half done.

        Returns:
            Entries written.

        Raises:
            SpecimenError: A foil cannot be found or used, or two rows give the
                same foil.
        """
        db = self._require()
        entries = [self.mounting_entry(s, fields) for s, fields in rows]
        foils = [e.foil for e in entries if e.foil is not None]
        twice = sorted({f for f in foils if foils.count(f) > 1})
        if twice:
            raise SpecimenError(
                f"{', '.join(twice)} is given for more than one specimen, but a foil is used once."
            )
        for entry in entries:
            db.check(entry)
        return self._add_all(entries)

    def replace(self, entry_id: str, entry: EntryBase) -> str:
        """Write a corrected entry of any kind; the old one stays, superseded."""
        written = self._require().supersede(entry_id, entry)
        self.specimensChanged.emit()
        return written.id

    def add_note(self, specimen: str, text: str, at: date | None = None) -> str:
        """Add a note."""
        entry = NoteEntry(specimen=specimen, text=text, at=at, by=user_name())
        written = self._require().add(entry)
        self.specimensChanged.emit()
        return written.id

    def correct(
        self, specimen: str, entry_id: str, value: MeasurementInput, reason: str | None = None
    ) -> str:
        """Replace a measurement with a corrected one; the old entry stays, superseded."""
        written = self._require().supersede(entry_id, value.entry(specimen), reason)
        self.specimensChanged.emit()
        return written.id

    def add_photo(self, specimen: str, path: Path, caption: str | None) -> str:
        """Copy a photo into the database and record it."""
        written = self._require().add_photo(specimen, path, caption, by=user_name())
        self.specimensChanged.emit()
        return written.id

    def export(self, path: Path) -> list[Path]:
        """Write the database to an Excel workbook."""
        return export_specimens(self._require(), path)
