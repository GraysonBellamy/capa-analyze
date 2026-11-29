"""View-model of the Specimens workspace: the lab's specimen database.

Holds the open database and turns what the forms collect into entries. Every
change is a new entry; a correction supersedes an entry with a reason. The
database is the one the project names, else the user's default; opening or
creating one here makes it the user's default and, with a project open, the
project's.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from capa_analyze.app.session import Session
from capa_analyze.app.settings import user_name
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.specimens_excel import export_specimens
from capa_analyze.specimens import Specimen, SpecimenDatabase
from capa_analyze.specimens.entries import (
    QUANTITY_UNITS,
    ConditioningEntry,
    EntryBase,
    MeasurementEntry,
    MountedEntry,
    NoteEntry,
    balance_resolution,
)
from capa_analyze.specimens.importers import ImportReport, import_registry, import_samples_workbook

DEFAULT_MATERIALS = {"Red Oak": "RO", "Douglas Fir": "DF"}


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
        """Create a database for red oak and Douglas fir and use it."""
        self._remember(SpecimenDatabase.create(folder, name, materials=DEFAULT_MATERIALS))

    def _require(self) -> SpecimenDatabase:
        if self.db is None:
            raise CapaAnalyzeError("Open or create a specimen database first.")
        return self.db

    def specimens(self, text: str = "") -> list[Specimen]:
        """Specimens whose id, material, status or tags contain ``text``."""
        if self.db is None:
            return []
        self.db.reload()
        needle = text.strip().lower()
        out = []
        for s in self.db.specimens():
            hay = " ".join((s.id, s.material, s.status, *s.tags)).lower()
            if needle in hay:
                out.append(s)
        return out

    def specimen(self, specimen_id: str) -> Specimen:
        """One specimen."""
        return self._require().get(specimen_id)

    def materials(self) -> list[str]:
        """Materials the database lists."""
        return [] if self.db is None else list(self.db.materials)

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

    def register(self, material: str, number: int | None, fields: dict[str, Any]) -> Specimen:
        """Register a new specimen."""
        found = self._require().register(material, number=number, by=user_name(), **fields)
        self.specimensChanged.emit()
        return found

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
        return self._add_all(
            [
                ConditioningEntry.model_validate({"specimen": s, "by": user_name(), **fields})
                for s in specimens
            ]
        )

    def log_mounting(self, rows: Sequence[tuple[str, dict[str, Any]]]) -> int:
        """Log the mounting (foil, adhesive, paint) of each specimen.

        Returns:
            Entries written.
        """
        return self._add_all(
            [
                MountedEntry.model_validate({"specimen": s, "by": user_name(), **fields})
                for s, fields in rows
            ]
        )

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
