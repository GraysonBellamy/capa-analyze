"""The Specimens workspace: the lab's specimen database.

Left: every specimen and foil with its status, mass and diameter (derived by
the database's rules) and what it is glued to, filtered by a search box.
Right: the chosen specimen's history, oldest first; superseded entries are
struck through. Under it, a chart of its measurements against the date, one
quantity of one item at a time: clicking a point selects its entry in the
history, and selecting an entry rings its point. Buttons log what happens to
specimens as it happens: a measurement, a conditioning step, a foil's
oxidation and the mounting, for one selected specimen or several; and for one
specimen a photo, a note, and a correction of an entry (which keeps the old
entry).

Dialogs are opened through small ``ask_*`` methods so tests can answer them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.messages import LOG
from capa_analyze.gui.viewmodels.specimens import MeasurementInput, SpecimensModel
from capa_analyze.gui.widgets.new_folder_dialog import ask_new_folder
from capa_analyze.gui.widgets.specimen_chart import SpecimenChart
from capa_analyze.gui.widgets.specimen_dialogs import (
    ConditioningDialog,
    MeasurementDialog,
    MeasurementsDialog,
    MountingDialog,
    OxidationDialog,
    RegisterDialog,
)
from capa_analyze.specimens import Derived, Specimen
from capa_analyze.specimens.entries import OxidizedEntry, instrument_name

SPECIMEN_COLUMNS = (
    "Specimen",
    "Material",
    "Status",
    "Mass (g)",
    "Diameter (mm)",
    "Glued to",
    "Tags",
    "Runs",
)
COLUMN_TIPS = {
    "Mass (g)": "A specimen's dry mass; a foil's latest mass before gluing",
    "Glued to": "A specimen's foil; the specimen glued to a foil",
}
HISTORY_COLUMNS = ("When", "What", "Note", "By", "Entry")


def oxidation_text(entry: OxidizedEntry) -> str:
    """An oxidation step in words: ``400 °C for 2 h in air``."""
    parts = []
    if entry.temperature_c is not None:
        parts.append(f"{entry.temperature_c:g} °C")
    if entry.duration_h is not None:
        parts.append(f"for {entry.duration_h:g} h")
    if entry.atmosphere:
        parts.append(f"in {entry.atmosphere}")
    if entry.furnace:
        parts.append(f"({entry.furnace})")
    return " ".join(parts) or "no details given"


def _size(derived: Derived | None, foil: Specimen) -> str | None:
    """A foil's diameter or thickness, marked when it is the nominal value."""
    if derived is None:
        return None
    nominal = derived.entries == (foil.registration.id,)
    return f"{derived.value:g} {derived.unit}" + (" (nominal)" if nominal else "")


def foil_text(foil: Specimen) -> str:
    """A foil's mass, size and oxidation, in one line."""
    mass = foil.foil_mass()
    parts = [
        "not weighed" if mass is None else f"{mass.value!r} g",
        *(
            f"{label} {shown}"
            for label, shown in (
                ("diameter", _size(foil.diameter(), foil)),
                ("thickness", _size(foil.thickness(), foil)),
            )
            if shown is not None
        ),
    ]
    step = foil.oxidation()
    parts.append("not oxidized" if step is None else f"oxidized at {oxidation_text(step)}")
    return "; ".join(parts)


def _describe(entry: Any) -> str:
    kind = entry.kind
    if kind == "measurement":
        readings = ", ".join(repr(float(r)) for r in entry.readings)
        phase = f" ({entry.phase})" if entry.phase else ""
        used = f", {instrument_name(entry.instrument)}" if entry.instrument else ""
        return f"{entry.quantity} of {entry.item}: {readings} {entry.unit}{phase}{used}"
    if kind == "conditioning":
        return f"conditioning: {entry.method}, {entry.temperature_c} °C, {entry.duration_h} h"
    if kind == "oxidized":
        return f"oxidized: {oxidation_text(entry)}"
    if kind == "mounted":
        label = entry.foil_label
        return "mounted" if label is None else f"mounted on {label}"
    if kind == "tested":
        return f"tested: {entry.run_id}"
    if kind == "note":
        return f"note: {entry.text}"
    if kind == "registered":
        return f"registered: {entry.material} {entry.number}"
    return str(kind)


SPECIMEN_TIPS = {
    "register": "Add new specimens or foils to the database",
    "measure": "Log a mass, diameter, thickness or moisture reading of the selected specimens",
    "condition": "Log a drying or conditioning step of the selected specimens",
    "oxidize": "Log the oxidation of the selected foils",
    "mount": "Log how the selected specimens were mounted, and the foil each is glued to",
    "photo": "Add a photo of the selected specimen",
    "note": "Add a note to the selected specimen",
    "correct": "Replace the selected entry with a corrected one; the old one stays, struck through",
}
"""Hover text of each action when it can be used."""

SEVERAL = ("measure", "condition", "oxidize", "mount")
"""Actions that take one selected specimen or several."""


class SpecimensWorkspace(QWidget):
    """Browse the specimen database and log what happens to specimens."""

    def __init__(self, model: SpecimensModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.db_label = QLabel("No specimen database open.")
        self.db_label.setWordWrap(True)
        open_button = QPushButton("Open database…")
        open_button.clicked.connect(self.request_open)
        new_button = QPushButton("New database…")
        new_button.clicked.connect(self.request_create)
        self.import_button = QPushButton("Import specimen list or workbook…")
        self.import_button.setToolTip(
            "Import a specimens.toml list or a samples workbook (.xlsx) into this database"
        )
        self.import_button.clicked.connect(self.request_import)
        self.export_button = QPushButton("Export to Excel…")
        self.export_button.clicked.connect(self.request_export)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter: id, material, status, tag or what it is glued to")
        self.filter.textChanged.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(self.db_label, 1)
        top.addWidget(open_button)
        top.addWidget(new_button)
        top.addWidget(self.import_button)
        top.addWidget(self.export_button)

        self.table = QTableWidget(0, len(SPECIMEN_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(SPECIMEN_COLUMNS))
        for col, title in enumerate(SPECIMEN_COLUMNS):
            header = self.table.horizontalHeaderItem(col)
            if title in COLUMN_TIPS and header is not None:
                header.setToolTip(COLUMN_TIPS[title])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._show_history)
        self.history = QTableWidget(0, len(HISTORY_COLUMNS))
        self.history.itemSelectionChanged.connect(self._entry_chosen)
        self.history.setHorizontalHeaderLabels(list(HISTORY_COLUMNS))
        self.history.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history.horizontalHeader().setStretchLastSection(True)
        self.derived = QLabel("")
        self.derived.setWordWrap(True)
        self.chart = SpecimenChart()
        self.chart.entryClicked.connect(self.select_entry)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.filter)
        left_layout.addWidget(self.table, 1)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self.derived)
        # The chart under the history; dragging the handle down hides it.
        below = QSplitter(Qt.Orientation.Vertical)
        below.setObjectName("specimens_history")
        below.addWidget(self.history)
        below.addWidget(self.chart)
        below.setStretchFactor(0, 3)
        below.setStretchFactor(1, 2)
        right_layout.addWidget(below, 1)
        splitter = QSplitter()
        splitter.setObjectName("specimens_main")
        splitter.addWidget(left)
        splitter.addWidget(right)

        # The actions in rows by what they act on, so they fit a laptop's width: the
        # database, the selected specimens, then those that take only one.
        self.buttons: dict[str, QPushButton] = {}
        actions = QGridLayout()
        rows = (
            ("Database:", (("register", "Register specimens…", self.request_register),)),
            (
                "One or more selected:",
                (
                    ("measure", "Log measurement…", self.request_measurement),
                    ("condition", "Log conditioning…", self.request_conditioning),
                    ("oxidize", "Log oxidation…", self.request_oxidation),
                    ("mount", "Log mounting…", self.request_mounting),
                ),
            ),
            (
                "One selected:",
                (
                    ("photo", "Add photo…", self.request_photo),
                    ("note", "Add note…", self.request_note),
                    ("correct", "Correct selected entry…", self.request_correction),
                ),
            ),
        )
        for row, (title, buttons) in enumerate(rows):
            actions.addWidget(QLabel(title), row, 0)
            for col, (key, label, slot) in enumerate(buttons, start=1):
                button = QPushButton(label)
                button.clicked.connect(slot)
                actions.addWidget(button, row, col)
                self.buttons[key] = button
        actions.setColumnStretch(5, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        layout.addLayout(actions)
        model.databaseChanged.connect(self.refresh)
        model.specimensChanged.connect(self.refresh)
        self.refresh()

    # Display

    def selected_ids(self) -> list[str]:
        """The selected specimens' ids, in the order the list shows them."""
        rows = sorted(index.row() for index in self.table.selectionModel().selectedRows())
        items = (self.table.item(row, 0) for row in rows)
        return [item.text() for item in items if item is not None]

    def selected_id(self) -> str | None:
        """The selected specimen's id; None when none or several are selected."""
        ids = self.selected_ids()
        return ids[0] if len(ids) == 1 else None

    def selected_entry(self) -> str | None:
        """The selected history entry's id, or None."""
        rows = self.history.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.history.item(rows[0].row(), len(HISTORY_COLUMNS) - 1)
        return None if item is None else item.text()

    def select_entry(self, entry: str) -> None:
        """Select an entry in the history, by its id, and scroll to it."""
        for row in range(self.history.rowCount()):
            item = self.history.item(row, len(HISTORY_COLUMNS) - 1)
            if item is not None and item.text() == entry:
                self.history.selectRow(row)
                self.history.scrollToItem(item)
                return

    def _entry_chosen(self) -> None:
        self._update_buttons()
        self.chart.select_entry(self.selected_entry())

    def refresh(self) -> None:
        """Reload the specimen list, keeping the selection of the specimens still shown."""
        db = self.model.db
        self.db_label.setText(
            "No specimen database open. Open one, or create one for the lab."
            if db is None
            else f"Specimen database: {db.name} ({db.root})"
            + (f"  —  {len(db.problems)} problem(s) to check" if db.problems else "")
        )
        self.import_button.setEnabled(db is not None)
        self.export_button.setEnabled(db is not None)
        keep = set(self.selected_ids())
        specimens = self.model.specimens(self.filter.text())
        # Rows are refilled in place, so a selection left on a row would move to
        # whichever specimen lands there.
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(specimens))
        for row, s in enumerate(specimens):
            mass = s.foil_mass() if s.is_foil else s.dry_mass()
            dia = s.diameter()
            values = (
                s.id,
                s.material,
                s.status,
                "" if mass is None else f"{mass.value:.5f}",
                "" if dia is None else f"{dia.value:.4f}",
                self.model.glued_with(s) or "",
                ", ".join(s.tags),
                ", ".join(s.run_ids()),
            )
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
            if s.id in keep:
                self.table.selectionModel().select(
                    self.table.model().index(row, 0),
                    QItemSelectionModel.SelectionFlag.Select
                    | QItemSelectionModel.SelectionFlag.Rows,
                )
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self._show_history()

    def _update_buttons(self) -> None:
        """Grey each action until what it acts on exists, and say why on hover."""
        db = self.model.db is not None
        ids = self.selected_ids() if db else []
        count = len(ids)
        chosen = count == 1
        entry = chosen and self.selected_entry() is not None
        none = "Select a specimen in the list first"
        for key, button in self.buttons.items():
            if key == "register":
                on, why = db, "Open or create a specimen database first"
            elif key == "oxidize" and count > 0:
                on = self.model.all_foils(ids)
                why = "Select only foils: oxidation is logged for foils"
            elif key == "mount" and count > 0:
                on = not self.model.any_foil(ids)
                why = "Select the specimens, not their foils: a mounting names the foil"
            elif key in SEVERAL:
                on, why = count > 0, f"{none} (Ctrl or Shift selects several)"
            elif key == "correct":
                on, why = entry, "Select an entry in the history on the right first"
            else:
                on, why = chosen, "Select only one specimen" if count > 1 else none
            button.setEnabled(on)
            button.setToolTip(SPECIMEN_TIPS[key] if on else why)

    def _show_history(self) -> None:
        self._update_buttons()
        sid = self.selected_id()
        if sid is None or self.model.db is None:
            self.history.setRowCount(0)
            count = len(self.selected_ids())
            self.derived.setText(
                f"{count} specimens selected. Select one to see its history."
                if count > 1
                else "Choose a specimen to see its history."
            )
            self.chart.show_specimen(
                None,
                "Select one specimen to chart its measurements."
                if count > 1
                else "Choose a specimen to chart its measurements.",
            )
            return
        try:
            s: Specimen = self.model.specimen(sid)
        except (KeyError, CapaAnalyzeError):
            self.history.setRowCount(0)
            self.chart.show_specimen(None)
            return
        self.derived.setText("<br>".join(self._summary(s)))
        self.chart.show_specimen(s)
        # Rows are refilled in place, so the selected entry is kept by its id: left
        # on its row, the selection would move to whichever entry lands there.
        keep = self.selected_entry()
        self.history.blockSignals(True)
        self.history.clearSelection()
        self.history.setRowCount(len(s.entries))
        struck = QFont()
        struck.setStrikeOut(True)
        for row, record in enumerate(s.entries):
            e = record.entry
            values = (str(e.at or "—"), _describe(e), e.note or "", e.by, record.id)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if not record.active:
                    item.setFont(struck)
                    item.setToolTip(f"Superseded by {record.superseded_by}")
                self.history.setItem(row, col, item)
        if keep is not None:
            self.select_entry(keep)
        self.history.blockSignals(False)
        self.history.resizeColumnsToContents()
        self._entry_chosen()

    def _summary(self, s: Specimen) -> list[str]:
        """The lines above the history: what it is, its derived values, its foil."""
        partner = self.model.glued_with(s)
        values: tuple[tuple[str, Derived | None], ...]
        if s.is_foil:
            glued = f"glued to {partner}" if partner else "not glued yet"
            lines = [f"<b>{s.id}</b> — {s.material}, {s.status}, {glued}"]
            values = (
                ("Mass", s.foil_mass()),
                ("Diameter", s.diameter()),
                ("Thickness", s.thickness()),
            )
        else:
            lines = [f"<b>{s.id}</b> — {s.material}, {s.status}"]
            values = (("Dry mass", s.dry_mass()), ("Diameter", s.diameter()))
        for label, derived in values:
            if derived is not None:
                lines.append(f"{label}: {derived.value!r} {derived.unit} — {derived.rule}")
        if s.is_foil:
            step = s.oxidation()
            if step is not None:
                lines.append(f"Oxidized: {oxidation_text(step)} ({step.at or 'date not given'})")
        elif partner is not None:
            foil = self.model.foil_record(s)
            own = s.foil_mass()  # a foil mass logged on the specimen itself
            if foil is not None:
                partner += f" — {foil_text(foil)}"
            elif own is not None:
                partner += f" — {own.value!r} g"
            lines.append(f"Foil: {partner}")
        return lines

    # Actions

    def _run(self, title: str, action: Any) -> Any:
        try:
            return action()
        except (CapaAnalyzeError, OSError, ValueError, KeyError) as exc:
            self.show_error(title, str(exc))
            return None

    def request_open(self) -> None:
        """Choose an existing database folder."""
        folder = self.ask_folder("Open a specimen database folder")
        if folder is not None:
            self._run("The database could not be opened", lambda: self.model.open(folder))

    def request_create(self) -> None:
        """Create a database in a new folder."""
        folder = self.ask_new_folder()
        if folder is None:
            return
        name = self.ask_text("Name the database", "A name for the database:", "lab")
        if name:
            self._run("The database could not be created", lambda: self.model.create(folder, name))

    def request_import(self) -> None:
        """Import a specimen registry or samples workbook."""
        path = self.ask_import_file()
        if path is None:
            return
        material = None
        if path.suffix.lower() != ".toml":
            material = self.ask_choice(
                "Material", "Material of this workbook:", self.model.materials()
            )
            if material is None:
                return
        report = self._run("The import failed", lambda: self.model.import_file(path, material))
        if report is not None:
            text = f"{len(report.written)} entries written, {len(report.skipped)} already there."
            if report.problems:
                shown = report.problems[:20]
                more = len(report.problems) - len(shown)
                text += "\n\nTo check:\n" + "\n".join(shown)
                if more:
                    text += f"\n… and {more} more."
            self.show_info("Import done", text)

    def request_register(self) -> None:
        """Register a new specimen."""
        value = self.ask_register(self.model.materials())
        if value is not None:
            material, number, fields, count = value
            found = self._run(
                "Not registered",
                lambda: self.model.register(material, number, fields, count),
            )
            if found:
                self.filter.setText("")
                if len(found) == 1:
                    self.show_info("Registered", f"New specimen {found[0].id}.")
                else:
                    self.show_info(
                        "Registered",
                        f"{len(found)} new specimens, {found[0].id} to {found[-1].id}.",
                    )

    def request_measurement(self) -> None:
        """Log a measurement of the selected specimens: one form, or a row each."""
        ids = self._need_specimens()
        if len(ids) == 1:
            value = self.ask_measurement(ids[0])
            if value is not None:
                self._run("The measurement was not logged", lambda: self.model.log(ids[0], value))
        elif ids:
            filled = self.ask_measurements(ids)
            if filled is not None:
                common, rows = filled
                count = self._run(
                    "The measurements were not logged",
                    lambda: self.model.log_measurements(common, rows),
                )
                if count:
                    self.show_info("Measurements logged", f"{count} measurement(s) written.")

    def request_conditioning(self) -> None:
        """Log a drying or conditioning step of the selected specimens."""
        ids = self._need_specimens()
        if not ids:
            return
        fields = self.ask_conditioning(ids)
        if fields is not None:
            count = self._run("Not logged", lambda: self.model.log_conditioning(ids, fields))
            if count and count > 1:
                self.show_info("Conditioning logged", f"Logged for {count} specimens.")

    def request_oxidation(self) -> None:
        """Log the oxidation of the selected foils."""
        ids = self._need_specimens()
        if not ids:
            return
        fields = self.ask_oxidation(ids)
        if fields is not None:
            count = self._run("Not logged", lambda: self.model.log_oxidation(ids, fields))
            if count and count > 1:
                self.show_info("Oxidation logged", f"Logged for {count} foils.")

    def request_mounting(self) -> None:
        """Log the mounting of the selected specimens."""
        ids = self._need_specimens()
        if not ids:
            return
        rows = self.ask_mounting(ids)
        if rows is not None:
            count = self._run("Not logged", lambda: self.model.log_mounting(rows))
            if count and count > 1:
                self.show_info("Mounting logged", f"Logged for {count} specimens.")

    def request_photo(self) -> None:
        """Copy a photo into the database for the selected specimen."""
        sid = self._need_selection()
        if sid is None:
            return
        path = self.ask_photo_file()
        if path is None:
            return
        caption = self.ask_text("Caption", "What does the photo show?", "")
        self._run("The photo was not added", lambda: self.model.add_photo(sid, path, caption))

    def request_export(self) -> None:
        """Write the whole database to an Excel workbook."""
        path = self.ask_export_file()
        if path is None:
            return
        files = self._run("The export failed", lambda: self.model.export(path))
        if files:
            self.show_info("Export written", "\n".join(str(p) for p in files))

    def request_note(self) -> None:
        """Add a note to the selected specimen."""
        sid = self._need_selection()
        if sid is None:
            return
        text = self.ask_text(f"Note on {sid}", "Note:", "")
        if text:
            self._run("The note was not added", lambda: self.model.add_note(sid, text))

    def request_correction(self) -> None:
        """Replace the selected entry with a corrected one, asked for in the form of its kind."""
        sid = self._need_selection()
        entry = self.selected_entry()
        if sid is None or entry is None:
            self.show_error("Nothing to correct", "Choose an entry in the history first.")
            return
        kind = self._run("Not corrected", lambda: self.model.specimen(sid).record(entry).entry.kind)
        if kind == "measurement":
            value = self.ask_measurement(sid, f"Correct {entry} of {sid}")
            if value is not None:
                self._run("Not corrected", lambda: self.model.correct(sid, entry, value))
        elif kind == "mounted":
            rows = self.ask_mounting([sid])
            if rows:
                self._run(
                    "Not corrected",
                    lambda: self.model.replace(entry, self.model.mounting_entry(sid, rows[0][1])),
                )
        elif kind == "oxidized":
            fields = self.ask_oxidation([sid])
            if fields is not None:
                self._run(
                    "Not corrected",
                    lambda: self.model.replace(entry, self.model.oxidation_entry(sid, fields)),
                )
        elif kind == "conditioning":
            fields = self.ask_conditioning([sid])
            if fields is not None:
                self._run(
                    "Not corrected",
                    lambda: self.model.replace(entry, self.model.conditioning_entry(sid, fields)),
                )
        elif kind is not None:
            self.show_error(
                "Not corrected here",
                "Measurements, conditioning, oxidation and mountings can be corrected here. For "
                "another entry, add a note saying what is wrong.",
            )

    def _need_specimens(self) -> list[str]:
        ids = self.selected_ids()
        if not ids:
            self.show_error("Choose specimens", "Select one or more specimens in the list first.")
        return ids

    def _need_selection(self) -> str | None:
        sid = self.selected_id()
        if sid is None:
            self.show_error("Choose a specimen", "Select a specimen in the list first.")
        return sid

    # Dialogs

    def _item(self, ids: list[str]) -> str:
        """The item a measurement of these specimens is of, unless changed: foil for foils."""
        return "foil" if self.model.all_foils(ids) else "wood"

    def ask_measurement(self, specimen: str, title: str = "") -> MeasurementInput | None:
        """A measurement, or None when cancelled."""
        settings = self.model.session.settings
        dialog = MeasurementDialog(
            specimen, self, title, settings.length_unit(), self._item([specimen])
        )
        if dialog.exec() != MeasurementDialog.DialogCode.Accepted:
            return None
        settings.set_length_unit(dialog.length_unit.currentText())
        return dialog.result_value

    def ask_measurements(
        self, ids: list[str]
    ) -> tuple[MeasurementInput, list[tuple[str, tuple[float, ...]]]] | None:
        """One kind of measurement with a row of readings per specimen, or None."""
        settings = self.model.session.settings
        dialog = MeasurementsDialog(ids, self, settings.length_unit(), self._item(ids))
        if dialog.exec() != MeasurementsDialog.DialogCode.Accepted:
            return None
        settings.set_length_unit(dialog.length_unit.currentText())
        return dialog.result_value

    def ask_register(
        self, materials: list[str]
    ) -> tuple[str, int | None, dict[str, Any], int] | None:
        """New specimens' material, first number, fields and count, or None."""
        dialog = RegisterDialog(materials, self, self.model.material_defaults())
        return dialog.result_value if dialog.exec() == RegisterDialog.DialogCode.Accepted else None

    def ask_conditioning(self, specimens: list[str]) -> dict[str, Any] | None:
        """A conditioning step, or None."""
        dialog = ConditioningDialog(specimens, self)
        return (
            dialog.result_value if dialog.exec() == ConditioningDialog.DialogCode.Accepted else None
        )

    def ask_oxidation(self, specimens: list[str]) -> dict[str, Any] | None:
        """An oxidation step, offered with the last one logged, or None."""
        dialog = OxidationDialog(specimens, self, self.model.last_oxidation())
        return dialog.result_value if dialog.exec() == OxidationDialog.DialogCode.Accepted else None

    def ask_mounting(self, specimens: list[str]) -> list[tuple[str, dict[str, Any]]] | None:
        """Each specimen's mounting, or None."""
        dialog = MountingDialog(specimens, self)
        return dialog.result_value if dialog.exec() == MountingDialog.DialogCode.Accepted else None

    def ask_photo_file(self) -> Path | None:
        """A photo file, or None."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Add a photo", str(Path.home()), "Images (*.jpg *.jpeg *.png *.tif *.tiff)"
        )
        return Path(path) if path else None

    def ask_export_file(self) -> Path | None:
        """Where to write the workbook, or None."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export the specimen database",
            str(Path.home() / "specimens.xlsx"),
            "Excel (*.xlsx)",
        )
        return Path(path) if path else None

    def ask_text(self, title: str, label: str, default: str) -> str | None:
        """One line of text, or None."""
        text, ok = QInputDialog.getText(self, title, label, text=default)
        return text.strip() if ok and text.strip() else None

    def ask_choice(self, title: str, label: str, options: list[str]) -> str | None:
        """One of the options, or None."""
        value, ok = QInputDialog.getItem(self, title, label, options, 0, False)
        return value if ok else None

    def ask_folder(self, title: str) -> Path | None:
        """An existing folder, or None."""
        path = QFileDialog.getExistingDirectory(self, title, str(Path.home()))
        return Path(path) if path else None

    def ask_new_folder(self) -> Path | None:
        """A new folder for a database, or None."""
        return ask_new_folder(
            self,
            "New specimen database",
            "A specimen database holds the lab's specimens and their weighings. A lab usually "
            "keeps one, on a shared drive; ask before making another.",
            "capa-specimens",
            Path.home(),
            "Create database folder",
        )

    def ask_import_file(self) -> Path | None:
        """A registry or workbook to import, or None."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import a specimen list or workbook",
            str(Path.home()),
            "Specimen list or workbook (*.toml *.xlsx)",
        )
        return Path(path) if path else None

    def show_error(self, title: str, message: str) -> None:
        """Tell the user something went wrong."""
        LOG.add(f"{title}: {message}", "error")
        QMessageBox.warning(self, title, message)

    def show_info(self, title: str, message: str) -> None:
        """Tell the user something worked."""
        LOG.add(f"{title}: {message}")
        QMessageBox.information(self, title, message)


__all__ = ["SpecimensWorkspace"]
