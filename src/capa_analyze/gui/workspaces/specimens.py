"""The Specimens workspace: the lab's specimen database.

Left: every specimen with its status, dry mass and diameter (derived by the
database's rules), filtered by a search box. Right: the chosen specimen's
history, oldest first; superseded entries are struck through. Buttons log what
happens to specimens as it happens: a measurement, a weighing session over
several discs, a conditioning step, the mounting, a note, and a correction of
a measurement (which needs a reason and keeps the old entry).

Dialogs are opened through small ``ask_*`` methods so tests can answer them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from capa_analyze.gui.widgets.specimen_dialogs import (
    ConditioningDialog,
    MeasurementDialog,
    MountingDialog,
    RegisterDialog,
    WeighingSessionDialog,
)
from capa_analyze.specimens import Specimen

SPECIMEN_COLUMNS = (
    "Specimen",
    "Material",
    "Status",
    "Dry mass (g)",
    "Diameter (mm)",
    "Tags",
    "Runs",
)
HISTORY_COLUMNS = ("When", "What", "Note", "By", "Entry")


def _describe(entry: Any) -> str:
    kind = entry.kind
    if kind == "measurement":
        readings = ", ".join(repr(float(r)) for r in entry.readings)
        phase = f" ({entry.phase})" if entry.phase else ""
        return f"{entry.quantity} of {entry.item}: {readings} {entry.unit}{phase}"
    if kind == "conditioning":
        return f"conditioning: {entry.method}, {entry.temperature_c} °C, {entry.duration_h} h"
    if kind == "mounted":
        return f"mounted: foil {entry.foil_number}"
    if kind == "tested":
        return f"tested: {entry.run_id}"
    if kind == "note":
        return f"note: {entry.text}"
    if kind == "registered":
        return f"registered: {entry.material} {entry.number}"
    return str(kind)


SPECIMEN_TIPS = {
    "register": "Add a new specimen to the database",
    "session": "Weigh several specimens in one go, one row each",
    "measure": "Log a mass, diameter, thickness or moisture reading of the selected specimen",
    "condition": "Log a drying or conditioning step of the selected specimen",
    "mount": "Log how the selected specimen was mounted",
    "photo": "Add a photo of the selected specimen",
    "note": "Add a note to the selected specimen",
    "correct": "Replace the selected measurement with a corrected one; the old one stays, struck through",
}
"""Hover text of each action when it can be used."""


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
        self.filter.setPlaceholderText("Filter: id, material, status or tag")
        self.filter.textChanged.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(self.db_label, 1)
        top.addWidget(open_button)
        top.addWidget(new_button)
        top.addWidget(self.import_button)
        top.addWidget(self.export_button)

        self.table = QTableWidget(0, len(SPECIMEN_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(SPECIMEN_COLUMNS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._show_history)
        self.history = QTableWidget(0, len(HISTORY_COLUMNS))
        self.history.itemSelectionChanged.connect(self._update_buttons)
        self.history.setHorizontalHeaderLabels(list(HISTORY_COLUMNS))
        self.history.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history.horizontalHeader().setStretchLastSection(True)
        self.derived = QLabel("")
        self.derived.setWordWrap(True)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.filter)
        left_layout.addWidget(self.table, 1)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self.derived)
        right_layout.addWidget(self.history, 1)
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)

        # The actions in rows by what they act on, so they fit a laptop's width: the
        # database, then the selected specimen.
        self.buttons: dict[str, QPushButton] = {}
        actions = QGridLayout()
        rows = (
            (
                "Database:",
                (
                    ("register", "Register specimen…", self.request_register),
                    ("session", "Weighing session…", self.request_session),
                ),
            ),
            (
                "Selected specimen:",
                (
                    ("measure", "Log measurement…", self.request_measurement),
                    ("condition", "Log conditioning…", self.request_conditioning),
                    ("mount", "Log mounting…", self.request_mounting),
                ),
            ),
            (
                "",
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
        actions.setColumnStretch(4, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        layout.addLayout(actions)
        model.databaseChanged.connect(self.refresh)
        model.specimensChanged.connect(self.refresh)
        self.refresh()

    # Display

    def selected_id(self) -> str | None:
        """The selected specimen's id, or None."""
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return None if item is None else item.text()

    def selected_entry(self) -> str | None:
        """The selected history entry's id, or None."""
        rows = self.history.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.history.item(rows[0].row(), len(HISTORY_COLUMNS) - 1)
        return None if item is None else item.text()

    def refresh(self) -> None:
        """Reload the specimen list, keeping the selection."""
        db = self.model.db
        self.db_label.setText(
            "No specimen database open. Open one, or create one for the lab."
            if db is None
            else f"Specimen database: {db.name} ({db.root})"
            + (f"  —  {len(db.problems)} file(s) to check" if db.problems else "")
        )
        self.import_button.setEnabled(db is not None)
        self.export_button.setEnabled(db is not None)
        keep = self.selected_id()
        specimens = self.model.specimens(self.filter.text())
        self.table.setRowCount(len(specimens))
        for row, s in enumerate(specimens):
            dry, dia = s.dry_mass(), s.diameter()
            values = (
                s.id,
                s.material,
                s.status,
                "" if dry is None else f"{dry.value:.5f}",
                "" if dia is None else f"{dia.value:.4f}",
                ", ".join(s.tags),
                ", ".join(s.run_ids()),
            )
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
            if s.id == keep:
                self.table.selectRow(row)
        self.table.resizeColumnsToContents()
        self._show_history()

    def _update_buttons(self) -> None:
        """Grey each action until what it acts on exists, and say why on hover."""
        db = self.model.db is not None
        chosen = db and self.selected_id() is not None
        entry = chosen and self.selected_entry() is not None
        for key, button in self.buttons.items():
            if key in ("register", "session"):
                on, why = db, "Open or create a specimen database first"
            elif key == "correct":
                on, why = entry, "Select a measurement in the history on the right first"
            else:
                on, why = chosen, "Select a specimen in the list first"
            button.setEnabled(on)
            button.setToolTip(SPECIMEN_TIPS[key] if on else why)

    def _show_history(self) -> None:
        self._update_buttons()
        sid = self.selected_id()
        if sid is None or self.model.db is None:
            self.history.setRowCount(0)
            self.derived.setText("Choose a specimen to see its history.")
            return
        try:
            s: Specimen = self.model.specimen(sid)
        except (KeyError, CapaAnalyzeError):
            self.history.setRowCount(0)
            return
        lines = [f"<b>{s.id}</b> — {s.material}, {s.status}"]
        for label, derived in (("Dry mass", s.dry_mass()), ("Diameter", s.diameter())):
            if derived is not None:
                lines.append(f"{label}: {derived.value!r} {derived.unit} — {derived.rule}")
        self.derived.setText("<br>".join(lines))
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
        self.history.resizeColumnsToContents()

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
            material, number, fields = value
            found = self._run(
                "The specimen was not registered",
                lambda: self.model.register(material, number, fields),
            )
            if found is not None:
                self.filter.setText("")
                self.show_info("Registered", f"New specimen {found.id}.")

    def request_measurement(self) -> None:
        """Log a measurement of the selected specimen."""
        sid = self._need_selection()
        if sid is None:
            return
        value = self.ask_measurement(sid)
        if value is not None:
            self._run("The measurement was not logged", lambda: self.model.log(sid, value))

    def request_session(self) -> None:
        """Log one kind of measurement for many specimens."""
        ids = [s.id for s in self.model.specimens(self.filter.text())]
        value = self.ask_session(ids)
        if value is not None:
            common, rows = value
            count = self._run(
                "The session was not logged", lambda: self.model.log_session(common, rows)
            )
            if count:
                self.show_info("Weighing session logged", f"{count} measurement(s) written.")

    def request_conditioning(self) -> None:
        """Log a drying or conditioning step of the selected specimen."""
        sid = self._need_selection()
        if sid is None:
            return
        fields = self.ask_conditioning(sid)
        if fields is not None:
            self._run("Not logged", lambda: self.model.log_conditioning(sid, fields))

    def request_mounting(self) -> None:
        """Log the mounting of the selected specimen."""
        sid = self._need_selection()
        if sid is None:
            return
        fields = self.ask_mounting(sid)
        if fields is not None:
            self._run("Not logged", lambda: self.model.log_mounting(sid, fields))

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
        """Replace the selected measurement with a corrected one."""
        sid = self._need_selection()
        entry = self.selected_entry()
        if sid is None or entry is None:
            self.show_error("Nothing to correct", "Choose a measurement in the history first.")
            return
        value = self.ask_measurement(sid, f"Correct {entry} of {sid}")
        if value is None:
            return
        self._run("Not corrected", lambda: self.model.correct(sid, entry, value))

    def _need_selection(self) -> str | None:
        sid = self.selected_id()
        if sid is None:
            self.show_error("Choose a specimen", "Select a specimen in the list first.")
        return sid

    # Dialogs

    def ask_measurement(self, specimen: str, title: str = "") -> MeasurementInput | None:
        """A measurement, or None when cancelled."""
        dialog = MeasurementDialog(specimen, self, title)
        return (
            dialog.result_value if dialog.exec() == MeasurementDialog.DialogCode.Accepted else None
        )

    def ask_session(
        self, ids: list[str]
    ) -> tuple[MeasurementInput, list[tuple[str, tuple[float, ...]]]] | None:
        """A weighing session, or None."""
        dialog = WeighingSessionDialog(ids, self)
        return (
            dialog.result_value
            if dialog.exec() == WeighingSessionDialog.DialogCode.Accepted
            else None
        )

    def ask_register(self, materials: list[str]) -> tuple[str, int | None, dict[str, Any]] | None:
        """A new specimen's fields, or None."""
        dialog = RegisterDialog(materials, self)
        return dialog.result_value if dialog.exec() == RegisterDialog.DialogCode.Accepted else None

    def ask_conditioning(self, specimen: str) -> dict[str, Any] | None:
        """A conditioning step, or None."""
        dialog = ConditioningDialog(specimen, self)
        return (
            dialog.result_value if dialog.exec() == ConditioningDialog.DialogCode.Accepted else None
        )

    def ask_mounting(self, specimen: str) -> dict[str, Any] | None:
        """The mounting, or None."""
        dialog = MountingDialog(specimen, self)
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
