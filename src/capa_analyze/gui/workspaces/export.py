"""The Export workspace: choose what to export and in which formats, see the files, write them.

Choose the open run or one of the project's groups. Under **Data**, tick the
tables (a run's results, balance readings and IR frames; a group's average)
and their formats (Excel, CSV, Parquet: the same columns in each). Under
**Images and documents**, tick plots, the report, IR temperature maps or the
video. Anything the result does not have is greyed out and says why. The
table lists each file before anything is written. Export writes them in a
worker process (Cancel stops it), and the choice is kept for next time.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.app.exports import Target
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.plan import PlannedFile
from capa_analyze.gui.messages import StatusLine
from capa_analyze.gui.viewmodels.export import UNAVAILABLE, Choice, ExportModel
from capa_analyze.gui.widgets.hint import hint

COLUMNS = ("File", "Contains", "Rows", "Columns")


class ExportWorkspace(QWidget):
    """Choose a target, the data and its formats, and other items; see the files; write them."""

    def __init__(self, model: ExportModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self._kind: str | None = None
        self._open_run: Target | None = None
        self._available: set[str] = set()
        self.boxes: dict[str, dict[str, QCheckBox]] = {"data": {}, "formats": {}, "also": {}}
        self.target_box = QComboBox()
        self.target_box.currentIndexChanged.connect(lambda _i: self._target_changed())
        self.data_group = QGroupBox("Data")
        self.data_grid = QGridLayout()
        self.format_row = QHBoxLayout()
        data_layout = QVBoxLayout(self.data_group)
        data_layout.addLayout(self.data_grid)
        data_layout.addLayout(self.format_row)
        self.also_group = QGroupBox("Images and documents")
        self.also_grid = QGridLayout(self.also_group)
        self.folder = QLineEdit()
        self.folder.editingFinished.connect(self.refresh_preview)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        self.export_button = QPushButton("Export")
        self.export_button.clicked.connect(self.start_export)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(model.cancel)
        self.cancel_button.setEnabled(False)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        self.status = StatusLine()
        self.status.setWordWrap(True)
        self.preview = QTableWidget(0, len(COLUMNS))
        self.preview.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # a read-out
        self.preview.setHorizontalHeaderLabels(list(COLUMNS))
        self.preview.verticalHeader().setVisible(False)

        left = QWidget()
        form = QVBoxLayout(left)
        form.setContentsMargins(0, 0, 0, 0)
        form.addWidget(QLabel("Export"))
        form.addWidget(self.target_box)
        form.addWidget(self.data_group)
        form.addWidget(self.also_group)
        form.addWidget(QLabel("Folder"))
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        form.addLayout(row)
        self.show_folder_button = QPushButton("Show in folder")
        self.show_folder_button.setToolTip("Open the folder the files were written into")
        self.show_folder_button.clicked.connect(self.show_folder)
        self.show_folder_button.hide()
        buttons = QHBoxLayout()
        buttons.addWidget(self.export_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.show_folder_button)
        form.addLayout(buttons)
        form.addWidget(self.bar)
        form.addWidget(self.status)
        form.addStretch(1)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Files the export will write"))
        right_layout.addWidget(self.preview, 1)
        splitter = QSplitter()
        splitter.setObjectName("export_main")
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 3)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)

        model.changed.connect(self.load)
        model.started.connect(self._started)
        model.progress.connect(self._progress)
        model.finished.connect(self._finished)
        model.failed.connect(self._failed)
        self.load()

    # Choosing

    def load(self) -> None:
        """List the targets, keeping the chosen one; a run just opened is chosen."""
        chosen = self.target()
        targets = self.model.targets()
        run = next((t for t, _ in targets if t.kind == "run"), None)
        if run is not None and run != self._open_run:
            chosen = run
        self._open_run = run
        self.target_box.blockSignals(True)
        self.target_box.clear()
        for target, label in targets:
            self.target_box.addItem(label, target)
        index = 0
        for i in range(self.target_box.count()):
            if self.target_box.itemData(i) == chosen:
                index = i
        self.target_box.setCurrentIndex(index)
        self.target_box.blockSignals(False)
        self._target_changed()

    def target(self) -> Target | None:
        """The chosen target, or None."""
        data = self.target_box.currentData()
        return data if isinstance(data, Target) else None

    def choose(self, kind: str, target_id: str) -> None:
        """Choose a target by kind and id."""
        for i in range(self.target_box.count()):
            data = self.target_box.itemData(i)
            if isinstance(data, Target) and (data.kind, data.id) == (kind, target_id):
                self.target_box.setCurrentIndex(i)
                return

    def _box(self, group: str, choice: Choice, ticked: bool) -> QCheckBox:
        box = QCheckBox(choice.title)
        box.setChecked(ticked)
        box.setToolTip(choice.detail)
        if group == "data":
            box.toggled.connect(lambda _on: self._update_formats())
        box.toggled.connect(lambda _on: self.refresh_preview())
        self.boxes[group][choice.key] = box
        return box

    def _build(self, kind: str) -> None:
        """Put the choices of a run or a group on screen, ticked as last time."""
        for layout in (self.data_grid, self.format_row, self.also_grid):
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget() if item is not None else None
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
        self.boxes = {"data": {}, "formats": {}, "also": {}}
        last = self.model.last_choice(kind)
        for r, choice in enumerate(self.model.data_choices(kind)):
            self.data_grid.addWidget(self._box("data", choice, choice.key in last["data"]), r, 0)
            self.data_grid.addWidget(hint(choice.hint), r, 1)
        self.data_grid.setColumnStretch(1, 1)
        self.format_row.addWidget(QLabel("Formats"))
        for choice in self.model.format_choices():
            self.format_row.addWidget(self._box("formats", choice, choice.key in last["formats"]))
        self.format_row.addStretch(1)
        for r, choice in enumerate(self.model.also_choices(kind)):
            self.also_grid.addWidget(self._box("also", choice, choice.key in last["also"]), r, 0)
            self.also_grid.addWidget(hint(choice.hint), r, 1)
        self.also_grid.setColumnStretch(1, 1)
        self._kind = kind

    def _target_changed(self) -> None:
        target = self.target()
        for widget in (self.data_group, self.also_group):
            widget.setEnabled(target is not None)
        if target is not None:
            if target.kind != self._kind:
                self._build(target.kind)
            available = self._available = self.model.available(target)
            for group in ("data", "also"):
                details = {
                    c.key: c.detail
                    for c in (
                        self.model.data_choices(target.kind)
                        if group == "data"
                        else self.model.also_choices(target.kind)
                    )
                }
                for key, box in self.boxes[group].items():
                    box.setEnabled(key in available)
                    box.setToolTip(details[key] if key in available else UNAVAILABLE[key])
            self._update_formats()
            folder = self.model.default_folder(target)
            self.folder.setText("" if folder is None else str(folder))
        else:
            self._available = set()
        self.refresh_preview()

    def _update_formats(self) -> None:
        """The formats apply to the data: they can be ticked once a table is."""
        on = bool(self.chosen()[0])
        for key, box in self.boxes["formats"].items():
            box.setEnabled(on)
            detail = next(c.detail for c in self.model.format_choices() if c.key == key)
            box.setToolTip(detail if on else "Tick a data table to choose its formats.")

    def chosen(self) -> tuple[list[str], list[str], list[str]]:
        """``(data, formats, also)``: what is ticked and can be exported.

        Formats count only when a data table is ticked.
        """

        def on(group: str) -> list[str]:
            return [k for k, b in self.boxes[group].items() if b.isChecked() and k in usable]

        usable = self._available
        data = on("data")
        formats = [k for k, b in self.boxes["formats"].items() if b.isChecked()] if data else []
        return data, formats, on("also")

    def set_chosen(
        self,
        data: list[str] | None = None,
        formats: list[str] | None = None,
        also: list[str] | None = None,
    ) -> None:
        """Tick exactly these, in the groups given."""
        for group, names in (("data", data), ("formats", formats), ("also", also)):
            if names is None:
                continue
            for key, box in self.boxes[group].items():
                box.blockSignals(True)
                box.setChecked(key in names)
                box.blockSignals(False)
        self._update_formats()
        self.refresh_preview()

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export into", self.folder.text())
        if folder:
            self.folder.setText(folder)
            self.refresh_preview()

    # Preview

    def refresh_preview(self) -> list[PlannedFile]:
        """List the files the export will write; returns them, provenance records included."""
        target = self.target()
        self.preview.setRowCount(0)
        if target is None:
            self.status.setText("Open a project to export its runs and groups.")
            self.export_button.setEnabled(False)
            return []
        data, formats, also = self.chosen()
        try:
            plan = self.model.plan(target, data, formats, also)
        except CapaAnalyzeError as exc:
            self.status.error(str(exc))
            self.export_button.setEnabled(False)
            return []
        shown = [p for p in plan if not p.is_provenance]
        self.preview.setRowCount(len(shown))
        for r, p in enumerate(shown):
            for c, value in enumerate((p.name, p.note, _num(p.rows), _num(p.columns))):
                self.preview.setItem(r, c, QTableWidgetItem(value))
        self.preview.resizeColumnsToContents()
        self.export_button.setEnabled(bool(plan) and not self.model.busy)
        self.status.setText(
            f"{len(shown)} files into {self.folder.text()}, each recording the result it came from."
        )
        return plan

    # Writing

    def start_export(self) -> None:
        """Write what is ticked, and keep the choice for next time."""
        target = self.target()
        if target is None:
            return
        data, formats, also = self.chosen()
        try:
            self.model.export(target, data, formats, also, Path(self.folder.text()))
        except CapaAnalyzeError as exc:
            self.status.error(str(exc))
            return
        self.model.remember(target.kind, data, formats, also)

    def _started(self) -> None:
        self.export_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)
        self.status.setText("Exporting…")
        self.show_folder_button.hide()

    def _progress(self, done: object, total: object, message: str) -> None:
        if isinstance(done, int) and isinstance(total, int) and total > 0:
            self.bar.setRange(0, total)
            self.bar.setValue(done)
        self.status.setText(message)

    def _finished(self, files: list[str]) -> None:
        self._stopped()
        shown = [f for f in files if not f.endswith(".provenance.json")]
        self.status.say(f"Wrote {len(shown)} files into {self.folder.text()}.")
        self.show_folder_button.show()

    def show_folder(self) -> None:
        """Open the export folder in the file manager."""
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder.text()))

    def _failed(self, message: str) -> None:
        self._stopped()
        self.status.error(f"The export failed: {message}")

    def _stopped(self) -> None:
        self.bar.setVisible(False)
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(True)


def _num(value: int | None) -> str:
    return "" if value is None else f"{value:,}"
