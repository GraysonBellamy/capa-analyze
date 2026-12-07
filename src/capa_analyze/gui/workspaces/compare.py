"""The Compare workspace: runs and group averages side by side.

The project's groups are listed with their runs (runs left out are listed
greyed, with who left them out and any reason they gave). Tick runs and group means to overlay
them on one exposure-time axis: mass, mass loss rate and back-face
temperature, a group mean with its band (the group's ``replicates.band``
standard errors: ±SEM, ±combined SE for temperature). The table shows the
selected group's replicate statistics. Average, Leave out and Put back act on
the selected group or run; leaving out offers an optional reason.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QIcon
from PySide6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui import colours, names
from capa_analyze.gui.messages import StatusLine
from capa_analyze.gui.units import TEMPERATURE
from capa_analyze.gui.viewmodels.compare import QUANTITIES, CompareModel, Curve
from capa_analyze.gui.widgets.plot_pane import label_bottom_only, style_plot

ROLE = Qt.ItemDataRole.UserRole


class CompareWorkspace(QWidget):
    """Overlay runs and group averages; replicate statistics; leave out and average."""

    def __init__(self, model: CompareModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Group / run", "Accepted result"])
        self.tree.itemChanged.connect(lambda _item, _col: self.redraw())
        self.tree.currentItemChanged.connect(lambda _now, _before: self._selection_changed())
        self.average_button = QPushButton("Average")
        self.average_button.clicked.connect(self.average_selected)
        self.leave_button = QPushButton("Leave out…")
        self.leave_button.clicked.connect(self._ask_leave_out)
        self.back_button = QPushButton("Put back")
        self.back_button.clicked.connect(self._put_back)
        self.status = StatusLine()
        self.status.setWordWrap(True)
        buttons = QHBoxLayout()
        for b in (self.average_button, self.leave_button, self.back_button):
            buttons.addWidget(b)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Groups and runs (tick to plot)"))
        left_layout.addWidget(self.tree, 1)
        left_layout.addLayout(buttons)
        left_layout.addWidget(self.status)

        self.plots = pg.GraphicsLayoutWidget()
        self.plot_items: dict[str, pg.PlotItem] = {}
        first = None
        for row, (key, label, _, _, _) in enumerate(QUANTITIES):
            plot = self.plots.addPlot(row=row, col=0)
            style_plot(plot, label, "Exposure time (s)")
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
            self.plot_items[key] = plot
        label_bottom_only(list(self.plot_items.values()))
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # a read-out
        right = QSplitter(Qt.Orientation.Vertical)
        right.setObjectName("compare_right")
        right.addWidget(self.plots)
        right.addWidget(self.table)
        right.setStretchFactor(0, 3)
        splitter = QSplitter()
        splitter.setObjectName("compare_main")
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 4)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)
        model.changed.connect(self.load)
        TEMPERATURE.changed.connect(self.redraw)
        self.load()

    # Listing

    def load(self) -> None:
        """List the project's groups and runs, keeping the ticks where they were."""
        ticked = set(self.ticked())
        current = self.selected()
        self.tree.blockSignals(True)
        self.tree.clear()
        groups = self.model.groups()
        if groups is None:
            self.status.setText("Open a project to compare its runs and groups.")
        else:
            self.status.setText("")
            project = self.model.project
            for group in groups.groups.values():
                average = self.model.average(group.id)
                top = QTreeWidgetItem(
                    [
                        names.group_name(group.id, group.rule)
                        + ("" if group.rule else " (hand-picked)"),
                        "averaged" if average else "no average yet",
                    ]
                )
                top.setToolTip(0, f"Group {group.id}")
                if average:
                    top.setToolTip(1, f"Average {average.rev_id}")
                top.setData(0, ROLE, ("group", group.id, None))
                top.setFlags(top.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                first = not ticked and not self.tree.topLevelItemCount()
                on = first or ("group", group.id, None) in ticked
                top.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
                self.tree.addTopLevelItem(top)
                for run_id in group.members:
                    accepted = self.model.accepted(run_id)
                    child = QTreeWidgetItem(
                        [
                            names.run_name(project, run_id),
                            "processed" if accepted else "not processed",
                        ]
                    )
                    child.setToolTip(0, run_id)
                    if accepted:
                        child.setToolTip(1, f"Accepted result {accepted}")
                    child.setData(0, ROLE, ("run", group.id, run_id))
                    child.setFlags(child.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    on = first or ("run", group.id, run_id) in ticked
                    child.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
                    top.addChild(child)
                for d in group.excluded:
                    child = QTreeWidgetItem([names.run_name(project, d.run_id), "left out"])
                    child.setData(0, ROLE, ("excluded", group.id, d.run_id))
                    note = f"Left out by {d.author} on {d.date:%Y-%m-%d}"
                    if d.reason:
                        note += f": {d.reason}"
                    child.setToolTip(0, note)
                    child.setToolTip(1, note)
                    for col in (0, 1):
                        child.setForeground(col, QBrush(colours.state_colour("quiet")))
                    top.addChild(child)
                top.setExpanded(True)
            if groups.unplaced:
                self.status.setText(
                    "In no group: "
                    + ", ".join(f"{r} ({why})" for r, why in groups.unplaced.items())
                )
        self.tree.resizeColumnToContents(0)  # names whole, so runs can be told apart
        self.tree.blockSignals(False)
        if current is not None:
            self.select(*current)
        self.redraw()
        self._selection_changed()

    def _rows(self) -> Iterator[QTreeWidgetItem]:
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top is None:
                continue
            yield top
            for j in range(top.childCount()):
                child = top.child(j)
                if child is not None:
                    yield child

    @staticmethod
    def _key(item: QTreeWidgetItem) -> tuple[str, str, str | None]:
        data: Any = item.data(0, ROLE)
        return (str(data[0]), str(data[1]), None if data[2] is None else str(data[2]))

    def _show_swatches(self, slots: dict[tuple[str, str, str | None], int]) -> None:
        """Each ticked row shows its curve's line: the plots need no legend over them."""
        self.tree.blockSignals(True)
        for item in self._rows():
            key = self._key(item)
            ticked = key in slots and item.checkState(0) == Qt.CheckState.Checked
            item.setIcon(0, colours.swatch(slots[key]) if ticked else QIcon())
        self.tree.blockSignals(False)

    def colour_slots(self) -> dict[tuple[str, str, str | None], int]:
        """Each row's place in the fixed colour order: its position in the list, so a
        run keeps its colour whatever else is ticked."""
        keys = [self._key(item) for item in self._rows() if self._key(item)[0] != "excluded"]
        return {key: i for i, key in enumerate(keys)}

    def ticked(self) -> list[tuple[str, str, str | None]]:
        """``(kind, group, run)`` of every ticked row."""
        return [
            self._key(item)
            for item in self._rows()
            if self._key(item)[0] != "excluded" and item.checkState(0) == Qt.CheckState.Checked
        ]

    def selected(self) -> tuple[str, str, str | None] | None:
        """``(kind, group, run)`` of the selected row, or None."""
        item = self.tree.currentItem()
        return None if item is None else self._key(item)

    def select(self, kind: str, group: str, run: str | None = None) -> None:
        """Select a row by what it shows."""
        for item in self._rows():
            if self._key(item) == (kind, group, run):
                self.tree.setCurrentItem(item)
                return

    def set_ticked(self, rows: list[tuple[str, str, str | None]]) -> None:
        """Tick exactly these rows."""
        wanted = set(rows)
        self.tree.blockSignals(True)
        for item in self._rows():
            key = self._key(item)
            if key[0] != "excluded":
                on = key in wanted
                item.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self.tree.blockSignals(False)
        self.redraw()

    # Drawing

    def redraw(self) -> None:
        """Draw the ticked runs and group means."""
        self.plot_items["tc"].setLabel("left", f"Back-face temperature ({TEMPERATURE.symbol})")
        for plot in self.plot_items.values():
            plot.clear()
        slots = self.colour_slots()
        self._show_swatches(slots)
        for kind, group, run in self.ticked():
            curve: Curve | None
            if kind == "group":
                curve = self.model.group_curve(group)
            else:
                assert run is not None
                curve = self.model.run_curve(run)
            if curve is None:
                continue
            slot = slots[(kind, group, run)]
            pen_colour = colours.series(slot)
            for key, _, _, _, _ in QUANTITIES:
                values = TEMPERATURE.show(curve.values[key]) if key == "tc" else curve.values[key]
                plot = self.plot_items[key]
                width = 2.5 if curve.band is not None else 1.0
                plot.plot(curve.time, values, pen=colours.series_pen(slot, width), name=curve.label)
                if curve.band is not None:
                    band = curve.band[key]
                    lower = pg.PlotDataItem(curve.time, values - band, pen=None)
                    upper = pg.PlotDataItem(curve.time, values + band, pen=None)
                    fill = QColor(pen_colour)
                    fill.setAlpha(60)
                    plot.addItem(pg.FillBetweenItem(lower, upper, brush=fill))

    def _selection_changed(self) -> None:
        sel = self.selected()
        group = None if sel is None else sel[1]
        self.leave_button.setEnabled(sel is not None and sel[0] == "run")
        self.back_button.setEnabled(sel is not None and sel[0] == "excluded")
        self.average_button.setEnabled(group is not None)
        table = None if group is None else self.model.statistics(group)
        self.table.clear()
        if table is None:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        header, rows = table
        self.table.setColumnCount(len(header))
        self.table.setHorizontalHeaderLabels(header)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                self.table.setItem(r, c, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()

    # Actions

    def average_selected(self) -> None:
        """Average the selected group (status line says what happened)."""
        sel = self.selected()
        if sel is None:
            return
        try:
            outcome = self.model.make_average(sel[1])
        except CapaAnalyzeError as exc:
            self.status.error(str(exc))
            return
        state = "the same as before" if outcome.reused else "new"
        self.status.say(
            f"Average {outcome.result.rev_id} of {sel[1]} ({state}): "
            f"{outcome.result.summary.get('n_runs')} runs."
        )

    def leave_out_selected(self, reason: str | None = None) -> None:
        """Leave the selected run out of its group."""
        sel = self.selected()
        if sel is None or sel[0] != "run" or sel[2] is None:
            return
        try:
            self.model.leave_out(sel[1], sel[2], reason)
            self.status.say(f"{sel[2]} left out of {sel[1]}. Average again to update it.")
        except CapaAnalyzeError as exc:
            self.status.error(str(exc))

    def put_back_selected(self, reason: str | None = None) -> None:
        """Put the selected left-out run back into its group."""
        sel = self.selected()
        if sel is None or sel[0] != "excluded" or sel[2] is None:
            return
        try:
            self.model.put_back(sel[1], sel[2], reason)
            self.status.say(f"{sel[2]} is back in {sel[1]}. Average again to update it.")
        except CapaAnalyzeError as exc:
            self.status.error(str(exc))

    def _put_back(self) -> None:
        self.put_back_selected()

    def _ask_leave_out(self) -> None:
        sel = self.selected()
        if sel is None or sel[2] is None:
            return
        reason, ok = QInputDialog.getText(
            self, "Leave out", f"Leave {sel[2]} out of {sel[1]}?\nReason (optional):"
        )
        if ok:
            self.leave_out_selected(reason)
