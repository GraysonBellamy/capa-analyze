"""A chart of one specimen's measurements against the date they were made.

Shown under the specimen's history in the Specimens workspace, to see whether
a specimen has dried to a steady mass, or to spot a reading that does not fit
the ones around it. It plots one quantity of one item at a time, such as the
mass of the wood or the diameter of a foil, chosen above the plot.

Each active entry with a date is a point at the mean of its readings, joined
to the next in the order they were made. An entry of several readings also
shows each reading as a small ring. Conditioning and oxidation steps are
dashed lines. Hovering over a point shows its readings; clicking it selects
its entry in the history, ready to correct. Superseded entries are not drawn,
and entries with no date cannot be: the line under the plot counts those.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.DateAxisItem import (
    DAY_SPACING,
    YEAR_MONTH_ZOOM_LEVEL,
    TickSpec,
    ZoomLevel,
    makeSStepper,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from capa_analyze.gui import colours
from capa_analyze.gui.numbers import mean_text, reading_text
from capa_analyze.gui.viewmodels.specimens import (
    ChartPoint,
    SpecimenChartData,
    chart_choices,
    chart_data,
)
from capa_analyze.gui.widgets.hint import hint
from capa_analyze.gui.widgets.plot_pane import style_plot
from capa_analyze.gui.widgets.specimen_dialogs import ITEMS, PHASES, QUANTITIES
from capa_analyze.specimens import Specimen
from capa_analyze.specimens.entries import instrument_name

DAY_S = 86_400.0
GUIDE = "Hover over a point for its readings; click it to select its entry in the history."
_EPOCH = datetime(1970, 1, 1)
_STEP_PEN = pg.mkPen("#9a9a9a", width=1, style=Qt.PenStyle.DashLine)
_QUANTITY_NAMES = {code: label for label, code in QUANTITIES}
_ITEM_NAMES = {code: label.lower() for label, code in ITEMS}
_PHASE_NAMES = {code: label for label, code in PHASES if code is not None}
_DAYS = ZoomLevel(
    [TickSpec(DAY_SPACING, makeSStepper(DAY_SPACING), "%d %b", autoSkip=[1, 2, 7, 14])],
    "00 MMM",
)


def date_axis() -> pg.DateAxisItem:
    """A date axis marked in whole days at the finest, such as ``29 Nov``: measurements are
    logged by the date, so hours would mean nothing."""
    axis = pg.DateAxisItem(orientation="bottom", utcOffset=0)
    axis.zoomLevels = {np.inf: YEAR_MONTH_ZOOM_LEVEL, 5 * DAY_S: _DAYS}
    return axis


def seconds(when: datetime) -> float:
    """A clock time as seconds on the chart's date axis, which shows them as read (no zone)."""
    return (when - _EPOCH).total_seconds()


def choice_label(quantity: str, item: str) -> str:
    """What a chart shows, in words: ``Mass of wood``, ``Diameter of foil``."""
    shown = _QUANTITY_NAMES.get(quantity, quantity.replace("_", " ").capitalize())
    return f"{shown} of {_ITEM_NAMES.get(item, item.replace('_', ' '))}"


def point_text(point: ChartPoint, unit: str) -> str:
    """A point's hover text: when, the value and its readings, how it was made, its note."""
    readings = point.readings
    if len(readings) == 1:
        value = f"{reading_text(readings[0])} {unit}"
    else:
        shown = ", ".join(reading_text(r) for r in readings)
        value = f"mean {mean_text(readings)} {unit} of {len(readings)} readings: {shown}"
    lines = [f"{point.at}: {value}"]
    how = [
        _PHASE_NAMES.get(point.phase, point.phase) if point.phase else "",
        instrument_name(point.instrument) if point.instrument else "",
    ]
    said = ", ".join(h for h in how if h)
    if said:
        lines.append(said[:1].upper() + said[1:])
    if point.note:
        lines.append(f"Note: {point.note}")
    lines.append(f"Entry {point.entry}")
    return "\n".join(lines)


class SpecimenChart(QWidget):
    """One specimen's measurements of a chosen quantity and item against the date.

    Signals:
        entryClicked: The id of the entry whose point was clicked.
    """

    entryClicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.choice = QComboBox()
        self.choice.setToolTip("The quantity and item to plot against the date measured")
        self.choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.choice.currentIndexChanged.connect(self._draw)
        self.choice.activated.connect(self._remember)
        self.status = hint("")
        self.widget = pg.PlotWidget(axisItems={"bottom": date_axis()})
        self.widget.setMinimumHeight(120)
        self.plot = self.widget.getPlotItem()
        style_plot(self.plot, "", "Date measured")
        top = QHBoxLayout()
        top.addWidget(QLabel("Chart:"))
        top.addWidget(self.choice)
        top.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.widget, 1)
        layout.addWidget(self.status)
        self.specimen: Specimen | None = None
        self.data: SpecimenChartData | None = None
        self.points: pg.ScatterPlotItem | None = None
        self._choices: list[tuple[str, str]] = []
        self._wanted: tuple[str, str] | None = None
        self._selected: str | None = None
        self._ring = pg.ScatterPlotItem(size=17, brush=None, symbol="o")
        self.show_specimen(None, "Choose a specimen to chart its measurements.")

    def show_specimen(self, specimen: Specimen | None, empty: str = "") -> None:
        """Chart a specimen, keeping the quantity and item last chosen when it has them.

        Args:
            specimen: The specimen, or None to clear the chart.
            empty: What to say under the empty chart when there is no specimen.
        """
        self.specimen = specimen
        self._choices = [] if specimen is None else chart_choices(specimen)
        self.choice.blockSignals(True)
        self.choice.clear()
        for quantity, item in self._choices:
            self.choice.addItem(choice_label(quantity, item))
        if self._choices:
            wanted = self._wanted if self._wanted in self._choices else self._choices[0]
            self.choice.setCurrentIndex(self._choices.index(wanted))
        self.choice.blockSignals(False)
        self.choice.setEnabled(bool(self._choices))
        self._draw(empty=empty)

    def select_entry(self, entry: str | None) -> None:
        """Ring the point of this entry, the one selected in the history; None: no ring."""
        self._selected = entry
        self._place_ring()

    def _remember(self, index: int) -> None:
        """Keep the user's choice for the next specimen shown."""
        if 0 <= index < len(self._choices):
            self._wanted = self._choices[index]

    def _draw(self, *_: Any, empty: str = "") -> None:
        self.plot.clear()
        self.points = None
        self.data = None
        index = self.choice.currentIndex()
        if self.specimen is None or not 0 <= index < len(self._choices):
            self.plot.setLabel("left", "")
            self.status.setText(empty if self.specimen is None else "No measurements to chart yet.")
            return
        data = chart_data(self.specimen, *self._choices[index])
        self.data = data
        self.plot.setLabel("left", f"{choice_label(data.quantity, data.item)} ({data.unit})")
        colour = colours.series(colours.BLUE)
        xs = np.array([seconds(p.when) for p in data.points])
        ys = np.array([p.value for p in data.points])
        for mark in data.marks:
            self.plot.addItem(
                pg.InfiniteLine(
                    seconds(mark.when),
                    angle=90,
                    pen=_STEP_PEN,
                    label=mark.text,
                    labelOpts={"position": 0.95, "color": colours.secondary_ink()},
                )
            )
        several = [
            (seconds(p.when), r) for p in data.points if len(p.readings) > 1 for r in p.readings
        ]
        if several:
            rx, ry = zip(*several, strict=True)
            self.plot.addItem(pg.ScatterPlotItem(rx, ry, size=5, pen=pg.mkPen(colour), brush=None))
        self._ring.setPen(pg.mkPen(colours.ink(), width=2))
        self.plot.addItem(self._ring)  # under the points, so a click reaches the point
        self._place_ring()
        if data.points:
            self.plot.addItem(pg.PlotDataItem(xs, ys, pen=colours.series_pen(colours.BLUE)))
            self.points = pg.ScatterPlotItem(
                xs,
                ys,
                data=[p.entry for p in data.points],
                size=9,
                pen=pg.mkPen(colours.surface(), width=1),
                brush=colour,
                hoverable=True,
                hoverSize=12,
                tip=self._tip,
            )
            self.points.sigClicked.connect(self._clicked)
            self.plot.addItem(self.points)
        self._fit(xs, [seconds(m.when) for m in data.marks])
        lines = [GUIDE] if data.points else ["None of these measurements has a date."]
        if data.undated and data.points:
            lines.append(
                "1 measurement has no date and is not shown."
                if data.undated == 1
                else f"{data.undated} measurements have no date and are not shown."
            )
        self.status.setText(" ".join(lines))

    def _fit(self, xs: np.ndarray, marks: list[float]) -> None:
        """Show every point and step with some room, and at least two days."""
        every = [*xs.tolist(), *marks]
        if every:
            lo, hi = min(every), max(every)
            pad = max((hi - lo) * 0.06, DAY_S)
            self.plot.setXRange(lo - pad, hi + pad, padding=0)
        self.plot.enableAutoRange(axis="y")

    def _place_ring(self) -> None:
        data = self.data
        point = next((p for p in (data.points if data else ()) if p.entry == self._selected), None)
        if point is None:
            self._ring.setData([], [])
        else:
            self._ring.setData([seconds(point.when)], [point.value])

    def _tip(self, x: float, y: float, data: Any) -> str:
        found = self.data
        if found is None:
            return ""
        for point in found.points:
            if point.entry == data:
                return point_text(point, found.unit)
        return ""

    def _clicked(self, _item: Any, points: Any, _event: Any) -> None:
        if len(points):
            self.entryClicked.emit(str(points[0].data()))


__all__ = ["SpecimenChart", "choice_label", "point_text", "seconds"]
