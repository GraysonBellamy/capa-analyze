"""The Channels workspace: any recorded channel against run time.

Tick channels in the list; they are drawn stacked, one plot per group of
channels with the same unit, all on one time axis. Temperatures can be shown
in K or °C. Long channels are reduced with the same min/max decimation as the
Review plots, so peaks are kept. The dark vertical line is the run's shared
time cursor: drag it here and every tab follows.
"""

from __future__ import annotations

from collections import defaultdict

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui import colours
from capa_analyze.gui.units import TEMPERATURE
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.gui.widgets.plot_pane import label_bottom_only, peak_decimate, style_plot
from capa_analyze.gui.widgets.time_cursor import TimeCursor

TEMPERATURE_UNITS = {"degC", "K"}
DEFAULT_CHANNELS = (
    "outer_wall_temperature",
    "inner_wall_temperature",
    "heater.pv",
    "contact_switch",
)
QUANTITY_OF_UNIT = {"K": "Temperature", "°C": "Temperature", "V": "Voltage", "g": "Mass"}
UNIT_SHOWN = {"percent": "%", "degC": "°C"}


CHANNEL_NAMES = {
    "balance.mass": "Balance mass",
    "contact_switch": "Contact switch",
    "ambient.temperature": "Room temperature",
    "ambient.humidity": "Room humidity",
    "outer_wall_temperature": "Outer wall temperature",
    "inner_wall_temperature": "Inner wall temperature",
    "heater.pv": "Heater temperature",
    "heater.sp": "Heater set point",
    "heater.out": "Heater output",
    "blackbody_temperature": "Blackbody temperature",
    "spare_temperature": "Spare thermocouple",
}
"""Plain names of the rig's usual channels; others are named from their recorded name."""


def channel_name(name: str) -> str:
    """``heater.pv`` as ``Heater temperature``; an unknown channel in plain words."""
    return CHANNEL_NAMES.get(name) or name.replace("_", " ").replace(".", " ").capitalize()


def axis_title(unit: str) -> str:
    """An axis title for a group of channels with one unit: "Temperature (K)"."""
    shown = UNIT_SHOWN.get(unit, unit)
    return f"{QUANTITY_OF_UNIT.get(shown, 'Value')} ({shown})" if shown else "Value"


class ChannelsWorkspace(QWidget):
    """Plot any recorded channel, stacked by unit."""

    def __init__(self, model: RunModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.channel_list = QListWidget()
        self.channel_list.itemChanged.connect(self._ticks_changed)
        self._wanted: set[str] = set(DEFAULT_CHANNELS)  # kept from run to run
        self.kelvin = QRadioButton("K")
        self.celsius = QRadioButton("°C")
        # The app's one temperature unit (also in View): these follow it and set it.
        (self.kelvin if TEMPERATURE.kelvin else self.celsius).setChecked(True)
        units = QButtonGroup(self)
        units.addButton(self.kelvin)
        units.addButton(self.celsius)
        self.kelvin.toggled.connect(TEMPERATURE.set_kelvin)
        TEMPERATURE.changed.connect(self._unit_changed)
        unit_row = QHBoxLayout()
        unit_row.addWidget(QLabel("Temperatures in"))
        unit_row.addWidget(self.celsius)
        unit_row.addWidget(self.kelvin)
        unit_row.addStretch(1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a channel")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        self.clear_button = QPushButton("Untick all")
        self.clear_button.clicked.connect(self.untick_all)
        left_layout.addWidget(QLabel("Channels (tick to plot)"))
        left_layout.addWidget(self.search)
        left_layout.addWidget(self.channel_list, 1)
        left_layout.addWidget(self.clear_button)
        left_layout.addLayout(unit_row)

        self.plots = pg.GraphicsLayoutWidget()
        self.empty = QLabel("Tick channels on the left to plot them against run time.")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.view = QStackedWidget()
        self.view.addWidget(self.plots)
        self.view.addWidget(self.empty)
        splitter = QSplitter()
        splitter.setObjectName("channels_main")
        splitter.addWidget(left)
        splitter.addWidget(self.view)
        splitter.setStretchFactor(1, 4)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)
        self.plot_items: dict[str, pg.PlotItem] = {}
        model.runOpened.connect(self.load)
        self.time_cursor = TimeCursor(parent=self, describe=model.time_text)
        self.time_cursor.moved.connect(model.set_time)
        model.cursorChanged.connect(self.time_cursor.set)
        self.load()

    def load(self) -> None:
        """List the open run's channels; tick a few useful ones."""
        self.channel_list.blockSignals(True)
        self.channel_list.clear()
        run = self.model.session.run
        if run is not None:
            try:
                channels = run.channels
            except CapaAnalyzeError:
                channels = ()
            for info in channels:
                item = QListWidgetItem(self._label(info.name, info.unit))
                item.setToolTip(f"Recorded as {info.name}, in {info.unit or 'no unit'}")
                item.setData(Qt.ItemDataRole.UserRole, info.name)
                item.setData(Qt.ItemDataRole.UserRole + 1, info.unit)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                ticked = info.name in self._wanted
                item.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
                self.channel_list.addItem(item)
        self.channel_list.blockSignals(False)
        self._filter(self.search.text())
        self.redraw()

    def _ticks_changed(self, _item: QListWidgetItem) -> None:
        self._wanted = {name for name, _ in self.ticked()}
        self.redraw(keep_view=True)

    def _filter(self, text: str) -> None:
        """Show only the channels whose name holds the text typed."""
        needle = text.strip().lower()
        for i in range(self.channel_list.count()):
            item = self.channel_list.item(i)
            words = f"{item.text()} {item.data(Qt.ItemDataRole.UserRole)}".lower()
            item.setHidden(bool(needle) and needle not in words)

    def untick_all(self) -> None:
        """Untick every channel."""
        self.channel_list.blockSignals(True)
        for i in range(self.channel_list.count()):
            self.channel_list.item(i).setCheckState(Qt.CheckState.Unchecked)
        self.channel_list.blockSignals(False)
        self._wanted = set()
        self.redraw()

    def ticked(self) -> list[tuple[str, str]]:
        """``(channel, unit)`` of the ticked channels."""
        out = []
        for i in range(self.channel_list.count()):
            item = self.channel_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                out.append(
                    (
                        str(item.data(Qt.ItemDataRole.UserRole)),
                        str(item.data(Qt.ItemDataRole.UserRole + 1)),
                    )
                )
        return out

    def _shown_unit(self, unit: str) -> str:
        if unit in TEMPERATURE_UNITS:
            return "K" if self.kelvin.isChecked() else "°C"
        return unit

    def _label(self, name: str, unit: str) -> str:
        """A channel's name in the list, with the unit it is drawn in."""
        shown = self._shown_unit(unit)
        shown = UNIT_SHOWN.get(shown, shown)
        return f"{channel_name(name)} ({shown})" if shown else channel_name(name)

    def _relabel(self) -> None:
        """Name each channel in the list with the unit it is now drawn in."""
        self.channel_list.blockSignals(True)
        for i in range(self.channel_list.count()):
            item = self.channel_list.item(i)
            name = str(item.data(Qt.ItemDataRole.UserRole))
            unit = str(item.data(Qt.ItemDataRole.UserRole + 1))
            item.setText(self._label(name, unit))
        self.channel_list.blockSignals(False)

    def _show_swatches(self) -> dict[str, int]:
        """Each channel's colour, fixed by its place in the list (so ticking another does
        not repaint it), shown beside each ticked name: the list is the legend."""
        slots: dict[str, int] = {}
        self.channel_list.blockSignals(True)
        for i in range(self.channel_list.count()):
            item = self.channel_list.item(i)
            name = str(item.data(Qt.ItemDataRole.UserRole))
            slots[name] = i
            ticked = item.checkState() == Qt.CheckState.Checked
            item.setIcon(colours.swatch(i) if ticked else QIcon())
        self.channel_list.blockSignals(False)
        return slots

    def _unit_changed(self) -> None:
        button = self.kelvin if TEMPERATURE.kelvin else self.celsius
        if not button.isChecked():
            button.setChecked(True)
        self._relabel()
        self.redraw()

    def redraw(self, keep_view: bool = False) -> None:
        """Draw the ticked channels, one plot per unit; ``keep_view`` keeps the time zoom."""
        first_plot = next(iter(self.plot_items.values()), None)
        x_range = first_plot.viewRange()[0] if keep_view and first_plot is not None else None
        self.time_cursor.detach()
        self.plots.clear()
        self.plot_items = {}
        run = self.model.session.run
        if run is None:
            return
        slots = self._show_swatches()
        groups: dict[str, list[str]] = defaultdict(list)
        for name, unit in self.ticked():
            groups[self._shown_unit(unit)].append(name)
        self.view.setCurrentWidget(self.plots if groups else self.empty)
        first: pg.PlotItem | None = None
        for row, (unit, names) in enumerate(sorted(groups.items())):
            plot = self.plots.addPlot(row=row, col=0)
            style_plot(plot, axis_title(unit))
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
            for name in names:
                series = run.channel(name)
                values = series.values
                if series.unit == "degC" and self.kelvin.isChecked():
                    values = values + 273.15
                elif series.unit == "K" and not self.kelvin.isChecked():
                    values = values - 273.15
                x, y = peak_decimate(series.t_ns / 1e9, values)
                plot.plot(
                    x, y, pen=colours.series_pen(slots[name], width=1), name=channel_name(name)
                )
            self.plot_items[unit] = plot
            self.time_cursor.attach(plot)
        label_bottom_only(list(self.plot_items.values()))
        if x_range is not None and self.plot_items:
            next(iter(self.plot_items.values())).setXRange(*x_range, padding=0)
        self.time_cursor.set(self.model.cursor_s)
