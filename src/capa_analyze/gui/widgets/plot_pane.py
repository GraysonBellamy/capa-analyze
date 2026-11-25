"""Curves against run time with one shared time cursor.

The mass plot shows the raw mass record; the mass loss rate and the result plot
(back-face temperature, or the region's raw counts when the result has no
temperature) appear below it once the run is processed. They share the x axis
(run seconds, from 0 to the end of the run) and the run's shared time cursor,
on all three plots, which marks the IR frame in view.

What else is drawn is up to the user: the **Show** button above the plots (the
same menu is on right-click). The layers are the method steps, the contact-switch closure, the balance
spikes (samples the production despike rule drops; hidden by default, values
unchanged) and the IR clock gaps (hidden by default). The region curve always
breaks where IR frames are missing. Choices last for the whole session.

Long curves are reduced with :func:`peak_decimate`, which keeps each bucket's
minimum and maximum. pyqtgraph's own downsampling stays off (see capa's
``ui/plots/pane.py``: it can make the autorange oscillate). Linked plots are
lined up by screen position, so every plot gets the same left-axis width.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QHBoxLayout, QMenu, QToolButton, QVBoxLayout, QWidget

from capa_analyze.core.frames import CLOCK_GAP_NS, ClockGap
from capa_analyze.core.windows import Window
from capa_analyze.gui import colours
from capa_analyze.gui.units import TEMPERATURE
from capa_analyze.gui.widgets.hint import hint
from capa_analyze.gui.widgets.time_cursor import TimeCursor

MAX_CURVE_POINTS = 8000
LABEL_MIN_FRACTION = 0.04
"""Steps shorter than this share of the run get a line but no name."""
AXIS_WIDTH = 72
"""Left-axis width of every plot, so linked plots line up."""

_STEP_PEN = pg.mkPen("#9a9a9a", width=1, style=Qt.PenStyle.DashLine)
_CONTACT_BRUSH = "#e07b5f40"
_GAP_PEN = pg.mkPen("#d04040", width=2)


@dataclass(frozen=True)
class Layer:
    """Something the user can show or hide on the plots."""

    key: str
    label: str
    default: bool


LAYERS = (
    Layer("steps", "Method steps", True),
    Layer("contact", "Contact switch closure", True),
    Layer("spikes", "Balance spikes", False),
    Layer("gaps", "IR clock gaps", False),
)

COUNTS_TITLE = "Result: region mean (raw counts, uncalibrated)"
TEMPERATURE_TITLE = "Result: back-face temperature"
MLR_TITLE = "Result: mass loss rate"


def set_title(plot: pg.PlotItem, text: str) -> None:
    """A small title that never widens the plot: a long title in a narrow window would
    make this plot wider than the ones linked to it, and their times would not line up."""
    plot.setTitle(text, size="9pt", justify="left")
    plot.titleLabel.setMinimumWidth(0)
    plot.titleLabel.setMaximumWidth(1)  # takes no width; the text runs on to the right


KEY = (
    "The dark vertical line is the time of the IR frame shown; drag it to move through the "
    "run. Show, above the plots, adds or hides the method steps, the contact closure, "
    "balance spikes and IR clock gaps."
)


def peak_decimate(
    x: NDArray[np.float64], y: NDArray[np.float64], max_points: int = MAX_CURVE_POINTS
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reduce a curve to about ``max_points`` while keeping its extremes.

    Each bucket keeps its minimum and maximum, in time order; the first and
    last samples are always kept. The same reduction as capa's live plots.
    """
    n = x.size
    if n <= max_points:
        return x, y
    per_bucket = -(-n // (max(max_points, 4) // 2))
    whole = (n // per_bucket) * per_bucket
    buckets = y[:whole].reshape(-1, per_bucket)
    lo = buckets.argmin(axis=1)
    hi = buckets.argmax(axis=1)
    starts = np.arange(0, whole, per_bucket)
    idx = np.unique(np.concatenate(([0], starts + lo, starts + hi, [n - 1])))
    return x[idx], y[idx]


def broken_at_gaps(
    x: NDArray[np.float64], y: NDArray[np.float64], gap: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Decimate a curve piece by piece, with a NaN break wherever x jumps by more than ``gap``."""
    if x.size < 2:
        return x, y
    cuts = (np.flatnonzero(np.diff(x) > gap) + 1).tolist()
    if not cuts:
        return peak_decimate(x, y)
    xs: list[NDArray[np.float64]] = []
    ys: list[NDArray[np.float64]] = []
    bounds = [0, *cuts, x.size]
    for a, b in pairwise(bounds):
        px, py = peak_decimate(x[a:b], y[a:b], max(MAX_CURVE_POINTS * (b - a) // x.size, 4))
        xs += [px, px[-1:]]
        ys += [py, np.array([np.nan])]
    return np.concatenate(xs[:-1]), np.concatenate(ys[:-1])


def _seconds(t_ns: int) -> float:
    return t_ns / 1e9


def style_plot(plot: pg.PlotItem, left: str, bottom: str | None = "Run time (s)") -> None:
    """The app's one style for a plot: axis titles as "Quantity (unit)", a light grid,
    a fixed axis width so stacked plots line up, and the numbers on each axis as they
    are (no automatic rescaling, which would add "(x0.001)" to the title)."""
    plot.setLabel("left", left)
    if bottom is not None:
        plot.setLabel("bottom", bottom)
    plot.showGrid(x=True, y=True, alpha=0.2)
    plot.getAxis("left").setWidth(AXIS_WIDTH)
    for side in ("left", "bottom", "right", "top"):
        plot.getAxis(side).enableAutoSIPrefix(False)


def label_bottom_only(plots: Sequence[pg.PlotItem]) -> None:
    """Stacked plots on one time axis, top to bottom: only the lowest carries the axis
    title, rather than every plot repeating it."""
    for plot in plots:
        plot.getAxis("bottom").showLabel(plot is plots[-1])


def show_button(actions: Sequence[QAction], parent: QWidget) -> QToolButton:
    """A "Show" button above the plots for the optional marks (also on right-click)."""
    button = QToolButton(parent)
    button.setText("Show")
    button.setToolTip("Choose which optional marks the plots show")
    button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    menu = QMenu(button)
    for action in actions:
        menu.addAction(action)
    button.setMenu(menu)
    return button


def _plot(left: str) -> pg.PlotWidget:
    widget = pg.PlotWidget()
    plot = widget.getPlotItem()
    style_plot(plot, left)
    plot.setClipToView(True)
    return widget


class TimePlots(QWidget):
    """The mass plot and, once there is a result, the mass loss rate and region plots.

    Signals:
        cursorMoved: The user dragged the cursor; carries run seconds.
    """

    cursorMoved = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.mass_widget = _plot("Mass (g, raw)")
        self.result_widget = _plot("Region mean (counts)")
        self.mass = self.mass_widget.getPlotItem()
        self.result = self.result_widget.getPlotItem()
        set_title(self.result, COUNTS_TITLE)
        self.result.setXLink(self.mass)
        self.result_widget.hide()
        self.mlr_widget = _plot("MLR (kg/m²/s)")
        self.mlr = self.mlr_widget.getPlotItem()
        set_title(self.mlr, MLR_TITLE)
        self.mlr.setXLink(self.mass)
        self.mlr_widget.hide()
        self.mlr_curve = self.mlr.plot(pen=colours.series_pen(colours.GREEN))

        self.mass_curve = self.mass.plot(pen=pg.mkPen(colours.series(colours.BLUE), width=1))
        self.result_curve = self.result.plot(pen=colours.series_pen(colours.RED))
        self._decorations: list[tuple[pg.PlotItem, pg.GraphicsObject, str]] = []
        self._mass: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]] | None
        self._mass = None
        self.time_cursor = TimeCursor(parent=self)  # worded by the workspace (both times)
        for plot in (self.mass, self.mlr, self.result):
            self.time_cursor.attach(plot)
        self.time_cursor.moved.connect(self.cursorMoved)

        self.layer_actions: dict[str, QAction] = {}
        for layer in LAYERS:
            action = QAction(layer.label, self)
            action.setCheckable(True)
            action.setChecked(layer.default)
            action.toggled.connect(lambda on, key=layer.key: self._layer_toggled(key, on))
            self.layer_actions[layer.key] = action
        for plot in (self.mass, self.result):
            menu = plot.getViewBox().menu
            menu.addSeparator()
            show = menu.addMenu("Show")
            for action in self.layer_actions.values():
                show.addAction(action)

        self.key = hint(KEY)
        self.show_button = show_button(list(self.layer_actions.values()), self)
        top = QHBoxLayout()
        top.addStretch(1)
        top.addWidget(self.show_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.mass_widget, 3)
        layout.addWidget(self.mlr_widget, 2)
        layout.addWidget(self.result_widget, 2)
        layout.addWidget(self.key)

    # Layers

    def shown(self, key: str) -> bool:
        """True when a layer is shown."""
        return self.layer_actions[key].isChecked()

    def _layer_toggled(self, key: str, on: bool) -> None:
        if key == "spikes":
            self._draw_mass()
            return
        for _, item, layer in self._decorations:
            if layer == key:
                item.setVisible(on)

    def _add(self, plot: pg.PlotItem, item: pg.GraphicsObject, layer: str) -> None:
        plot.addItem(item, ignoreBounds=True)
        item.setVisible(self.shown(layer))
        self._decorations.append((plot, item, layer))

    # Content

    def clear(self) -> None:
        """Remove every curve and mark."""
        self._mass = None
        self.mass_curve.setData([], [])
        self.result_curve.setData([], [])
        self.result_widget.hide()
        self.mlr_curve.setData([], [])
        self.mlr_widget.hide()
        self._label_bottom()
        for plot, item, _ in self._decorations:
            plot.removeItem(item)
        self._decorations = []
        self.layer_actions["spikes"].setText("Balance spikes")

    def set_extent(self, end_s: float) -> None:
        """Show the whole run, from 0 to ``end_s``."""
        self.mass.setXRange(0.0, max(end_s, 1.0), padding=0.01)

    def set_mass(
        self, t_ns: NDArray[np.int64], grams: NDArray[np.float64], spikes: NDArray[np.bool_]
    ) -> None:
        """Show the raw mass record; balance spikes follow the Show menu."""
        self._mass = (t_ns / 1e9, grams, spikes)
        count = int(np.count_nonzero(spikes))
        self.layer_actions["spikes"].setText(f"Balance spikes ({count})")
        self._draw_mass()

    def _draw_mass(self) -> None:
        if self._mass is None:
            return
        seconds, grams, spikes = self._mass
        keep = np.ones(grams.size, bool) if self.shown("spikes") else ~spikes
        x, y = peak_decimate(seconds[keep], grams[keep])
        self.mass_curve.setData(x, y, connect="finite", skipFiniteCheck=False)
        finite = y[np.isfinite(y)]
        if finite.size:
            lo, hi = float(finite.min()), float(finite.max())
            pad = max(0.03 * (hi - lo), 0.05)
            self.mass.setYRange(lo - pad, hi + pad, padding=0)

    def set_windows(self, windows: Sequence[Window], end_s: float) -> None:
        """Draw the method steps as dashed lines, named where there is room."""
        drawn: set[float] = set()
        for w in windows:
            start = _seconds(w.start_ns) if w.start_ns is not None else None
            stop = _seconds(w.end_ns) if w.end_ns is not None else None
            for edge in (start, stop):
                if edge is not None and round(edge, 1) not in drawn:
                    drawn.add(round(edge, 1))
                    self._add(self.mass, pg.InfiniteLine(edge, angle=90, pen=_STEP_PEN), "steps")
            if start is None:
                continue
            if stop is not None and stop - start < LABEL_MIN_FRACTION * end_s:
                continue
            anchor = pg.InfiniteLine(start, angle=90, pen=pg.mkPen(None))
            name = w.name if stop is not None else f"{w.name} (no end)"
            pg.InfLineLabel(
                anchor,
                name,
                position=0.97,
                anchors=[(0, 0), (0, 0)],
                color=colours.secondary_ink(),
            )
            self._add(self.mass, anchor, "steps")

    def set_contact(self, closures: Sequence[Window]) -> None:
        """Shade the contact-switch closures."""
        for w in closures:
            if w.start_ns is None or w.end_ns is None:
                continue
            region = pg.LinearRegionItem(
                (_seconds(w.start_ns), _seconds(w.end_ns)),
                movable=False,
                brush=_CONTACT_BRUSH,
                pen=pg.mkPen("#e07b5f"),
            )
            pg.InfLineLabel(region.lines[0], "contact closed", position=0.7, color="#e07b5f")
            self._add(self.mass, region, "contact")

    def set_clock_gaps(self, gaps: Sequence[ClockGap]) -> None:
        """Mark the IR clock gaps with red ticks on both plots (hidden by default)."""
        for gap in gaps:
            tip = (
                f"IR clock gap after frame {gap.before_frame}: "
                f"{gap.duration_ns / 1e9:.2f} s, {gap.label}"
            )
            for plot in (self.mass, self.result):
                tick = pg.InfiniteLine(
                    _seconds(gap.start_ns), angle=90, pen=_GAP_PEN, span=(0.0, 0.06)
                )
                tick.setToolTip(tip)
                self._add(plot, tick, "gaps")

    def set_result(
        self, t_ns: NDArray[np.int64], values: NDArray[np.float64], *, kelvin: bool = False
    ) -> None:
        """Show the accepted result's back-face temperature (``kelvin``) or region mean
        (raw counts), broken where frames are missing."""
        set_title(self.result, TEMPERATURE_TITLE if kelvin else COUNTS_TITLE)
        self.result.setLabel(
            "left",
            f"Back-face temperature ({TEMPERATURE.symbol})" if kelvin else "Region mean (counts)",
        )
        if kelvin:
            values = TEMPERATURE.show(values)
        x, y = broken_at_gaps(t_ns / 1e9, values, CLOCK_GAP_NS / 1e9)
        self.result_curve.setData(x, y, connect="finite", skipFiniteCheck=False)
        self.result_widget.setVisible(x.size > 0)
        self._label_bottom()

    def set_mlr(self, run_s: NDArray[np.float64] | None, mlr: NDArray[np.float64] | None) -> None:
        """Show the accepted mass loss rate against run time, or hide the plot (None)."""
        if run_s is None or mlr is None or run_s.size == 0:
            self.mlr_curve.setData([], [])
            self.mlr_widget.hide()
        else:
            self.mlr_curve.setData(run_s, mlr)
            self.mlr_widget.show()
        self._label_bottom()

    def _label_bottom(self) -> None:
        """Only the lowest plot shown carries "Run time (s)"."""
        widgets = (self.mass_widget, self.mlr_widget, self.result_widget)
        shown = [w for w in widgets if not w.isHidden()]
        for w in widgets:
            w.getPlotItem().getAxis("bottom").showLabel(bool(shown) and w is shown[-1])

    # Cursor

    def cursor_s(self) -> float:
        """Cursor position, run seconds."""
        return float(self.time_cursor.lines[0].value())

    def set_cursor(self, seconds: float) -> None:
        """Move the cursor without emitting ``cursorMoved``."""
        self.time_cursor.set(seconds)
