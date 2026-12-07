"""The Mass & MLR workspace.

Three plots on run time, linked to each other: the mass (balance samples in
the window, shifted to the dry mass, and the smoothed mass with its band), the
residuals, and the mass loss rate with its band. The exposure window is a
shaded region on the mass plot that can be dragged. The **Show** button above
the plots (the same menu is on right-click) adds the optional marks: the balance record as recorded (shifted the same
way, spikes included), the contact closure, the method steps, the mass band
and a finite-difference comparison of the rate.

Right: the smoothing controls (segments; how the smoothing weight λ is chosen,
from the data by the V-curve or by cross-validation on blocks, or set by hand,
with the cross-validation's block, folds and rule when it is chosen; and in
Advanced the output grid, the spline axis and how the heater-on step is
measured), the exposure window, Export (to
the Export tab) and the readout
(closure, peak, total loss, sources), and how many findings the result has,
with a link to the list on Review.

A changed window or setting is not applied here: it joins the run's changes
listed above the tabs, and Apply there saves them all and processes once.
The dark vertical line is the run's shared time cursor: drag it here and every
tab follows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QValidator
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.app import processing
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui import colours
from capa_analyze.gui.messages import LOG
from capa_analyze.gui.names import when_processed
from capa_analyze.gui.viewmodels.mass import SOURCES, MassView
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.gui.widgets.hint import make_hint
from capa_analyze.gui.widgets.plot_pane import (
    label_bottom_only,
    peak_decimate,
    show_button,
    style_plot,
)
from capa_analyze.gui.widgets.time_cursor import TimeCursor

_RAW_PEN = pg.mkPen("#9a9a9a", width=1)  # mid grey: quiet on a light or a dark plot
_STEP_PEN = pg.mkPen("#9a9a9a", width=1, style=Qt.PenStyle.DashLine)


def _source(value: str) -> str:
    return SOURCES.get(value, value)


LAMBDA_BY_HAND = 1000.0
"""λ offered when Set by hand is chosen before any fit has given one."""


class LambdaBox(QDoubleSpinBox):
    """A positive number in four significant figures (``4.217e+05``), typed in any
    float form, whose arrows step by a tenth of a decade. Zero shows as a dash."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDecimals(6)
        self.setRange(0.0, 1e15)
        self.setSpecialValueText("—")
        self.setKeyboardTracking(False)

    def textFromValue(self, value: float) -> str:
        return f"{value:.4g}"

    def valueFromText(self, text: str) -> float:
        try:
            return float(text)
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int) -> tuple[QValidator.State, str, int]:
        try:
            value = float(text)
        except ValueError:
            return QValidator.State.Intermediate, text, pos  # "1e" on the way to "1e5"
        ok = value >= self.minimum()
        return (QValidator.State.Acceptable if ok else QValidator.State.Intermediate), text, pos

    def stepBy(self, steps: int) -> None:
        start = self.value() if self.value() > 0 else 1.0
        self.setValue(start * 10 ** (steps / 10))


@dataclass(frozen=True)
class Layer:
    """An optional mark on the plots."""

    key: str
    label: str
    default: bool


LAYERS = (
    Layer("band", "Mass band (95 %)", False),
    Layer("raw", "Balance record as recorded (shifted, spikes included)", False),
    Layer("contact", "Contact switch closure", False),
    Layer("steps", "Method steps", False),
    Layer("comparison", "Finite-difference rate (8 s), for comparison", False),
)


def _plot(left: str) -> pg.PlotWidget:
    widget = pg.PlotWidget()
    plot = widget.getPlotItem()
    style_plot(plot, left)
    plot.setClipToView(True)
    return widget


def _findings_line(qa: tuple[dict[str, Any], ...]) -> str:
    """How many findings the result has, with a link to the list on Review."""
    if not qa:
        return "<b>Findings</b>: none."
    order = {"info": 0, "warning": 1, "error": 2}
    worst = max((str(q["severity"]) for q in qa), key=lambda s: order.get(s, 0))
    n = len(qa)
    return (
        f"<b>Findings</b>: {n} ({'worst ' if n > 1 else ''}{worst}). "
        "<a href='#findings'>Read them on Review</a>"
    )


class MassWorkspace(QWidget):
    """Mass, residuals and mass loss rate, with the window and smoothing controls.

    Signals:
        showFindingsRequested: The user wants to read the findings (on Review).
        exportRequested: Export was pressed (the Export tab opens with this run).
    """

    showFindingsRequested = Signal()
    exportRequested = Signal()

    def __init__(self, model: RunModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.view: MassView | None = None
        self._expected: tuple[float, float, str] | None = None
        self._loading = False
        self._pushing = False

        self.mass_widget = _plot("Mass (g)")
        self.residual_widget = _plot("Residual (g)")
        self.mlr_widget = _plot("MLR (kg/m²/s)")
        self.mass_plot = self.mass_widget.getPlotItem()
        self.residual_plot = self.residual_widget.getPlotItem()
        self.mlr_plot = self.mlr_widget.getPlotItem()
        self.residual_plot.setXLink(self.mass_plot)
        self.mlr_plot.setXLink(self.mass_plot)
        label_bottom_only([self.mass_plot, self.residual_plot, self.mlr_plot])

        blue, green = colours.series(colours.BLUE), colours.series(colours.GREEN)
        orange, violet = colours.series(colours.ORANGE), colours.series(colours.VIOLET)
        band = pg.mkPen(blue, width=1, style=Qt.PenStyle.DashLine)
        self.sample_curve = self.mass_plot.plot(pen=_RAW_PEN)
        self.smooth_curve = self.mass_plot.plot(pen=pg.mkPen(blue, width=2))
        self.lower_curve = self.mass_plot.plot(pen=band)
        self.upper_curve = self.mass_plot.plot(pen=band)
        # The record as recorded keeps its spikes; it must not set the scale (they reach
        # hundreds of grams and would flatten the curve), so it is left out of the range.
        self.raw_curve = pg.PlotDataItem(pen=pg.mkPen(violet, width=1))
        self.mass_plot.addItem(self.raw_curve, ignoreBounds=True)
        self.residual_curve = self.residual_plot.plot(pen=_RAW_PEN)
        self.mlr_curve = self.mlr_plot.plot(pen=pg.mkPen(green, width=2))
        self.mlr_lower = self.mlr_plot.plot(pen=pg.mkPen(None))
        self.mlr_upper = self.mlr_plot.plot(pen=pg.mkPen(None))
        self.mlr_band = pg.FillBetweenItem(
            self.mlr_lower, self.mlr_upper, brush=pg.mkBrush(green + "40")
        )
        self.mlr_plot.addItem(self.mlr_band)
        self.fd_curve = self.mlr_plot.plot(
            pen=pg.mkPen(orange, width=1), symbol="o", symbolSize=3, symbolBrush=orange
        )
        self.window_region = pg.LinearRegionItem(brush=pg.mkBrush(blue + "20"), movable=True)
        self.window_region.setZValue(-10)
        self.mass_plot.addItem(self.window_region)
        self.window_region.sigRegionChangeFinished.connect(self._region_dragged)
        self.time_cursor = TimeCursor(parent=self, describe=model.time_text)
        for plot in (self.mass_plot, self.residual_plot, self.mlr_plot):
            self.time_cursor.attach(plot)
        self.time_cursor.moved.connect(model.set_time)
        model.cursorChanged.connect(self.time_cursor.set)
        self._marks: list[tuple[pg.PlotItem, pg.GraphicsObject, str]] = []

        self.layer_actions: dict[str, QAction] = {}
        for layer in LAYERS:
            action = QAction(layer.label, self)
            action.setCheckable(True)
            action.setChecked(layer.default)
            action.toggled.connect(self._redraw_layers)
            self.layer_actions[layer.key] = action
        for plot in (self.mass_plot, self.residual_plot, self.mlr_plot):
            menu = plot.getViewBox().menu
            menu.addSeparator()
            show = menu.addMenu("Show")
            for action in self.layer_actions.values():
                show.addAction(action)

        plots = QWidget()
        plots_layout = QVBoxLayout(plots)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.addWidget(self.mass_widget, 3)
        plots_layout.addWidget(self.residual_widget, 1)
        plots_layout.addWidget(self.mlr_widget, 3)
        # Before a result: what to do, in place of two empty plots.
        self.empty = QWidget()
        empty_layout = QVBoxLayout(self.empty)
        empty_label = QLabel(
            "Process the run (Process this run, above the tabs) to see the smoothed mass, its "
            "residuals and the mass loss rate. The exposure window above can be changed first."
        )
        empty_label.setWordWrap(True)
        empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addStretch(1)
        empty_layout.addWidget(empty_label)
        empty_layout.addStretch(1)
        plots_layout.addWidget(self.empty, 4)
        key = QLabel(
            "Blue: smoothed mass. Shaded blue: the exposure window; drag its edges, then Apply "
            "above the tabs. Green: mass loss rate and its band. Show, above the plots, adds "
            "more marks."
        )
        make_hint(key)
        self.show_button = show_button(list(self.layer_actions.values()), self)
        top = QHBoxLayout()
        top.addStretch(1)
        top.addWidget(self.show_button)
        plots_layout.insertLayout(0, top)
        plots_layout.addWidget(key)

        self._build_side()
        # The side panel scrolls rather than setting the window's smallest height.
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_scroll.setWidget(self.side)
        side_scroll.setMinimumWidth(self.side.minimumWidth() + 16)
        splitter = QSplitter()
        splitter.setObjectName("mass_main")
        splitter.addWidget(plots)
        splitter.addWidget(side_scroll)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)

        model.runOpened.connect(self._run_opened)
        model.resultChanged.connect(self.refresh)
        model.pendingChanged.connect(self._pending_changed)
        model.jobStarted.connect(lambda title: self._update_actions())
        model.jobEnded.connect(self._job_ended)
        model.queue.changed.connect(self._update_actions)
        self.refresh()

    def _build_side(self) -> None:
        self.side = QWidget()
        self.side.setMinimumWidth(280)
        controls = QGroupBox("Smoothing")
        form = QFormLayout(controls)
        self.segments_box = QSpinBox()
        self.segments_box.setRange(5, 500)
        self.segments_box.setToolTip(
            "How many equal pieces the mass curve is fitted with over the exposure. More "
            "pieces can follow faster changes in the mass loss rate; how smooth the curve is "
            "is still chosen from the data. The default is 70."
        )
        self.segments_box.valueChanged.connect(self._setting_changed)
        form.addRow("Segments", self.segments_box)
        # A label beside a long dropdown is squeezed to nothing; such a row puts it above.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.lambda_method_box = QComboBox()
        self.lambda_method_box.addItem("V-curve (default)", "v_curve")
        self.lambda_method_box.addItem("Cross-validation on blocks", "blocked_cv")
        self.lambda_method_box.addItem("Set by hand", "fixed")
        self.lambda_method_box.setToolTip(
            "How smooth the curve is made. The V-curve (the default) picks it from how the "
            "fit and the curve's roughness trade off; on a noisy record with real bends, such "
            "as gypsum, it can pick a curve far too stiff to follow them. Cross-validation "
            "leaves out short blocks of the record in turn and picks the smoothest curve that "
            "predicts them about as well as the best; the balance's noise does not fool it. "
            "Set by hand uses the λ typed below."
        )
        self.lambda_method_box.currentIndexChanged.connect(self._lambda_method_changed)
        form.addRow("Smoothness chosen by", self.lambda_method_box)
        self.lambda_box = LambdaBox()
        self.lambda_box.setToolTip(
            "The smoothing weight λ: larger is smoother. It shows the λ the last fit used; "
            "choose Set by hand above to type one (such as 500 or 3e5). The arrows step by "
            "about 26 %. The readout's ED, the curve's effective number of free parameters, "
            "says how flexible the fit is."
        )
        self.lambda_box.valueChanged.connect(self._setting_changed)
        form.addRow("Smoothing λ", self.lambda_box)
        self.cv_block_box = QDoubleSpinBox()
        self.cv_block_box.setRange(0.1, 3600.0)
        self.cv_block_box.setDecimals(2)
        self.cv_block_box.setSuffix(" s")
        self.cv_block_box.setToolTip(
            "Length of the pieces of record left out together. Longer than the balance "
            "noise's memory (under a second) and shorter than the gaps between the curve's "
            "knots works best. The default is 10 s."
        )
        self.cv_block_box.valueChanged.connect(self._setting_changed)
        form.addRow("Block", self.cv_block_box)
        self.cv_folds_box = QSpinBox()
        self.cv_folds_box.setRange(2, 100)
        self.cv_folds_box.setToolTip(
            "How many interleaved sets of blocks are left out in turn: block 1 goes in set 1, "
            "block 2 in set 2, and so on. The default is 10."
        )
        self.cv_folds_box.valueChanged.connect(self._setting_changed)
        form.addRow("Folds", self.cv_folds_box)
        self.cv_rule_box = QComboBox()
        self.cv_rule_box.addItem("Smoothest near the best (default)", "one_se")
        self.cv_rule_box.addItem("Best prediction", "minimum")
        self.cv_rule_box.setToolTip(
            "Which curve the cross-validation takes: the smoothest whose prediction error is "
            "within one standard error of the best (the default, a steadier mass loss rate), "
            "or the best (follows the record more closely, and can wobble where the balance "
            "is noisy)"
        )
        self.cv_rule_box.currentIndexChanged.connect(self._setting_changed)
        form.addRow("Cross-validation takes", self.cv_rule_box)
        self._cv_rows = (self.cv_block_box, self.cv_folds_box, self.cv_rule_box)
        self._smoothing_form = form
        self.cost_label = QLabel("")
        self.cost_label.setWordWrap(True)
        form.addRow(self.cost_label)
        self.advanced = QGroupBox("Advanced")
        self.advanced.setCheckable(True)
        self.advanced.setChecked(False)
        self.advanced.setToolTip("Settings most runs never need; tick to change them")
        advanced = QFormLayout(self.advanced)
        # Labels above their dropdowns: beside them, the panel squeezed them to nothing.
        advanced.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.grid_box = QComboBox()
        self.grid_box.addItem("Interpolated from the samples (default)", "interpolate_samples")
        self.grid_box.addItem("From the curve at each second", "evaluate_spline")
        self.grid_box.setToolTip(
            "How the one-per-second values are made: worked out at each balance sample and "
            "interpolated to whole seconds (the default), or read from the fitted curve at "
            "each second"
        )
        self.grid_box.currentIndexChanged.connect(self._setting_changed)
        advanced.addRow("Values on whole seconds", self.grid_box)
        self.axis_box = QComboBox()
        self.axis_box.addItem("Microseconds since 1970 (default)", "epoch_microseconds")
        self.axis_box.addItem("Seconds from the exposure start", "exposure_seconds")
        self.axis_box.setToolTip(
            "The time numbers the curve is fitted on. Keep the default unless you are "
            "checking whether it matters."
        )
        self.axis_box.currentIndexChanged.connect(self._setting_changed)
        advanced.addRow("Time scale of the fit", self.axis_box)
        self.step_on_box = QComboBox()
        self.step_on_box.addItem("Mean 5 to 15 s after contact (default)", "mean_5_15_s")
        self.step_on_box.addItem("Line back to contact", "extrapolated")
        self.step_on_box.setToolTip(
            "How the readout's heater-on step (the balance's jump when the heater lands, "
            "force, not mass) is measured. The default, the mean 5 to 15 s after contact, "
            "counts mass already lost by then as a fall, so it reads low, even negative, for "
            "a specimen losing mass from the start, such as gypsum. Line back to contact fits "
            "the first 5 s and takes its value at contact. Only the reported step changes; the "
            "mass and mass loss rate do not."
        )
        self.step_on_box.currentIndexChanged.connect(self._setting_changed)
        advanced.addRow("Heater-on step", self.step_on_box)
        form.addRow(self.advanced)

        window = QGroupBox("Exposure window (run time)")
        wform = QFormLayout(window)
        self.start_box = QDoubleSpinBox()
        self.end_box = QDoubleSpinBox()
        for box in (self.start_box, self.end_box):
            box.setDecimals(2)
            box.setRange(0.0, 1e6)
            box.setSuffix(" s")
            box.valueChanged.connect(self._window_typed)
        self.start_box.setToolTip(
            "When the exposure starts, in run seconds. Type a time or drag the left edge of "
            "the shaded window on the mass plot."
        )
        self.end_box.setToolTip(
            "When the exposure ends, in run seconds. Type a time or drag the right edge of "
            "the shaded window on the mass plot."
        )
        wform.addRow("Start", self.start_box)
        wform.addRow("End", self.end_box)
        self.window_state = QLabel("")
        self.window_state.setWordWrap(True)
        wform.addRow(self.window_state)
        self.reset_window_button = QPushButton("Back to the detected window")
        self.reset_window_button.setToolTip(
            "Forget the window set by hand; processing finds it again from the contact "
            "switch or the wall temperature"
        )
        self.reset_window_button.clicked.connect(self.request_reset_window)
        wform.addRow(self.reset_window_button)

        self.export_button = QPushButton("Export…")
        self.export_button.setToolTip(
            "Choose what to export, with this run chosen: tables, formats, plots and report"
        )
        self.export_button.clicked.connect(self.exportRequested)
        self.status = QLabel("Not processed yet.")
        self.status.setWordWrap(True)
        self.readout = QLabel("")
        self.readout.setWordWrap(True)
        self.readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.findings_line = QLabel("")
        self.findings_line.setWordWrap(True)
        self.findings_line.setTextFormat(Qt.TextFormat.RichText)
        self.findings_line.linkActivated.connect(lambda _link: self.showFindingsRequested.emit())

        buttons = QHBoxLayout()
        buttons.addWidget(self.export_button)
        layout = QVBoxLayout(self.side)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(controls)
        layout.addWidget(window)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        layout.addWidget(self.readout)
        layout.addWidget(self.findings_line)
        layout.addStretch(1)

    # State

    def _recipe_values(self) -> dict[str, Any]:
        try:
            recipe = self.model.session.resolved_recipe()
        except CapaAnalyzeError:
            return {}
        smooth = recipe.mass.smooth
        return {
            "mass.smooth.segments": smooth.segments,
            "mass.smooth.lambda_method": smooth.lambda_method,
            "mass.smooth.lambda_value": smooth.lambda_value,
            "mass.smooth.cv_block_s": smooth.cv_block_s,
            "mass.smooth.cv_folds": smooth.cv_folds,
            "mass.smooth.cv_rule": smooth.cv_rule,
            "mass.smooth.grid": smooth.grid,
            "mass.smooth.axis": smooth.axis,
            "mass.heater_step_on": recipe.mass.heater_step_on,
        }

    def _chosen(self, base: dict[str, Any]) -> dict[str, Any]:
        method = self.lambda_method_box.currentData()
        by_hand = method == "fixed" and self.lambda_box.value() > 0
        return {
            "mass.smooth.segments": self.segments_box.value(),
            "mass.smooth.lambda_method": method,
            # λ is the run's own only when set by hand; otherwise the box shows the fit's.
            "mass.smooth.lambda_value": (
                float(self.lambda_box.value()) if by_hand else base.get("mass.smooth.lambda_value")
            ),
            "mass.smooth.cv_block_s": float(self.cv_block_box.value()),
            "mass.smooth.cv_folds": self.cv_folds_box.value(),
            "mass.smooth.cv_rule": self.cv_rule_box.currentData(),
            "mass.smooth.grid": self.grid_box.currentData(),
            "mass.smooth.axis": self.axis_box.currentData(),
            "mass.heater_step_on": self.step_on_box.currentData(),
        }

    def changed_settings(self) -> dict[str, Any]:
        """Settings the user changed from the recipe the run would use now."""
        base = self._recipe_values()
        return {k: v for k, v in self._chosen(base).items() if base.get(k) != v}

    def _fitted_lambda(self) -> float | None:
        """λ of the accepted result's fit, or None."""
        if self.view is None:
            return None
        value = self.view.summary.get("fit", {}).get("lambda")
        return None if value is None else float(value)

    def _lambda_method_changed(self) -> None:
        if not self._loading:
            self.lambda_box.blockSignals(True)
            if self.lambda_method_box.currentData() == "fixed":
                # Start from the λ the last fit used, rounded as shown.
                fitted = self._fitted_lambda()
                start = self.lambda_box.value() or fitted or LAMBDA_BY_HAND
                self.lambda_box.setValue(float(f"{start:.4g}"))
            else:
                self.lambda_box.setValue(self._fitted_lambda() or 0.0)
            self.lambda_box.blockSignals(False)
        self._show_smoothing_rows()
        self._setting_changed()

    def _show_smoothing_rows(self) -> None:
        """λ can be typed only when set by hand; the cross-validation's rows show only
        when it chooses λ."""
        method = self.lambda_method_box.currentData()
        self.lambda_box.setEnabled(method == "fixed")
        self.lambda_box.setMinimum(1e-6 if method == "fixed" else 0.0)
        for box in self._cv_rows:
            self._smoothing_form.setRowVisible(box, method == "blocked_cv")

    def base_window(self) -> tuple[float, float] | None:
        """The window without changes: the accepted result's, else the one processing
        would use now (detected, or saved as set by hand)."""
        if self.view is not None:
            return self.view.window
        return None if self._expected is None else self._expected[:2]

    def window_changed(self) -> bool:
        """True when the window shown differs from :meth:`base_window`."""
        base = self.base_window()
        if base is None:
            return False
        start, end = base
        return (
            abs(self.start_box.value() - start) > 0.005 or abs(self.end_box.value() - end) > 0.005
        )

    def window_backwards(self) -> bool:
        """True when the start typed is not before the end."""
        return self.start_box.value() >= self.end_box.value()

    def _push(self, change: Any) -> None:
        """Tell the run model about a change made here, without reloading the controls."""
        self._pushing = True
        try:
            change()
        finally:
            self._pushing = False
        self._update_actions()

    def _setting_changed(self) -> None:
        if self._loading:
            return
        base = self._recipe_values()

        def change() -> None:
            for path, value in self._chosen(base).items():
                self.model.set_setting(path, None if base.get(path) == value else value)

        self._push(change)

    def _window_edited(self) -> None:
        if self._loading or self.base_window() is None:
            return
        changed = self.window_changed() and not self.window_backwards()
        window = (self.start_box.value(), self.end_box.value()) if changed else None
        self._push(lambda: self.model.set_window(window))

    def _pending_changed(self) -> None:
        if not self._pushing:
            self._load_controls()
        self._update_actions()

    def _run_opened(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        """Redraw from the accepted revision and reload the controls."""
        self._loading = True
        try:
            result = self.model.mass_result() if self.model.has_run else None
            self.view = None if result is None else MassView.from_result(result)
            self._expected = (
                self.model.session.expected_window()
                if self.view is None and self.model.has_run
                else None
            )
            self._draw()
        finally:
            self._loading = False
        self._load_controls()
        self._show_cost()
        self._update_actions()

    def _load_controls(self) -> None:
        """Show the settings the run would be processed with: saved, then changes not applied."""
        self._loading = True
        try:
            values = self._recipe_values()
            pending = self.model.changes
            values.update(pending.settings)
            self.segments_box.setValue(int(values.get("mass.smooth.segments", 70)))
            method = values.get("mass.smooth.lambda_method", "v_curve")
            self.lambda_method_box.setCurrentIndex(max(self.lambda_method_box.findData(method), 0))
            self._show_smoothing_rows()
            shown = (
                values.get("mass.smooth.lambda_value")
                if method == "fixed"
                else self._fitted_lambda()
            )
            self.lambda_box.setValue(float(shown or 0.0))
            self.cv_block_box.setValue(float(values.get("mass.smooth.cv_block_s", 10.0)))
            self.cv_folds_box.setValue(int(values.get("mass.smooth.cv_folds", 10)))
            self.cv_rule_box.setCurrentIndex(
                max(self.cv_rule_box.findData(values.get("mass.smooth.cv_rule")), 0)
            )
            self.grid_box.setCurrentIndex(
                max(self.grid_box.findData(values.get("mass.smooth.grid")), 0)
            )
            self.axis_box.setCurrentIndex(
                max(self.axis_box.findData(values.get("mass.smooth.axis")), 0)
            )
            self.step_on_box.setCurrentIndex(
                max(self.step_on_box.findData(values.get("mass.heater_step_on")), 0)
            )
            window = pending.window or self.base_window()
            if window is not None:
                self._set_window_boxes(*window)
                self.window_region.blockSignals(True)
                self.window_region.setRegion(window)
                self.window_region.blockSignals(False)
        finally:
            self._loading = False

    def _draw(self) -> None:
        v = self.view
        processed = v is not None
        self.residual_widget.setVisible(processed)
        self.mlr_widget.setVisible(processed)
        self.empty.setVisible(not processed and self.model.has_run)
        label_bottom_only(
            [self.mass_plot, self.residual_plot, self.mlr_plot] if processed else [self.mass_plot]
        )
        for curve in (
            self.sample_curve,
            self.smooth_curve,
            self.lower_curve,
            self.upper_curve,
            self.raw_curve,
            self.residual_curve,
            self.mlr_curve,
            self.mlr_lower,
            self.mlr_upper,
            self.fd_curve,
        ):
            curve.setData([], [])
        for plot, item, _ in self._marks:
            plot.removeItem(item)
        self._marks = []
        if v is None:
            self.readout.setText("")
            self.findings_line.setText("")
            self.status.setText("Not processed yet." if self.model.has_run else "Open a run first.")
            self._draw_before_processing()
            return
        self.sample_curve.setData(*peak_decimate(v.sample_s, v.mass_g))
        self.smooth_curve.setData(*peak_decimate(v.sample_s, v.smoothed_g))
        self.residual_curve.setData(*peak_decimate(v.sample_s, v.residual_g))
        self.mlr_curve.setData(v.grid_s, v.mlr)
        self.mlr_lower.setData(v.grid_s, v.mlr_lower)
        self.mlr_upper.setData(v.grid_s, v.mlr_upper)
        self.window_region.blockSignals(True)
        self.window_region.setRegion(v.window)
        self.window_region.blockSignals(False)
        self.window_region.show()
        self._set_window_boxes(*v.window)
        self.readout.setText(
            "<br>".join(f"<b>{label}</b>: {value}" for label, value in v.readout())
        )
        self.findings_line.setText(_findings_line(v.qa))
        self.status.setText(f"Result processed {when_processed(v.rev_id)}.")
        self.status.setToolTip(f"Result {v.rev_id}")
        self._add_marks()
        self._redraw_layers()
        self.mass_plot.enableAutoRange()

    def _draw_before_processing(self) -> None:
        """Before a result: the balance record with the window processing would use,
        so the window can be changed before the first processing."""
        expected = self._expected
        record = self.model.mass() if self.model.has_run and expected is not None else None
        if expected is None or record is None:
            self.window_region.hide()
            return
        t_ns, grams, spikes = record
        keep = ~spikes  # balance spikes would set the scale and flatten the record
        self.sample_curve.setData(*peak_decimate(t_ns[keep] / 1e9, grams[keep]))
        self.window_region.blockSignals(True)
        self.window_region.setRegion(expected[:2])
        self.window_region.blockSignals(False)
        self.window_region.show()
        self._set_window_boxes(*expected[:2])
        self.mass_plot.enableAutoRange()

    def _add_marks(self) -> None:
        m = self.model
        if not m.has_run:
            return
        for w in m.contact():
            if w.start_ns is None or w.end_ns is None:
                continue
            region = pg.LinearRegionItem(
                (w.start_ns / 1e9, w.end_ns / 1e9), movable=False, brush="#e07b5f30"
            )
            self._marks.append((self.mass_plot, region, "contact"))
        for w in m.windows():
            for edge in (w.start_ns, w.end_ns):
                if edge is not None:
                    line = pg.InfiniteLine(edge / 1e9, angle=90, pen=_STEP_PEN)
                    self._marks.append((self.mass_plot, line, "steps"))
        for plot, item, _ in self._marks:
            plot.addItem(item, ignoreBounds=True)

    def shown(self, key: str) -> bool:
        """True when an optional mark is shown."""
        return self.layer_actions[key].isChecked()

    def _redraw_layers(self) -> None:
        v = self.view
        if v is None:
            return
        if self.shown("band"):
            self.lower_curve.setData(*peak_decimate(v.sample_s, v.lower_g))
            self.upper_curve.setData(*peak_decimate(v.sample_s, v.upper_g))
        else:
            self.lower_curve.setData([], [])
            self.upper_curve.setData([], [])
        if self.shown("raw") and self.model.has_run and v.offset_g is not None:
            record = self.model.mass()
            if record is not None:
                t_ns, grams, _ = record
                self.raw_curve.setData(*peak_decimate(t_ns / 1e9, grams - v.offset_g))
        else:
            self.raw_curve.setData([], [])
        if self.shown("comparison"):
            self.fd_curve.setData(*v.comparison())
        else:
            self.fd_curve.setData([], [])
        for _, item, key in self._marks:
            item.setVisible(self.shown(key))

    def _set_window_boxes(self, start: float, end: float) -> None:
        for box, value in ((self.start_box, start), (self.end_box, end)):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
        self._update_actions()

    def _region_dragged(self) -> None:
        start, end = self.window_region.getRegion()
        self._set_window_boxes(float(start), float(end))
        self._window_edited()

    def _window_typed(self) -> None:
        self.window_region.blockSignals(True)
        self.window_region.setRegion((self.start_box.value(), self.end_box.value()))
        self.window_region.blockSignals(False)
        self._window_edited()

    def _show_cost(self) -> None:
        run = self.model.session.run
        if run is None:
            self.cost_label.setText("")
            return
        try:
            recipe = self.model.session.resolved_recipe()
            expected = processing.cost(run, recipe, self.model.session.settings.ir_threads())
        except CapaAnalyzeError:
            expected = None
        self.cost_label.setText(
            ""
            if not expected
            else f"IR passes: about {expected['seconds'] / 60:.0f} min on {expected['cores']} "
            f"threads and {expected['memory_bytes'] / 2**30:.1f} GB of memory (reused if the "
            "inputs have not changed)."
        )

    def _update_actions(self) -> None:
        m = self.model
        running = m.busy()
        ready = m.has_run and m.can_process()
        pending = m.changes
        self.export_button.setEnabled(ready and self.view is not None and not running)
        source = (
            self.view.window_source
            if self.view is not None
            else (None if self._expected is None else self._expected[2])
        )
        self.reset_window_button.setEnabled(
            source is not None
            and (source == "manual" or pending.window is not None)
            and not pending.detected_window
            and not running
        )
        for box in (self.start_box, self.end_box):
            box.setEnabled(source is not None)
        self.window_state.setStyleSheet("")
        if source is None:
            self.window_state.setText(
                "No exposure window could be found; process the run to see why."
                if m.has_run and self.view is None
                else ""
            )
        elif self.window_backwards():
            self.window_state.setText("The start must be before the end. Not recorded.")
            self.window_state.setStyleSheet(colours.error_style())
        elif pending.detected_window:
            self.window_state.setText("Back to the detected window, not applied.")
        elif pending.window is not None:
            self.window_state.setText("Set by hand, not applied.")
        else:
            self.window_state.setText(f"From: {_source(source)}")

    def _job_ended(self, state: str, message: str) -> None:
        self._update_actions()
        if state == "failed":
            self.status.setText("The job failed; nothing was saved.")
        else:
            self.status.setText(message)

    # Actions

    def request_reset_window(self) -> None:
        """Go back to the detected window (listed with the changes; applied with them)."""
        self.model.use_detected_window()

    # Dialogs (small methods so tests can answer them)

    def show_error(self, title: str, message: str) -> None:
        """Tell the user something went wrong."""
        LOG.add(f"{title}: {message}", "error")
        QMessageBox.warning(self, title, message)

    def show_info(self, title: str, message: str) -> None:
        """Tell the user something worked."""
        LOG.add(f"{title}: {message}")
        QMessageBox.information(self, title, message)


__all__ = ["LAYERS", "MassWorkspace"]
