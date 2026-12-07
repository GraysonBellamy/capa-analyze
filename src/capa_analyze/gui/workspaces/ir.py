"""The IR workspace.

Left: the frame in view as counts, apparent temperature (the segmentation
image) or object temperature, a statistic image from the overview, a filter
step map, or the cavity fit's image, model or residual; layers that toggle
(the region, the filter, saturated pixels, and the cavity fit's circles); the
region with its handles, where it comes from, Undo and Redo, **Use detected
region** and **Draw region**; a frame scrubber with play, step and the frame
number. The readout under the image gives the value at the
pointer and, in object temperature, the radiometry inspector: the shares of
the signal from the object, the reflected background, the mirror and the air.
A mode the run cannot show is greyed out in the list, its tooltip saying why:
object temperature and the statistic images before the run is processed, and
the statistic images when the region was drawn by hand. When there is nothing
to show (no frame loaded, or no ε for the frame in view) the image is cleared.

The region shown is the accepted result's (detected, or drawn by hand and
saved). Every pixel of it counts toward the temperature. Dragging it, drawing
one or going back to the detected one is not applied here: it joins the run's
changes listed above the tabs, and Apply there saves them all and processes
once.

Right: the back-face temperature with its ±1 σ band and the region's mean
signal against exposure time, the uncertainty budget as stacked components,
and the emissivity curve with this run's temperature range shaded. A vertical
line marks the frame in view on the time plots.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut, QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.gui import colours
from capa_analyze.gui.units import TEMPERATURE
from capa_analyze.gui.viewmodels.cavity import IMAGES as CAVITY_IMAGES
from capa_analyze.gui.viewmodels.cavity import CavityModel
from capa_analyze.gui.viewmodels.filter import FilterModel
from capa_analyze.gui.viewmodels.ir import (
    CAVITY_MODES,
    MODE_HELP,
    MODES,
    OVERVIEW_MODES,
    IrModel,
)
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.gui.widgets import filter_style as style
from capa_analyze.gui.widgets.cavity_panel import CavityPanel
from capa_analyze.gui.widgets.filter_panel import FilterLegend, FilterPanel
from capa_analyze.gui.widgets.frame_bar import FrameBar
from capa_analyze.gui.widgets.hint import hint
from capa_analyze.gui.widgets.image_view import IrImageView
from capa_analyze.gui.widgets.plot_pane import label_bottom_only, style_plot
from capa_analyze.gui.widgets.time_cursor import TimeCursor
from capa_analyze.methods.filters import STEPS

LAYER_COLOURS = {
    "region": (90, 200, 255, 50),
    "saturated": (255, 230, 0, 200),
}
LAYER_LABELS = {
    "region": "Region",
    "filter": "Filter",
    "saturated": "Saturated pixels",
    "cavity": "Cavity circles",
}
CIRCLE_COLOURS = (
    colours.GREEN,
    colours.AQUA,
    colours.BLUE,
    colours.VIOLET,
    colours.ORANGE,
    colours.MAGENTA,
)
OUTSIDE_CAVITY_MASK = (128, 128, 128, 110)
"""Pixels inside the cavity fit's window that the fit did not use: shaded grey."""

BUDGET_COLOURS = {
    "shared": colours.BLUE,
    "emissivity": colours.GREEN,
    "spatial": colours.ORANGE,
    "reflected": colours.VIOLET,
    "camera": colours.MAGENTA,
}
"""Each part of the uncertainty: its series colour (an index into the fixed order)."""
BUDGET_LABELS = {
    "shared": (
        "Calibration",
        "the camera calibration's constants, reflectance and path length, shared with the "
        "emissivity curve",
    ),
    "emissivity": ("Emissivity curve", "the emissivity curve's own uncertainty"),
    "spatial": (
        "Spread over the region",
        "how much the region's pixels differ (the standard error of their mean)",
    ),
    "reflected": (
        "Surroundings",
        "this run's air and mirror temperature, humidity, wall thermocouple and band offset",
    ),
    "camera": ("Camera state", "half the change for a ±2 % scale on the emissivity transfer"),
}
"""Each part of the uncertainty: its name on screen and what it comes from."""
TEMPERATURE_NAME = "Back-face temperature (IR)"


def _plot(left: str, bottom: str = "Exposure time (s)") -> pg.PlotWidget:
    widget = pg.PlotWidget()
    style_plot(widget.getPlotItem(), left, bottom)
    return widget


def _angle(theta_rad: float) -> str:
    """Degrees to one decimal, never "-0.0"."""
    text = f"{math.degrees(theta_rad):.1f}"
    return "0.0" if text == "-0.0" else text


def _budget_key(budget_colours: dict[str, int] = BUDGET_COLOURS) -> str:
    """The uncertainty plot's key, as a line of coloured squares and names."""
    parts = [
        f"<span style='color:{colours.series(slot)}'>■</span> {BUDGET_LABELS[key][0]}"
        for key, slot in budget_colours.items()
    ]
    return "&nbsp;&nbsp;".join([*parts, "— Total"])


class IrWorkspace(QWidget):
    """Frame, region and the temperature result of one run."""

    def __init__(self, review: RunModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.review = review
        self.model = IrModel(review, self)
        self.filter_model = FilterModel(review, self.model, self)
        self.filter_panel = FilterPanel(self.filter_model)
        self.cavity_model = CavityModel(review, self)
        self.cavity_panel = CavityPanel(self.cavity_model)
        self.legend = FilterLegend(self.filter_model)
        self.legend.setVisible(False)
        self.cavity_legend = QLabel()
        self.cavity_legend.setWordWrap(True)
        self.cavity_legend.setVisible(False)
        self._map_step: str | None = None
        self._last_mode = "counts"

        self.image = IrImageView()
        self.mode = QComboBox()
        for key, label in MODES:
            self.mode.addItem(label, key)
        self.layer_boxes: dict[str, QCheckBox] = {}
        layers = QHBoxLayout()
        for key, label in LAYER_LABELS.items():
            box = QCheckBox(label)
            box.setChecked(key in ("filter", "saturated"))
            box.toggled.connect(self._draw_layers)
            self.layer_boxes[key] = box
            layers.addWidget(box)
        layers.addStretch(1)
        self.detect_button = QPushButton("Use detected region")
        self.detect_button.setToolTip(
            "Forget the region drawn by hand and detect it on the run's variance image "
            "(applied with the other changes)"
        )
        self.draw_button = QPushButton("Draw region")
        self.draw_button.setToolTip("Start a region by hand: a circle to drag into place")
        self.undo_button = QPushButton("Undo")
        self.redo_button = QPushButton("Redo")
        self.undo_button.setEnabled(False)
        self.redo_button.setEnabled(False)
        self.region_label = QLabel()
        self.region_label.setWordWrap(True)
        self.region_hint = hint(
            "Drag the green outline or its handles on the image to change the region, or move "
            "it with Alt and the arrow keys (with Shift, 10 px a step); the change joins the "
            "others above the tabs."
        )

        self.frames = FrameBar()
        self.slider = self.frames.slider
        self.play_button = self.frames.play_button
        self.prev_button = self.frames.prev_button
        self.next_button = self.frames.next_button
        self.frame_box = QSpinBox()
        self.frame_box.setToolTip("Physical frame number in the IR file")
        self.frame_box.setKeyboardTracking(False)
        self.time_label = QLabel("t = –")

        self.temperature = _plot("Back-face temperature (K)")
        self.signal = _plot("Region mean (counts)")
        self.budget = _plot("Uncertainty, 1 σ (K)")
        self.curve = _plot("Emissivity", bottom="Temperature (K)")
        self.signal.setXLink(self.temperature)
        self.budget.setXLink(self.temperature)
        label_bottom_only([w.getPlotItem() for w in (self.temperature, self.signal, self.budget)])
        # The shared time cursor, on exposure time here.
        self.time_cursor = TimeCursor(
            parent=self,
            describe=lambda exposure_s: self.review.time_text(
                exposure_s + (self._exposure_origin() or 0.0)
            ),
        )
        for widget in (
            self.temperature,
            self.signal,
            self.budget,
            self.cavity_panel.bands,
            self.cavity_panel.tsurr,
        ):
            self.time_cursor.attach(widget.getPlotItem())
        # Keys sit outside the plots, so nothing covers the curves.
        self.temperature.getPlotItem().setTitle(
            f"{TEMPERATURE_NAME} with its 1 σ band; dashed: the filter's preview", size="9pt"
        )
        self.budget_key = QLabel(_budget_key())
        self.budget_key.setWordWrap(True)
        self.budget_key.setToolTip(
            "What each part of the uncertainty comes from:\n"
            + "\n".join(f"{name}: {what}." for name, what in BUDGET_LABELS.values())
            + "\nTotal: all parts together (the line)."
        )
        self.budget.setToolTip(self.budget_key.toolTip())

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Show"))
        controls.addWidget(self.mode, 1)
        region_row = QHBoxLayout()
        region_row.addWidget(self.region_label, 1)
        for button in (
            self.undo_button,
            self.redo_button,
            self.detect_button,
            self.draw_button,
        ):
            region_row.addWidget(button)
        scrub = QHBoxLayout()
        scrub.addWidget(self.frames, 1)
        scrub.addWidget(QLabel("Frame"))
        scrub.addWidget(self.frame_box)
        scrub.addWidget(self.time_label)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addLayout(controls)
        left_layout.addLayout(layers)
        left_layout.addWidget(self.image, 1)
        left_layout.addWidget(self.legend)
        left_layout.addWidget(self.cavity_legend)
        left_layout.addLayout(scrub)
        left_layout.addLayout(region_row)
        left_layout.addWidget(self.region_hint)
        budget = QWidget()
        budget_layout = QVBoxLayout(budget)
        budget_layout.setContentsMargins(0, 0, 0, 0)
        budget_layout.setSpacing(0)
        budget_layout.addWidget(self.budget, 1)
        budget_layout.addWidget(self.budget_key)
        plots = QSplitter(Qt.Orientation.Vertical)
        plots.setObjectName("ir_temperature_plots")
        for w in (self.temperature, self.signal, budget, self.curve):
            plots.addWidget(w)
        # Four plots share a narrow column; a double-click gives one the whole column.
        self.plot_panes: list[tuple[pg.PlotWidget, QWidget]] = [
            (self.temperature, self.temperature),
            (self.signal, self.signal),
            (self.budget, budget),
            (self.curve, self.curve),
        ]
        for widget, _ in self.plot_panes:
            widget.setToolTip("Double-click to enlarge this plot; again to see all four")
            widget.scene().sigMouseClicked.connect(
                lambda event, w=widget: self._plot_clicked(w, event)
            )
        self.side_tabs = QTabWidget()
        self.side_tabs.addTab(plots, "Temperature")
        self.side_tabs.addTab(self.filter_panel, "Filter")
        self.side_tabs.addTab(self.cavity_panel, "Cavity")
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setObjectName("ir_main")
        split.addWidget(left)
        split.addWidget(self.side_tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.addWidget(split)

        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.slider.valueChanged.connect(self._slid)
        self.frames.install_keys(self)
        for arrow, dx, dy in (
            ("Left", -1, 0),
            ("Right", 1, 0),
            ("Up", 0, -1),
            ("Down", 0, 1),
        ):
            for keys, step in ((f"Alt+{arrow}", 1), (f"Shift+Alt+{arrow}", 10)):
                shortcut = QShortcut(QKeySequence(keys), self)
                shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
                shortcut.activated.connect(
                    lambda dx=dx * step, dy=dy * step: self.nudge_region(dx, dy)
                )
        self.frame_box.valueChanged.connect(review.set_frame)
        self.detect_button.clicked.connect(self.auto_detect)
        self.draw_button.clicked.connect(review.start_region)
        self.undo_button.clicked.connect(review.undo_stack.undo)
        self.redo_button.clicked.connect(review.undo_stack.redo)
        review.undo_stack.canUndoChanged.connect(self.undo_button.setEnabled)
        review.undo_stack.canRedoChanged.connect(self.redo_button.setEnabled)
        self.image.roiEdited.connect(review.edit_roi)
        self.image.roiMoving.connect(lambda roi: self._draw_layers(roi=roi))
        self.image.pointed.connect(self._pointed)
        review.runOpened.connect(self._run_opened)
        review.irReady.connect(self._run_opened)
        review.frameChanged.connect(self._frame_changed)
        review.roiChanged.connect(self._roi_changed)
        review.pendingChanged.connect(self._update_region)
        self.model.changed.connect(self._result_changed)
        review.cursorChanged.connect(self._cursor_changed)
        self.time_cursor.moved.connect(self._cursor_dragged)
        self.filter_panel.showMap.connect(self.show_map)
        self.cavity_panel.showImage.connect(self.show_cavity_image)
        self.cavity_panel.zoomCavity.connect(self.zoom_to_cavity)
        self.cavity_model.changed.connect(self._cavity_changed)
        TEMPERATURE.changed.connect(self._result_changed)
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(300)
        self._filter_timer.timeout.connect(self._filter_changed)
        self.filter_model.changed.connect(self._filter_timer.start)
        self.preview_curve = pg.PlotDataItem(
            pen=pg.mkPen(colours.series(colours.AQUA), width=1.5, style=Qt.PenStyle.DashLine),
            connect="finite",
            name="filter preview",
        )
        self._run_opened()

    # Run and frames

    def _timed(self) -> NDArray[np.int64]:
        return self.review.timed_frames if self.review.ir_ready else np.zeros(0, np.int64)

    def _run_opened(self) -> None:
        timed = self._timed()
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(int(timed.size) - 1, 0))
        self.slider.blockSignals(False)
        src = self.review.session.ir
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(0, max(src.index.n_physical - 1, 0) if src is not None else 0)
        self.frame_box.blockSignals(False)
        self.image.set_roi(self.review.roi if self.review.ir_ready else None)
        self._update_region()
        self._result_changed()
        if self.review.frame is not None:
            self._frame_changed(self.review.frame)

    def _slid(self, position: int) -> None:
        timed = self._timed()
        if timed.size:
            self.review.set_frame(int(timed[min(position, timed.size - 1)]))

    def _frame_changed(self, frame: int) -> None:
        timed = self._timed()
        if timed.size:
            pos = int(np.searchsorted(timed, frame))
            if pos < timed.size and timed[pos] == frame and pos != self.slider.value():
                self.slider.blockSignals(True)
                self.slider.setValue(pos)
                self.slider.blockSignals(False)
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(frame)
        self.frame_box.blockSignals(False)
        t = self.review.frame_time_s(frame)
        origin = self._exposure_origin()
        if t is None:
            self.time_label.setText("no clock row: not analysed")
        else:
            exp = "" if origin is None else f", exposure {t - origin:.1f} s"
            gap = self.review.gap_before(frame)
            after = (
                ""
                if gap is None
                else f"  ({gap.duration_ns / 1e9:.2f} s after the previous frame: {gap.label})"
            )
            self.time_label.setText(f"t = {t:.3f} s{exp}{after}")
        self._draw_image()

    def _cursor_changed(self, run_s: float) -> None:
        origin = self._exposure_origin()
        self.time_cursor.set(None if origin is None else run_s - origin)

    def _cursor_dragged(self, exposure_s: float) -> None:
        origin = self._exposure_origin()
        if origin is not None:
            self.review.set_time(exposure_s + origin)

    def _exposure_origin(self) -> float | None:
        result = self.model.result
        if result is None:
            return None
        value = result.summary.get("exposure_origin_run_s")
        return float(value) if value is not None else None

    # Image and layers

    def current_mode(self) -> str:
        """The display mode's key."""
        return str(self.mode.currentData())

    def showEvent(self, event: object) -> None:
        """Draw the frame in view when the tab is shown."""
        super().showEvent(event)  # type: ignore[arg-type]
        self._draw_image()

    def _draw_image(self) -> None:
        if not self.isVisible():
            return
        if self.current_mode() == "filter":
            self._draw_map()
            return
        if self.current_mode() in CAVITY_MODES:
            self._draw_cavity()
            return
        shown = self.model.image(self.current_mode())
        if shown is None:
            why = (
                "no frame loaded"
                if self.review.counts() is None
                else "the result has no emissivity or background for this frame"
            )
            self.image.clear(f"{self.mode.currentText()}: {why}")
            self.cavity_legend.setVisible(False)
            return
        self.image.set_image(shown.values, unit=shown.unit, title=shown.title)
        self._draw_layers()

    def _draw_layers(self, *_: object, roi: EllipseRoi | None = None) -> None:
        self._draw_cavity_circles()
        mode = self.current_mode()
        if mode in CAVITY_MODES:
            self._show_legend()
            self._draw_cavity_overlay(roi=roi)
            return
        if mode != "filter":
            self.image.set_marks([])
            # Grey under the Filter layer, so its colours read; the usual scale otherwise.
            self.image.set_scale("grey" if self._filter_shown() else None)
        self._show_legend()
        wanted = [k for k, box in self.layer_boxes.items() if box.isChecked()]
        pixel_layers = [k for k in wanted if k != "cavity"]
        if not pixel_layers or mode in OVERVIEW_MODES:
            self.image.set_overlay(None)
            return
        masks = self.model.masks(roi)
        if not masks:
            self.image.set_overlay(None)
            return
        shape = next(iter(masks.values())).shape
        rgba = np.zeros((*shape, 4), dtype=np.uint8)
        if "region" in pixel_layers and "region" in masks:
            rgba[masks["region"]] = LAYER_COLOURS["region"]
        if "filter" in pixel_layers:
            self._paint_filter(rgba)
        if "saturated" in pixel_layers and "saturated" in masks:
            rgba[masks["saturated"]] = LAYER_COLOURS["saturated"]
        self.image.set_overlay(rgba)

    def _frame_shape(self) -> tuple[int, int] | None:
        counts = self.review.counts()
        if counts is not None:
            return (int(counts.shape[0]), int(counts.shape[1]))
        src = self.review.session.ir
        if src is not None:
            h, w = src.shape
            return (int(h), int(w))
        return None

    def _draw_cavity_circles(self) -> None:
        circles = self.cavity_model.circles() if self.layer_boxes["cavity"].isChecked() else []
        if not circles or self.image.frame is None:
            self.image.set_circles([])
            self.cavity_legend.setVisible(False)
            return
        coloured = [
            (name, cx, cy, r, colours.series(CIRCLE_COLOURS[i % len(CIRCLE_COLOURS)]))
            for i, (name, cx, cy, r) in enumerate(circles)
        ]
        self.image.set_circles(coloured)
        parts = [
            f"<span style='white-space:nowrap'><span style='color:{c}'>●</span> {name}</span>"
            for name, _, _, _, c in coloured
        ]
        self.cavity_legend.setText(" &nbsp; ".join(parts))
        self.cavity_legend.setVisible(True)

    def _draw_cavity_overlay(self, roi: EllipseRoi | None = None) -> None:
        frame = self.image.frame
        if frame is None:
            self.image.set_overlay(None)
            return
        shape = (int(frame.shape[0]), int(frame.shape[1]))
        rgba = np.zeros((*shape, 4), dtype=np.uint8)
        any_layer = False
        excluded = self.cavity_model.excluded_mask(shape)
        if excluded is not None and excluded.any():
            rgba[excluded] = OUTSIDE_CAVITY_MASK
            any_layer = True
        if self.layer_boxes["region"].isChecked():
            masks = self.model.masks(roi)
            if "region" in masks and masks["region"].shape == shape:
                rgba[masks["region"]] = LAYER_COLOURS["region"]
                any_layer = True
        self.image.set_overlay(rgba if any_layer else None)

    def _draw_cavity(self) -> None:
        kind = self.current_mode().removeprefix("cavity_")
        shape = self._frame_shape()
        values = self.cavity_model.full_image(kind, shape)
        self.image.set_marks([])
        if values is None:
            self.image.clear("Cavity: no fit image")
            self.cavity_legend.setVisible(False)
            self._show_legend()
            return
        label = dict(CAVITY_IMAGES)[kind]
        if kind == "residual":
            self.image.set_scale("bipolar")
            finite = values[np.isfinite(values)]
            span = max(float(np.percentile(np.abs(finite), 99.5)), 1e-6) if finite.size else 1.0
            self.image.set_image(
                values, unit="counts (residual)", title=label, axis="Residual (counts)"
            )
            self.image.set_levels(-span, span)
        else:
            self.image.set_scale(None)
            self.image.set_image(values, unit="counts (cavity)", title=label, axis="Counts")
        self._draw_layers()

    def _mode_changed(self) -> None:
        mode = self.current_mode()
        if (
            mode in CAVITY_MODES
            and self._last_mode not in CAVITY_MODES
            and self.layer_boxes["cavity"].isEnabled()
        ):
            self.layer_boxes["cavity"].blockSignals(True)
            self.layer_boxes["cavity"].setChecked(True)
            self.layer_boxes["cavity"].blockSignals(False)
        self._last_mode = mode
        self._draw_image()

    def show_cavity_image(self, mode: str) -> None:
        """Show one of the cavity fit's images on the main IR view."""
        self._update_modes()
        if self._unavailable(mode) is not None:
            return
        index = self.mode.findData(mode)
        if self.mode.currentIndex() == index:
            self._draw_image()
        else:
            self.mode.setCurrentIndex(index)

    def zoom_to_cavity(self) -> None:
        """Zoom the main IR view to the cavity fit's window."""
        win = self.cavity_model.window()
        if win is not None:
            self.image.zoom_to(*win)

    def _cavity_changed(self) -> None:
        self._update_modes()
        self._draw_image()

    # The filter

    def _up(self, native: NDArray[np.generic], shape: tuple[int, ...]) -> NDArray[np.generic]:
        """A native-pixel image on the displayed frame (each native pixel is 2 × 2)."""
        up = np.repeat(np.repeat(native, 2, axis=0), 2, axis=1)
        out = (
            np.zeros(shape[:2], dtype=up.dtype) if up.dtype == bool else np.full(shape[:2], np.nan)
        )
        out[: up.shape[0], : up.shape[1]] = up[: shape[0], : shape[1]]
        return out

    def _filter_shown(self) -> bool:
        """The Filter layer is on and has something to show."""
        fm = self.filter_model
        spec = fm.spec
        return (
            self.layer_boxes["filter"].isChecked()
            and spec is not None
            and bool(spec.steps)
            and fm.can_preview
            and self.current_mode() not in (*OVERVIEW_MODES, *CAVITY_MODES)
        )

    def _paint_outline(self, rgba: NDArray[np.uint8], mask: NDArray[np.bool_]) -> None:
        dark, light = style.outline(mask)
        rgba[dark] = style.OUTLINE_DARK
        rgba[light] = style.OUTLINE_LIGHT

    def _paint_filter(self, rgba: NDArray[np.uint8]) -> None:
        """What each step removed (tests in their colour, trimming dimmed) and the kept
        region's outline; on a step's map, only the outline of what that step removed."""
        fm = self.filter_model
        spec = fm.spec
        if spec is None or not spec.steps or not fm.can_preview:
            return
        if self.current_mode() == "filter":
            found = fm.step_maps(self._map_step) if self._map_step else None
            if found is not None:
                self._paint_outline(rgba, self._up(found[1], rgba.shape).astype(bool))
            return
        for step in spec.steps:
            found = fm.step_maps(step.id)
            if found is not None:
                rgba[self._up(found[1], rgba.shape).astype(bool)] = style.rgba(step.kind)
        region = fm.region()
        if region is not None and region.any():
            self._paint_outline(rgba, self._up(region, rgba.shape).astype(bool))

    def _show_legend(self) -> None:
        """The legend under the image: the Filter layer's colours, or a step map's scale."""
        if self.current_mode() == "filter" and self._map_step is not None:
            self.legend.show_map(self._map_step)
            self.legend.setVisible(True)
        elif self._filter_shown():
            self.legend.show_layer()
            self.legend.setVisible(True)
        else:
            self.legend.setVisible(False)

    def show_map(self, step_id: str) -> None:
        """Show what one step of the filter measured, on the image."""
        self._map_step = step_id
        self._update_modes()
        index = self.mode.findData("filter")
        if self.mode.currentIndex() == index:
            self._draw_image()
        else:
            self.mode.setCurrentIndex(index)

    def _draw_map(self) -> None:
        fm = self.filter_model
        spec = fm.spec
        found = fm.step_maps(self._map_step) if self._map_step else None
        counts = self.review.counts()
        self.image.set_marks([])
        if spec is None or found is None or found[0] is None or counts is None:
            self.image.clear("Filter step map: this step has no map (choose Show map on another)")
            self.cavity_legend.setVisible(False)
            self._show_legend()
            return
        if not np.isfinite(found[0]).any():
            self.image.clear("Filter step map: this step had no pixels left to judge")
            self.cavity_legend.setVisible(False)
            self._show_legend()
            return
        step = spec.step(str(self._map_step))
        kind = STEPS[step.kind]
        unit = style.MAP_UNITS.get(step.kind, "")
        values = self._up(found[0], counts.shape)
        self.image.set_scale(style.colour_map(step.kind))
        self.image.set_image(
            values,
            unit=unit,
            title=f"Filter, {kind.label}: {style.MAP_WHAT.get(step.kind, '')} ({unit})",
        )
        finite = values[np.isfinite(values)]
        marks = _limits(step.kind, step.settings)
        if step.kind in style.SIGNED_MAPS and finite.size:
            reach = max(float(np.percentile(np.abs(finite), 99)), *[abs(v) for v, _ in marks], 1.0)
            self.image.set_levels(-1.2 * reach, 1.2 * reach)
        self.image.set_marks(marks)
        self._draw_layers()

    def _filter_changed(self) -> None:
        self._update_modes()
        if self.current_mode() == "filter":
            self._draw_image()
        else:
            self._draw_layers()
        self._draw_preview()

    def _draw_preview(self) -> None:
        """The back-face temperature over the previewed region, dashed, when it differs."""
        plot = self.temperature.getPlotItem()
        if self.preview_curve in plot.items:
            plot.removeItem(self.preview_curve)
        fm = self.filter_model
        if not fm.can_preview or not self.review.changes.settings:
            return
        if not any(p.startswith("ir.filter.") for p in self.review.changes.settings):
            return
        found = fm.preview_temperature()
        if found is None:
            return
        t, temp = found
        origin = self._exposure_origin()
        keep = t >= 0 if origin is not None else np.ones(t.shape, bool)
        self.preview_curve.setData(t[keep], TEMPERATURE.show(temp[keep]))
        plot.addItem(self.preview_curve)

    def _roi_changed(self, roi: EllipseRoi | None) -> None:
        if self.review.ir_ready:
            self.image.set_roi(roi)
        self._draw_layers()
        self._update_region()

    def _update_region(self) -> None:
        r = self.review
        roi = r.roi
        source = r.roi_source
        if roi is None:
            text = f"Region: {r.region_state()}."
        else:
            text = (
                f"Region ({r.region_state()}): centre ({roi.cx:.1f}, {roi.cy:.1f}) px, "
                f"axes {roi.a:.1f} × {roi.b:.1f} px, {_angle(roi.theta_rad)}°."
            )
        self.region_label.setText(text)
        self.region_hint.setVisible(roi is not None)  # how to change it, when there is one
        self.detect_button.setEnabled(source in ("edited", "saved"))
        self.draw_button.setEnabled(r.ir_ready and roi is None)

    def _pointed(self, col: int, row: int) -> None:
        text = self.image.readout.text()
        if self._filter_shown() or self.current_mode() == "filter":
            why = self.filter_model.explain(row // 2, col // 2)
            if why is not None:
                text = f"{text}  |  {why}"
        if self.current_mode() == "object":
            shares = self.model.signal_shares(col, row)
            if shares is not None:
                parts = ", ".join(f"{k} {100 * v:.1f} %" for k, v in shares.items())
                text = f"{text}  |  signal: {parts}"
        self.image.readout.setText(text)

    # Actions

    def auto_detect(self) -> None:
        """Go back to the detected region (shown now when the overview exists)."""
        self.review.use_detected_roi(self.model.detect_region())

    # Result

    def _show_units(self) -> None:
        unit = TEMPERATURE.symbol
        self.temperature.getPlotItem().setLabel("left", f"Back-face temperature ({unit})")
        self.budget.getPlotItem().setLabel("left", f"Uncertainty, 1 σ ({unit})")
        self.curve.getPlotItem().setLabel("bottom", f"Temperature ({unit})")

    def _result_changed(self) -> None:
        self._show_units()
        self._update_region()
        if self.review.cursor_s is not None:
            self._cursor_changed(self.review.cursor_s)  # the exposure origin may have moved
        for w in (self.temperature, self.signal, self.budget, self.curve):
            plot = w.getPlotItem()
            for item in list(plot.listDataItems()):
                plot.removeItem(item)
            for item in list(plot.items):
                if isinstance(item, (pg.FillBetweenItem, pg.LinearRegionItem)):
                    plot.removeItem(item)
        red = colours.series(colours.RED)
        series = self.model.temperature_series()
        if series is not None:
            t = series["time_s"]
            temp, sigma = TEMPERATURE.show(series["t_back_k"]), series["sigma"]
            upper = pg.PlotDataItem(t, temp + sigma, pen=None, connect="finite")
            lower = pg.PlotDataItem(t, temp - sigma, pen=None, connect="finite")
            if np.isfinite(sigma).any():
                self.temperature.addItem(
                    pg.FillBetweenItem(upper, lower, brush=pg.mkBrush(red + "40"))
                )
            self.temperature.plot(
                t, temp, pen=pg.mkPen(red, width=2), connect="finite", name=TEMPERATURE_NAME
            )
            self.signal.plot(
                t,
                series["mean_roi"],
                pen=pg.mkPen(colours.series(colours.BLUE)),
                connect="finite",
                name="region mean",
            )
        budget = self.model.budget()
        if budget is not None:
            t = budget["time_s"]
            base = np.zeros_like(t)
            for key, slot in BUDGET_COLOURS.items():
                colour = colours.series(slot)
                values = np.nan_to_num(budget[key] ** 2)
                top = base + values
                lo = pg.PlotDataItem(t, np.sqrt(base), pen=None)
                hi = pg.PlotDataItem(
                    t, np.sqrt(top), pen=pg.mkPen(colour), name=BUDGET_LABELS[key][0]
                )
                self.budget.addItem(lo)
                self.budget.addItem(hi)
                self.budget.addItem(pg.FillBetweenItem(lo, hi, brush=pg.mkBrush(colour + "60")))
                base = top
            self.budget.plot(
                t, budget["total"], pen=pg.mkPen(colours.ink(), width=1.5), name="Total"
            )
        curve = self.model.emissivity()
        if curve is not None:
            t_k, eps, span = curve
            t_k = TEMPERATURE.show(t_k)
            if span is not None:
                span = (TEMPERATURE.show_one(span[0]), TEMPERATURE.show_one(span[1]))
                region = pg.LinearRegionItem(
                    values=span, movable=False, brush=pg.mkBrush(red + "30")
                )
                self.curve.addItem(region)
            green = colours.series(colours.GREEN)
            self.curve.plot(
                t_k, eps, pen=pg.mkPen(green, width=2), symbol="o", symbolSize=3, symbolBrush=green
            )
        self._update_modes()
        self._draw_image()

    def nudge_region(self, dx: float, dy: float) -> None:
        """Move the region by whole pixels from the keyboard, as a drag would."""
        roi = self.review.roi
        if roi is None or not self.review.ir_ready:
            return
        self.review.edit_roi(roi.model_copy(update={"cx": roi.cx + dx, "cy": roi.cy + dy}))

    def _plot_clicked(self, widget: pg.PlotWidget, event: Any) -> None:
        if event.double():
            self.enlarge_plot(widget)

    def enlarge_plot(self, widget: pg.PlotWidget) -> None:
        """Give one plot the whole column, or show all four again when one is enlarged."""
        alone = all(pane.isHidden() for w, pane in self.plot_panes if w is not widget)
        for w, pane in self.plot_panes:
            pane.setVisible(alone or w is widget)

    def _update_modes(self) -> None:
        """Grey out the display modes the open run cannot show, with the reason as tooltip.

        When the mode in view is one of them, the view goes back to raw counts.
        """
        items = self.mode.model()
        assert isinstance(items, QStandardItemModel)
        for i in range(self.mode.count()):
            reason = self._unavailable(str(self.mode.itemData(i)))
            item = items.item(i)
            item.setEnabled(reason is None)
            item.setToolTip(reason or MODE_HELP.get(str(self.mode.itemData(i)), ""))
        if self._unavailable(self.current_mode()) is not None:
            self.mode.blockSignals(True)  # the caller draws the image
            self.mode.setCurrentIndex(self.mode.findData("counts"))
            self.mode.blockSignals(False)
            self._last_mode = "counts"
        cavity_box = self.layer_boxes["cavity"]
        has_circles = bool(self.cavity_model.circles())
        cavity_box.setEnabled(has_circles)
        cavity_box.setToolTip(
            "Overlay the cavity fit's circles on the IR image."
            if has_circles
            else (self.cavity_model.message() or "No cavity fit circles available.")
        )
        if not has_circles and cavity_box.isChecked():
            cavity_box.blockSignals(True)
            cavity_box.setChecked(False)
            cavity_box.blockSignals(False)

    def _unavailable(self, mode: str) -> str | None:
        if mode in CAVITY_MODES:
            return self.cavity_model.image_unavailable(mode.removeprefix("cavity_"))
        if mode != "filter":
            return self.model.unavailable(mode)
        if not self.filter_model.can_preview:
            return "Process the run first: the filter's maps need its pixel temperatures."
        if self._map_step is None or self.filter_model.step_maps(self._map_step) is None:
            return "Choose Show map on a step of the filter (the Filter tab)."
        return None


def _limits(kind: str, s: Any) -> list[tuple[float, str]]:
    """A step's limits on its map's scale, labelled with their value."""
    if kind == "heater_off_loss":
        return [(-float(s.loss_w_m2), f"−{s.loss_w_m2:g}")]
    if kind == "ring_deviation":
        return [(-float(s.below_k), f"−{s.below_k:g} K"), (float(s.above_k), f"+{s.above_k:g} K")]
    if kind == "edge_trim":
        return [(float(s.edge_mm), f"{s.edge_mm:g} mm")]
    return []


__all__ = ["IrWorkspace"]
