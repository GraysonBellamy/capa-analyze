"""The IR frame: raw counts, a colour scale control and the region.

Counts are shown as recorded, uncalibrated. Row 0 is at the top. By default
the colour scale is fitted to each frame; with "Keep colour scale" ticked it
stays where the user put it while frames change, and "Fit colour scale" refits it to
the frame in view.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.gui import colours
from capa_analyze.gui.widgets.roi_items import EllipseRoiItem

pg.setConfigOptions(imageAxisOrder="row-major")

TITLE = "IR frame: raw counts (uncalibrated)"
DEFAULT_SCALE = "inferno"
"""The colour scale of an image unless one is asked for."""


def prompt(unit: str) -> str:
    """What to do to read the image, in the unit shown."""
    if unit == "counts (residual)":
        return "Point at the image to read a pixel's residual (counts)."
    if unit == "counts (cavity)":
        return "Point at the image to read a pixel's counts."
    if unit.startswith("counts"):
        return "Point at the image to read a pixel's raw counts."
    if unit.startswith("K"):
        return f"Point at the image to read a pixel's temperature ({unit})."
    if unit == "frame":
        return "Point at the image to read the frame at which a pixel was hottest."
    return f"Point at the image to read a pixel's value ({unit})."


class IrImageView(QWidget):
    """Image of one frame, its histogram and colour scale, and the region item.

    Signals:
        roiEdited: The user finished moving a handle; carries the new region.
        roiMoving: The region is being dragged; carries the region in view.
    """

    roiEdited = Signal(object)
    roiMoving = Signal(object)
    pointed = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = QLabel(TITLE)
        self.readout = QLabel(prompt("counts (raw, uncalibrated)"))
        self.fit_button = QPushButton("Fit colour scale")
        self.fit_button.setToolTip("Fit the colour scale to the frame in view")
        self.keep_levels = QCheckBox("Keep colour scale")
        self.keep_levels.setToolTip(
            "Keep the colour scale while scrubbing, so frames can be compared by colour"
        )
        self.graphics = pg.GraphicsLayoutWidget()
        self.view = self.graphics.addViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.view.addItem(self.image)
        self.overlay = pg.ImageItem(axisOrder="row-major")
        self.overlay.setZValue(5)
        self.view.addItem(self.overlay)
        self._unit = "counts (raw, uncalibrated)"
        self.histogram = pg.HistogramLUTItem(image=self.image)
        self.histogram.axis.enableAutoSIPrefix(False)  # the values as they are, no "(x0.001)"
        self.histogram.gradient.loadPreset(DEFAULT_SCALE)
        self._scale: object = DEFAULT_SCALE
        self._marks: list[pg.InfiniteLine] = []
        self._circles: list[pg.PlotCurveItem] = []
        self.histogram.axis.setLabel("Counts (raw)")
        self.graphics.addItem(self.histogram)
        self.roi_item: EllipseRoiItem | None = None
        self._frame: NDArray[np.uint16] | None = None
        self._levels_set = False

        top = QHBoxLayout()
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(self.keep_levels)
        top.addWidget(self.fit_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.graphics, 1)
        layout.addWidget(self.readout)

        self.fit_button.clicked.connect(self.fit_levels)
        self.graphics.scene().sigMouseMoved.connect(self._mouse_moved)

    @property
    def frame(self) -> NDArray[np.uint16] | None:
        """The counts in view."""
        return self._frame

    def set_frame(self, counts: NDArray[np.uint16]) -> None:
        """Show a frame of raw counts; fit the colour scale unless it is kept."""
        self.set_image(counts, unit="counts (raw, uncalibrated)", title=TITLE, axis="Counts (raw)")

    def set_image(
        self, values: NDArray[np.generic], *, unit: str, title: str, axis: str | None = None
    ) -> None:
        """Show any image (counts, temperature, a statistic) with its unit."""
        first = not self._levels_set
        changed = unit != self._unit
        self._frame = values  # type: ignore[assignment]
        if unit != self._unit or not self._levels_set:
            self.readout.setText(prompt(unit))
        self._unit = unit
        self.title.setText(title)
        self.histogram.axis.setLabel(axis or unit)
        self.image.setImage(values, autoLevels=False)
        if changed:
            self._levels_set = False
        if first or changed or not self.keep_levels.isChecked():
            self.fit_levels()
        if first:
            self.view.autoRange(padding=0.02)
        self._levels_set = True

    def clear(self, title: str) -> None:
        """Show no image, with a title that says why."""
        self._frame = None
        self.title.setText(title)
        self.image.clear()
        self.overlay.clear()
        self.set_circles([])
        self.readout.setText("")

    def set_scale(self, scale: str | pg.ColorMap | None) -> None:
        """Use a colour scale: a pyqtgraph preset's name, a colour map, or None for
        the default."""
        scale = DEFAULT_SCALE if scale is None else scale
        same_name = isinstance(scale, str) and isinstance(self._scale, str)
        if scale is self._scale or (same_name and scale == self._scale):
            return
        if isinstance(scale, str):
            self.histogram.gradient.loadPreset(scale)
        else:
            self.histogram.gradient.setColorMap(scale)
        self._scale = scale

    def set_levels(self, lo: float, hi: float) -> None:
        """Set the colour scale's limits."""
        self.image.setLevels((float(lo), float(hi)))
        self.histogram.setLevels(float(lo), float(hi))

    def set_marks(self, marks: list[tuple[float, str]]) -> None:
        """Mark values on the colour scale (a filter step's limits), or none."""
        for line in self._marks:
            self.histogram.vb.removeItem(line)
        self._marks = []
        fill = colours.surface()
        fill.setAlpha(220)
        for value, text in marks:
            line = pg.InfiniteLine(
                pos=float(value),
                angle=0,
                pen=pg.mkPen(colours.ink(), width=2, style=Qt.PenStyle.DashLine),
                label=text,
                labelOpts={"position": 0.3, "color": colours.ink(), "fill": fill},
            )
            self.histogram.vb.addItem(line)
            self._marks.append(line)

    def set_overlay(self, rgba: NDArray[np.uint8] | None) -> None:
        """Show a colour overlay (``(h, w, 4)``), or clear it."""
        if rgba is None:
            self.overlay.clear()
        else:
            self.overlay.setImage(rgba, autoLevels=False, levels=(0, 255))

    def set_circles(self, circles: list[tuple[str, float, float, float, str]]) -> None:
        """Show named circles on the image: ``(label, cx, cy, r_px, colour)``."""
        for item in self._circles:
            self.view.removeItem(item)
        self._circles = []
        if not circles:
            return
        theta = np.linspace(0.0, 2.0 * np.pi, 361)
        for name, cx, cy, r, colour in circles:
            # Pixel centres sit at integer positions plus a half in the image item.
            item = pg.PlotCurveItem(
                cx + 0.5 + r * np.cos(theta),
                cy + 0.5 + r * np.sin(theta),
                pen=pg.mkPen(colour, width=1.4),
                name=name,
            )
            item.setToolTip(name)
            item.setZValue(10)
            self.view.addItem(item)
            self._circles.append(item)

    def zoom_to(self, x0: float, y0: float, width: float, height: float) -> None:
        """Zoom the view to a rectangle in pixel coordinates."""
        self.view.setRange(xRange=(x0, x0 + width), yRange=(y0, y0 + height), padding=0.04)

    def reset_zoom(self) -> None:
        """Fit the whole image in the view."""
        self.view.autoRange(padding=0.02)

    def fit_levels(self) -> None:
        """Fit the colour scale to the frame in view (0.1 and 99.9 percentiles)."""
        if self._frame is None:
            return
        finite = np.asarray(self._frame, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        lo, hi = np.percentile(finite, [0.1, 99.9])
        self.image.setLevels((float(lo), float(max(hi, lo + 1))))
        self.histogram.setLevels(float(lo), float(max(hi, lo + 1)))

    def levels(self) -> tuple[float, float]:
        """The colour scale limits."""
        lo, hi = self.image.getLevels()
        return float(lo), float(hi)

    def set_roi(self, roi: EllipseRoi | None) -> None:
        """Show a region (or none)."""
        if roi is None:
            if self.roi_item is not None:
                self.view.removeItem(self.roi_item)
                self.roi_item = None
            return
        if self.roi_item is None:
            self.roi_item = EllipseRoiItem(roi)
            self.roi_item.sigRegionChangeFinished.connect(self._roi_finished)
            self.roi_item.sigRegionChanged.connect(self._roi_moving)
            self.view.addItem(self.roi_item)
        elif self.roi_item.region() != roi:
            self.roi_item.set_region(roi)

    def _roi_finished(self) -> None:
        if self.roi_item is not None:
            self.roiEdited.emit(self.roi_item.region())

    def _roi_moving(self) -> None:
        if self.roi_item is not None:
            self.roiMoving.emit(self.roi_item.region())

    def _mouse_moved(self, pos: QPointF) -> None:
        if self._frame is None:
            return
        point = self.view.mapSceneToView(pos)
        col, row = int(np.floor(point.x())), int(np.floor(point.y()))
        height, width = self._frame.shape
        if 0 <= row < height and 0 <= col < width:
            value = self._frame[row, col]
            if np.issubdtype(np.asarray(value).dtype, np.integer):
                self.readout.setText(f"column {col}, row {row}: {int(value)} {self._unit}")
            elif np.isfinite(float(value)):
                self.readout.setText(f"column {col}, row {row}: {float(value):.2f} {self._unit}")
            else:
                self.readout.setText(f"column {col}, row {row}: –")
            self.pointed.emit(col, row)
        else:
            self.readout.setText(prompt(self._unit))
