"""The IR workspace's Cavity page: the fit image with the fitted circles, the
surfaces' temperatures through the run, the residual against the opening's
radius, and the checks."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.gui import colours
from capa_analyze.gui.units import TEMPERATURE
from capa_analyze.gui.viewmodels.cavity import IMAGES, CavityModel
from capa_analyze.gui.widgets.image_view import IrImageView
from capa_analyze.gui.widgets.plot_pane import style_plot

CIRCLE_COLOURS = (
    colours.GREEN,
    colours.AQUA,
    colours.BLUE,
    colours.VIOLET,
    colours.ORANGE,
    colours.MAGENTA,
)
BAND_COLOURS = (
    colours.RED,
    colours.RED,
    colours.RED,
    colours.ORANGE,
    colours.ORANGE,
    colours.VIOLET,
    colours.VIOLET,
    colours.BLUE,
    colours.BLUE,
)
BACKGROUND_COLOURS = (colours.GREEN, colours.AQUA)
OUTSIDE_MASK = (128, 128, 128, 110)
"""Pixels the fit did not use: shaded grey."""


class CavityPanel(QWidget):
    """The Cavity page of the IR workspace.

    Args:
        model: Its view-model.
    """

    def __init__(self, model: CavityModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.show_box = QComboBox()
        for key, label in IMAGES:
            self.show_box.addItem(label, key)
        self.image = IrImageView()
        self.image.keep_levels.setVisible(False)
        self.bands = pg.PlotWidget()
        style_plot(self.bands.getPlotItem(), "Radiosity temperature (K)", "Exposure time (s)")
        self.bands.getPlotItem().addLegend(offset=(5, 5), labelTextSize="8pt")
        self.scan = pg.PlotWidget()
        style_plot(self.scan.getPlotItem(), "Residual rms (counts)", "Opening's radius r0 (px)")
        self.tsurr = pg.PlotWidget()
        style_plot(self.tsurr.getPlotItem(), "T_surr (K)", "Exposure time (s)")
        self.tsurr.getPlotItem().addLegend(offset=(5, 5), labelTextSize="8pt")
        self.checks = QTableWidget(0, 4)
        self.checks.setHorizontalHeaderLabels(["Check", "Value", "Limit", "Outcome"])
        self.checks.verticalHeader().setVisible(False)
        self.checks.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._circles: list[pg.PlotCurveItem] = []

        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show"))
        row.addWidget(self.show_box, 1)
        top_layout.addLayout(row)
        top_layout.addWidget(self.image, 1)
        top_layout.addWidget(self.summary)
        lower = QSplitter(Qt.Orientation.Horizontal)
        lower.addWidget(self.scan)
        lower.addWidget(self.tsurr)
        lower.addWidget(self.checks)
        lower.setStretchFactor(0, 1)
        lower.setStretchFactor(1, 1)
        lower.setStretchFactor(2, 2)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(top)
        split.addWidget(self.bands)
        split.addWidget(lower)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setStretchFactor(2, 1)
        self.body = split
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(split, 1)

        self.show_box.currentIndexChanged.connect(self._draw_image)
        model.changed.connect(self.refresh)
        TEMPERATURE.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Draw the page from the view-model."""
        why = self.model.message()
        self.message.setText(why or "")
        self.message.setVisible(why is not None)
        self.body.setVisible(why is None)
        if why is not None:
            return
        self.summary.setText(self.model.summary())
        self._draw_image()
        self._draw_bands()
        self._draw_scan()
        self._draw_tsurr()
        self._fill_checks()

    def _draw_image(self) -> None:
        kind = str(self.show_box.currentData())
        values = self.model.image(kind)
        for item in self._circles:
            self.image.view.removeItem(item)
        self._circles = []
        if values is None:
            self.image.clear("Cavity: no fit image")
            return
        label = dict(IMAGES)[kind]
        if kind == "residual":
            self.image.set_scale("bipolar")
            span = (
                float(np.nanpercentile(np.abs(values), 99.5)) if np.isfinite(values).any() else 1.0
            )
            self.image.set_image(np.nan_to_num(values), unit="counts", title=label)
            self.image.set_levels(-span, span)
        else:
            self.image.set_scale(None)
            self.image.set_image(values, unit="counts", title=label)
        mask = self.model.mask()
        if mask is not None:
            rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
            rgba[~mask] = OUTSIDE_MASK
            self.image.set_overlay(rgba)
        theta = np.linspace(0.0, 2.0 * np.pi, 361)
        for i, (name, cx, cy, r) in enumerate(self.model.circles()):
            colour = colours.series(CIRCLE_COLOURS[i % len(CIRCLE_COLOURS)])
            # Pixel centres are at integer positions plus a half in the image item.
            item = pg.PlotCurveItem(
                cx + 0.5 + r * np.cos(theta),
                cy + 0.5 + r * np.sin(theta),
                pen=pg.mkPen(colour, width=1.2),
                name=name,
            )
            item.setToolTip(name)
            item.setZValue(10)
            self.image.view.addItem(item)
            self._circles.append(item)

    def _draw_bands(self) -> None:
        plot = self.bands.getPlotItem()
        plot.clear()
        unit = TEMPERATURE.symbol
        plot.setLabel("left", f"Radiosity temperature ({unit})")
        for i, (label, t, values, width, dashed) in enumerate(self.model.bands()):
            colour = colours.series(BAND_COLOURS[i % len(BAND_COLOURS)])
            style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
            plot.plot(
                t,
                TEMPERATURE.show(values),
                pen=pg.mkPen(colour, width=width, style=style),
                connect="finite",
                name=label,
            )
        for i, (label, t, values) in enumerate(self.model.backgrounds()):
            colour = colours.series(BACKGROUND_COLOURS[i % len(BACKGROUND_COLOURS)])
            plot.plot(
                t,
                TEMPERATURE.show(values),
                pen=pg.mkPen(colour, width=2, style=Qt.PenStyle.DotLine),
                connect="finite",
                name=label,
            )

    def _draw_tsurr(self) -> None:
        """The back boundary's T_surr with its provisional range (coupon runs)."""
        plot = self.tsurr.getPlotItem()
        plot.clear()
        data = self.model.tsurr()
        self.tsurr.setVisible(data is not None)
        if data is None:
            return
        plot.setLabel("left", f"T_surr ({TEMPERATURE.symbol})")
        t = data["time_s"]
        low = pg.PlotDataItem(t, TEMPERATURE.show(data["low"]), connect="finite")
        high = pg.PlotDataItem(t, TEMPERATURE.show(data["high"]), connect="finite")
        band = pg.FillBetweenItem(low, high, brush=pg.mkBrush(colours.series(colours.BLUE) + "40"))
        plot.addItem(band)
        plot.plot(
            t,
            TEMPERATURE.show(data["t_surr"]),
            pen=pg.mkPen(colours.series(colours.BLUE), width=2),
            connect="finite",
            name="T_surr, the back face's region (range provisional)",
        )
        plot.plot(
            t,
            TEMPERATURE.show(data["bore_disc"]),
            pen=pg.mkPen(colours.series(colours.GREEN), width=1.5, style=Qt.PenStyle.DashLine),
            connect="finite",
            name="T_surr, the whole bore disc",
        )

    def _draw_scan(self) -> None:
        plot = self.scan.getPlotItem()
        plot.clear()
        scan = self.model.r0_scan()
        if scan is None:
            return
        r, rms, fitted, minimum = scan
        plot.plot(
            r, rms, pen=pg.mkPen(colours.series(colours.BLUE), width=1.5), symbol="o", symbolSize=5
        )
        plot.addItem(
            pg.InfiniteLine(
                fitted,
                angle=90,
                pen=pg.mkPen(colours.series(colours.RED), width=1.5),
                label="fitted",
                labelOpts={"position": 0.9},
            )
        )
        plot.addItem(
            pg.InfiniteLine(
                minimum,
                angle=90,
                pen=pg.mkPen(colours.series(colours.GREEN), width=1.5, style=Qt.PenStyle.DashLine),
                label="minimum",
                labelOpts={"position": 0.75},
            )
        )

    def _fill_checks(self) -> None:
        rows = self.model.checks()
        self.checks.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, text in enumerate((row.label, row.value, row.limit, row.outcome)):
                item = QTableWidgetItem(text)
                if j == 3 and not row.passed:
                    item.setForeground(pg.mkColor(colours.series(colours.RED)))
                self.checks.setItem(i, j, item)
        self.checks.resizeColumnsToContents()


__all__ = ["CavityPanel"]
