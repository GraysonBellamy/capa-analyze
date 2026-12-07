"""The IR workspace's Cavity page: summary and controls to show the fit image on
the main IR view, the surfaces' temperatures and T_surr through the run, the
residual against the opening's radius, and the checks."""

from __future__ import annotations

from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.gui import colours, links
from capa_analyze.gui.units import TEMPERATURE
from capa_analyze.gui.viewmodels.cavity import CavityModel
from capa_analyze.gui.widgets.plot_pane import style_plot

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

VIEW_BUTTONS = (
    ("fit", "Fit image", "Show the fit stretch's mean counts on the IR view"),
    ("model", "Model", "Show the fitted cavity image model on the IR view"),
    ("residual", "Residual", "Show fit image minus model on the IR view"),
)
"""Buttons that show a cavity fit image on the main IR view."""


class CavityPanel(QWidget):
    """The Cavity page of the IR workspace.

    Args:
        model: Its view-model.

    Signals:
        showImage: Show a cavity image mode (``cavity_fit``, ``cavity_model`` or
            ``cavity_residual``) on the main IR view.
        zoomCavity: Zoom the main IR view to the cavity fit's window.
    """

    showImage = Signal(str)
    zoomCavity = Signal()

    def __init__(self, model: CavityModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)

        self.view_buttons: dict[str, QPushButton] = {}
        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("IR view:"))
        for kind, label, tip in VIEW_BUTTONS:
            button = QPushButton(label)
            button.setToolTip(tip)
            button.clicked.connect(lambda _=False, k=kind: self.showImage.emit(f"cavity_{k}"))
            self.view_buttons[kind] = button
            view_row.addWidget(button)
        self.zoom_button = QPushButton("Zoom")
        self.zoom_button.setToolTip("Zoom the main IR view to the cavity fit's window")
        self.zoom_button.clicked.connect(self.zoomCavity.emit)
        view_row.addWidget(self.zoom_button)
        view_row.addStretch(1)
        self.nomenclature_button = QPushButton("Nomenclature")
        self.nomenclature_button.setToolTip(
            "Standardized rig part names and cross-section drawings; opens in your browser"
        )
        self.nomenclature_button.clicked.connect(lambda: links.open_link(links.nomenclature()))
        view_row.addWidget(self.nomenclature_button)

        self.bands = pg.PlotWidget()
        style_plot(self.bands.getPlotItem(), "Radiosity temperature (K)", "Exposure time (s)")
        self.bands.getPlotItem().addLegend(offset=(5, 5), labelTextSize="7.5pt", verSpacing=-5)
        self.tsurr = pg.PlotWidget()
        style_plot(self.tsurr.getPlotItem(), "T_surr (K)", "Exposure time (s)")
        self.tsurr.getPlotItem().addLegend(offset=(5, 5), labelTextSize="8pt")
        self.tsurr.setXLink(self.bands)
        self.scan = pg.PlotWidget()
        style_plot(
            self.scan.getPlotItem(), "Residual rms (counts)", "Insulation bore top edge r0 (px)"
        )
        self.checks = QTableWidget(0, 4)
        self.checks.setHorizontalHeaderLabels(["Check", "Value", "Limit", "Outcome"])
        self.checks.verticalHeader().setVisible(False)
        self.checks.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        self.panes = QSplitter(Qt.Orientation.Vertical)
        self.panes.setObjectName("ir_cavity_panes")
        for widget, stretch in (
            (self.bands, 3),
            (self.tsurr, 2),
            (self.scan, 2),
            (self.checks, 2),
        ):
            self.panes.addWidget(widget)
            self.panes.setStretchFactor(self.panes.indexOf(widget), stretch)
        self.panes.setSizes([240, 150, 140, 170])

        self._has_tsurr = False
        self.plot_panes: list[pg.PlotWidget] = [self.bands, self.tsurr, self.scan]
        for widget in self.plot_panes:
            widget.setToolTip("Double-click to enlarge this plot; again to see all panes")
            widget.scene().sigMouseClicked.connect(
                lambda event, w=widget: self._plot_clicked(w, event)
            )

        self.body = QWidget()
        body_layout = QVBoxLayout(self.body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.addWidget(self.summary)
        body_layout.addLayout(view_row)
        body_layout.addWidget(self.panes, 1)

        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(self.body, 1)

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
        has_window = self.model.window() is not None
        self.zoom_button.setEnabled(has_window)
        for kind, button in self.view_buttons.items():
            reason = self.model.image_unavailable(kind)
            button.setEnabled(reason is None)
            button.setToolTip(
                reason if reason is not None else dict((k, tip) for k, _, tip in VIEW_BUTTONS)[kind]
            )
        self._draw_bands()
        self._draw_tsurr()
        self._draw_scan()
        self._fill_checks()
        self._restore_panes()

    def _plot_clicked(self, widget: pg.PlotWidget, event: Any) -> None:
        if event.double():
            self.enlarge_plot(widget)

    def _visible_panes(self) -> list[QWidget]:
        panes: list[QWidget] = [self.bands, self.scan, self.checks]
        if self._has_tsurr:
            panes.insert(1, self.tsurr)
        return panes

    def _restore_panes(self) -> None:
        self.bands.setVisible(True)
        self.tsurr.setVisible(self._has_tsurr)
        self.scan.setVisible(True)
        self.checks.setVisible(True)

    def enlarge_plot(self, widget: pg.PlotWidget) -> None:
        """Give one plot the whole column, or show all panes again when one is enlarged."""
        panes = self._visible_panes()
        alone = all(pane.isHidden() for pane in panes if pane is not widget)
        for pane in panes:
            pane.setVisible(alone or pane is widget)
        if not self._has_tsurr:
            self.tsurr.setVisible(False)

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
        self._has_tsurr = data is not None
        self.tsurr.setVisible(self._has_tsurr)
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


__all__ = ["VIEW_BUTTONS", "CavityPanel"]
