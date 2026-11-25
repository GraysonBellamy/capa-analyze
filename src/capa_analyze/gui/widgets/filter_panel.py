"""The IR workspace's filter panel: the run's filter, its steps and their numbers.

A dropdown chooses the filter; **Save as filter file…** keeps the numbers on
screen as a project filter and **Load filter file…** brings one in. Each step
is a box that switches it on or off, with a slider and a number per setting,
**Show map** (what the step measured, on the image) and how much of the
region it removes in the preview. The region can be judged at heater-off or
at a second of exposure. Every change joins the run's changes above the tabs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.messages import StatusLine
from capa_analyze.gui.viewmodels.filter import FilterModel
from capa_analyze.gui.widgets import filter_style as style
from capa_analyze.methods.filters import STEPS, settings_fields

SLIDER_STEPS = 1000


def swatch(kind: str | None, size: int = 14) -> QPixmap:
    """The legend mark of a step kind; None: the kept region's outline."""
    pix = QPixmap(size, size)
    pix.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pix)
    if kind is None:
        painter.setPen(QPen(QColor(*style.OUTLINE_DARK[:3]), 2))
        painter.setBrush(QColor(*style.OUTLINE_LIGHT[:3]))
        painter.drawRect(1, 1, size - 3, size - 3)
    elif style.is_test(kind):
        painter.setPen(QColor(0, 0, 0, 0))
        painter.setBrush(QColor(style.colour(kind)))
        painter.drawRect(0, 0, size, size)
    else:
        painter.setPen(QColor(0, 0, 0, 0))
        painter.setBrush(QColor(140, 140, 140))
        painter.drawRect(0, 0, size, size)
        painter.setBrush(QColor(*style.DIM))
        painter.drawRect(0, 0, size, size)
    painter.end()
    return pix


class FilterLegend(QWidget):
    """What the Filter layer's colours mean, with each step's share, under the image."""

    def __init__(self, model: FilterModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.chips = QWidget()
        self.grid = QGridLayout(self.chips)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 2, 0, 2)
        self.layout_.addWidget(self.title)
        self.layout_.addWidget(self.chips)
        self.layout_.addWidget(self.hint)

    def _clear(self) -> None:
        """A fresh grid of chips (a grid keeps the columns it once had)."""
        old = self.chips
        self.chips = QWidget()
        self.grid = QGridLayout(self.chips)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(2)
        self.layout_.replaceWidget(old, self.chips)
        old.hide()
        old.deleteLater()

    def _chip(self, index: int, kind: str | None, text: str, columns: int = 2) -> None:
        mark = QLabel()
        mark.setPixmap(swatch(kind))
        mark.setAlignment(Qt.AlignmentFlag.AlignTop)
        label = QLabel(text)
        label.setWordWrap(True)
        row, col = divmod(index, columns)
        self.grid.addWidget(mark, row, 2 * col)
        self.grid.addWidget(label, row, 2 * col + 1)
        for c in range(columns):
            self.grid.setColumnStretch(2 * c + 1, 1)

    def show_layer(self) -> None:
        """The Filter layer: kept, and each step's colour and share."""
        self._clear()
        m = self.model
        spec = m.spec
        if spec is None:
            return
        state = "preview of changes not applied yet" if m.pending else "as processed"
        region, circle = m.region(), m.circle()
        kept = 0.0
        if region is not None and circle is not None and circle.any():
            kept = float(region.sum()) / float(circle.sum())
        self.title.setText(
            f"<b>Filter: {spec.title}</b> ({state}). The image is in grey while the Filter "
            "layer is on."
        )
        shares, skipped = m.shares(), m.skipped()
        self._chip(0, None, f"Kept: {kept:.0%} of the region (outlined)")
        i = 1
        for n, step in enumerate(spec.steps, start=1):
            if not step.enabled:
                continue
            label = STEPS[step.kind].label
            why = skipped.get(step.id)
            share = f"skipped ({why})" if why else f"{shares.get(step.id, 0.0):.1%}"
            how = "" if style.is_test(step.kind) else " (dimmed)"
            self._chip(i, step.kind, f"{n}. {label}{how}: {share}")
            i += 1
        self.hint.setText("Point at a pixel to see why it is in or out.")

    def show_map(self, step_id: str) -> None:
        """A step's map: what the colours and the outline mean."""
        self._clear()
        spec = self.model.spec
        if spec is None:
            return
        try:
            step = spec.step(step_id)
        except Exception:
            return
        kind = step.kind
        unit = style.MAP_UNITS.get(kind, "")
        signed = kind in style.SIGNED_MAPS
        self.title.setText(
            f"<b>{STEPS[kind].label}</b>: {style.MAP_WHAT.get(kind, '')}, {unit}. "
            + ("Blue below zero, red above, grey near zero." if signed else "Darker is larger.")
        )
        self._chip(0, None, "Outlined: the pixels this step removes", columns=1)
        limits = _map_limits(kind, step.settings)
        self.hint.setText(
            (f"Its limits: {limits} (dashed on the colour scale). " if limits else "")
            + "Point at a pixel to read its value and why it is in or out. Choose another "
            "view in Show to leave the map."
        )


class _Number(QWidget):
    """A slider and a number box for one setting, kept in step."""

    committed = Signal(float)

    def __init__(self, meta: dict[str, Any], integer: bool, default: float) -> None:
        super().__init__()
        self.lo, self.hi = float(meta["min"]), float(meta["max"])
        self.integer = integer
        decimals = 0 if integer else 2
        if not integer:
            text = f"{default:.6g}"
            if "." in text:
                decimals = max(decimals, min(len(text.split(".")[1]), 4))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, SLIDER_STEPS)
        self.box = QDoubleSpinBox()
        self.box.setKeyboardTracking(False)
        self.box.setDecimals(decimals)
        self.box.setRange(self.lo, self.hi)  # the setting's limits, as on the slider
        if meta.get("unit"):
            self.box.setSuffix(f" {meta['unit']}")
        self.box.setToolTip(str(meta.get("help", "")))
        self.slider.setToolTip(str(meta.get("help", "")))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.slider, 1)
        row.addWidget(self.box)
        self.slider.valueChanged.connect(self._slid)
        self.slider.sliderReleased.connect(lambda: self.committed.emit(self.box.value()))
        self.box.valueChanged.connect(self._typed)

    def _to_slider(self, value: float) -> int:
        span = self.hi - self.lo or 1.0
        return round(min(max((value - self.lo) / span, 0.0), 1.0) * SLIDER_STEPS)

    def _slid(self, position: int) -> None:
        value = self.lo + (self.hi - self.lo) * position / SLIDER_STEPS
        if self.integer:
            value = round(value)
        self.box.blockSignals(True)
        self.box.setValue(value)
        self.box.blockSignals(False)
        if not self.slider.isSliderDown():
            self.committed.emit(self.box.value())

    def _typed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(self._to_slider(value))
        self.slider.blockSignals(False)
        self.committed.emit(value)

    def set(self, value: float) -> None:
        """Show a value without committing it.

        A saved value outside the setting's limits (from a filter file) is shown as
        it is: the box's range widens to hold it rather than clamping it.
        """
        value = float(value)
        self.box.setRange(min(self.lo, value), max(self.hi, value))
        self.box.blockSignals(True)
        self.slider.blockSignals(True)
        self.box.setValue(float(value))
        self.slider.setValue(self._to_slider(float(value)))
        self.box.blockSignals(False)
        self.slider.blockSignals(False)


class FilterPanel(QWidget):
    """The filter panel.

    Signals:
        showMap: Show a step's map on the image (carries the step id).
    """

    showMap = Signal(str)

    def __init__(self, model: FilterModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.choice = QComboBox()
        self.choice.setToolTip("Which pixels of the region count toward the temperature")
        self.save_button = QPushButton("Save as filter file…")
        self.save_button.setToolTip("Keep the numbers on screen as a filter of the project")
        self.load_button = QPushButton("Load filter file…")
        self.load_button.setToolTip("Bring a filter file into the project and use it")
        self.description = QLabel()
        self.description.setWordWrap(True)
        self.at_heater_off = QCheckBox("Judge the region at heater-off")
        self.judge_box = QDoubleSpinBox()
        self.judge_box.setRange(0.0, 100000.0)
        self.judge_box.setSuffix(" s")
        self.judge_box.setKeyboardTracking(False)
        self.judge_box.setToolTip(
            "Judge the region earlier when the coupon lifts off before the heater moves; "
            "the record then ends there"
        )
        self.status = StatusLine()
        self.status.setWordWrap(True)
        self.reset_button = QPushButton("Undo this run's filter changes")
        self.steps_box = QWidget()
        self.steps_layout = QVBoxLayout(self.steps_box)
        self.steps_layout.setContentsMargins(0, 0, 0, 0)
        self._widgets: dict[tuple[str, str], Any] = {}
        self._groups: dict[str, QGroupBox] = {}
        self._share_labels: dict[str, QLabel] = {}
        self._built_for: tuple[str, tuple[str, ...]] | None = None

        top = QHBoxLayout()
        top.addWidget(QLabel("Filter"))
        top.addWidget(self.choice, 1)
        files = QHBoxLayout()
        files.addWidget(self.save_button)
        files.addWidget(self.load_button)
        files.addStretch(1)
        judge = QHBoxLayout()
        judge.addWidget(self.at_heater_off)
        judge.addWidget(self.judge_box)
        judge.addStretch(1)
        # One scroll for the description, the judging time and the steps, so the six
        # steps get the panel's whole height instead of a short box of their own.
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.addWidget(self.description)
        body_layout.addLayout(judge)
        body_layout.addWidget(self.status)
        body_layout.addWidget(self.steps_box)
        body_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(files)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.reset_button)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.refresh)
        self.choice.activated.connect(self._chose)
        self.save_button.clicked.connect(self.save_as)
        self.load_button.clicked.connect(self.load_file)
        self.at_heater_off.toggled.connect(self._judge_changed)
        self.judge_box.valueChanged.connect(self._judge_changed)
        self.reset_button.clicked.connect(model.reset)
        model.changed.connect(self._timer.start)
        self.refresh()

    # Showing

    def refresh(self) -> None:
        """Show the run's filter, its numbers and the preview."""
        m = self.model
        spec = m.spec
        self.choice.blockSignals(True)
        self.choice.clear()
        for name, f in sorted(m.filters.items(), key=lambda kv: kv[1].title.lower()):
            self.choice.addItem(f.title, name)
        if spec is not None:
            self.choice.setCurrentIndex(self.choice.findData(m.name))
        self.choice.blockSignals(False)
        enabled = spec is not None
        for w in (self.choice, self.load_button, self.save_button, self.reset_button):
            w.setEnabled(enabled)
        self.save_button.setEnabled(enabled and m.folder is not None and bool(spec and spec.steps))
        self.load_button.setEnabled(enabled and m.folder is not None)
        if spec is None:
            self.description.setText("Open a run to choose its filter.")
            self._clear_steps()
            return
        self.description.setText(" ".join(spec.description.split()) or spec.title)
        self.at_heater_off.blockSignals(True)
        self.judge_box.blockSignals(True)
        heater = spec.judge_at == "heater_off"
        self.at_heater_off.setChecked(heater)
        self.judge_box.setEnabled(not heater and bool(spec.steps))
        self.at_heater_off.setEnabled(bool(spec.steps))
        off = m.heater_off_s
        self.judge_box.setValue(
            float(spec.judge_at) if not heater else (off if off is not None else 0.0)
        )
        self.at_heater_off.blockSignals(False)
        self.judge_box.blockSignals(False)
        key = (spec.name, tuple(s.id for s in spec.steps))
        if key != self._built_for:
            self._build_steps(spec)
            self._built_for = key
        changed = m.changed_settings()
        for step in spec.steps:
            group = self._groups[step.id]
            group.blockSignals(True)
            group.setChecked(step.enabled)
            group.blockSignals(False)
            for field, value in vars(step.settings).items():
                widget = self._widgets.get((step.id, field))
                if isinstance(widget, _Number):
                    widget.set(value)
                elif isinstance(widget, QComboBox):
                    widget.blockSignals(True)
                    widget.setCurrentIndex(widget.findData(value))
                    widget.blockSignals(False)
                label = self._widgets.get((step.id, field + ":label"))
                if isinstance(label, QLabel):
                    font = label.font()
                    font.setBold((step.id, field) in changed)
                    label.setFont(font)
        self._show_preview()

    def _show_preview(self) -> None:
        m = self.model
        spec = m.spec
        if spec is None or not spec.steps:
            self.status.setText("Every pixel of the region counts.")
            return
        if not m.can_preview:
            self.status.setText(
                "Process the run to preview the filter: the preview needs its pixel "
                "temperatures. The numbers apply when the run is processed."
            )
            for label in self._share_labels.values():
                label.setText("")
            return
        shares, notes, skipped = m.shares(), m.notes(), m.skipped()
        region, circle = m.region(), m.circle()
        kept = 0.0
        if region is not None and circle is not None and circle.any():
            kept = float(region.sum()) / float(circle.sum())
        self.status.setText(
            f"Preview: the region keeps {kept:.0%} of its pixels. Changes apply when the "
            "run is processed (Apply above the tabs)."
            + ("  No pixel is left: no temperature." if kept == 0 else "")
        )
        for step in spec.steps:
            label = self._share_labels[step.id]
            if not step.enabled:
                label.setText("Switched off for this run.")
                continue
            why = skipped.get(step.id)
            if why:
                label.setText(f"Skipped on this run: {why}.")
                continue
            text = f"Removes {shares.get(step.id, 0.0):.1%} of the region."
            note = notes.get(step.id)
            label.setText(f"{text} {note}" if note else text)

    def _clear_steps(self) -> None:
        while self.steps_layout.count():
            item = self.steps_layout.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.deleteLater()
        self._widgets.clear()
        self._groups.clear()
        self._share_labels.clear()
        self._built_for = None

    def _build_steps(self, spec: Any) -> None:
        self._clear_steps()
        if not spec.steps:
            self.steps_layout.addWidget(QLabel("This filter has no steps."))
        for i, step in enumerate(spec.steps, start=1):
            kind = STEPS[step.kind]
            group = QGroupBox(
                f"{i}. {kind.label}" + ("" if step.id == step.kind else f" ({step.id})")
            )
            group.setCheckable(True)
            group.setToolTip("Untick to switch the step off for this run")
            form = QFormLayout(group)
            mark = QLabel()
            mark.setPixmap(swatch(step.kind))
            mark.setToolTip(
                "Its colour on the image's Filter layer"
                if style.is_test(step.kind)
                else "It dims what it trims on the image's Filter layer"
            )
            summary = QLabel(kind.summary)
            summary.setWordWrap(True)
            head = QHBoxLayout()
            head.addWidget(mark)
            head.addWidget(summary, 1)
            form.addRow(head)
            for name, default, meta in settings_fields(kind):
                label = QLabel(str(meta.get("label", name)))
                label.setToolTip(str(meta.get("help", "")))
                if "choices" in meta:
                    combo = QComboBox()
                    for choice in meta["choices"]:
                        combo.addItem(choice.replace("_", " "), choice)
                    combo.setToolTip(str(meta.get("help", "")))
                    combo.activated.connect(
                        lambda _i, s=step.id, n=name, c=combo: self.model.set_value(
                            s, n, c.currentData()
                        )
                    )
                    widget: Any = combo
                else:
                    widget = _Number(meta, isinstance(default, int), float(default))
                    widget.committed.connect(
                        lambda v, s=step.id, n=name, d=default: self.model.set_value(
                            s, n, round(v) if isinstance(d, int) else float(v)
                        )
                    )
                self._widgets[(step.id, name)] = widget
                self._widgets[(step.id, name + ":label")] = label
                form.addRow(label, widget)
            share = QLabel()
            share.setWordWrap(True)
            show = QPushButton("Show map")
            show.setToolTip("Show what this step measured, on the image")
            show.clicked.connect(lambda _c=False, s=step.id: self.showMap.emit(s))
            form.addRow(share)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(show)
            form.addRow(row)
            group.toggled.connect(lambda on, s=step.id: self.model.set_enabled(s, on))
            self._groups[step.id] = group
            self._share_labels[step.id] = share
            self.steps_layout.addWidget(group)
        self.steps_layout.addStretch(1)

    # Changing

    def _chose(self, index: int) -> None:
        name = self.choice.itemData(index)
        if name is not None and name != self.model.name:
            self.model.set_filter(str(name))

    def _judge_changed(self, *_: object) -> None:
        if self.at_heater_off.isChecked():
            self.model.set_judge_at(None)
        else:
            self.model.set_judge_at(float(self.judge_box.value()))

    def save_as(self) -> None:
        """Ask for a name and save the numbers on screen as a project filter."""
        spec = self.model.spec
        if spec is None:
            return
        title, ok = QInputDialog.getText(
            self, "Save as filter file", "Name of the filter:", text=f"{spec.title} (my numbers)"
        )
        if not ok or not title.strip():
            return
        name = "".join(c if c.isalnum() else "_" for c in title.strip().lower()).strip("_")
        try:
            path = self.model.save_as(name or "my_filter", title.strip())
        except CapaAnalyzeError as exc:
            QMessageBox.warning(self, "Save as filter file", str(exc))
            return
        self.status.say(f"Saved as {path}; the run now uses it.")

    def load_file(self) -> None:
        """Choose a filter file to bring into the project and use."""
        path, _ = QFileDialog.getOpenFileName(self, "Load filter file", "", "Filter files (*.toml)")
        if not path:
            return
        try:
            self.model.import_file(Path(path))
        except CapaAnalyzeError as exc:
            QMessageBox.warning(self, "Load filter file", str(exc))


def _map_limits(kind: str, s: Any) -> str:
    """A step's limits in words, for its map's legend."""
    if kind == "heater_off_loss":
        return f"removed below −{s.loss_w_m2:g} W/m²"
    if kind == "ring_deviation":
        hot = "" if s.hot_side == "never" else f", or above +{s.above_k:g} K"
        when = (
            " when the heater-off step is not read"
            if s.hot_side == "unless_heater_off_read"
            else ""
        )
        return f"removed below −{s.below_k:g} K{hot}{when if hot else ''}"
    if kind == "edge_trim":
        return f"removed within {s.edge_mm:g} mm of the edge"
    if kind == "sudden_fall":
        return f"a fall of more than {s.fall_k:g} K within {s.window_s:g} s, from {s.start_s:g} s"
    return ""


__all__ = ["FilterLegend", "FilterPanel", "swatch"]
