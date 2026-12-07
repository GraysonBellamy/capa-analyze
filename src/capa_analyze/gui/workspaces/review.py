"""The Review workspace: the open run at a glance.

Left: run facts and health, with Add photos, masses or notes. Middle: the mass
record as recorded with the method steps, then the accepted result's mass loss
rate and back-face temperature, all on run time with one time cursor (it moves
the IR and video frame on the other tabs). Right: the accepted result's key
numbers, **Process** and **Export**.

Review edits nothing. The exposure window and smoothing are changed on the
Mass & MLR tab and the region on the IR tab; changes collect in the bar above
the tabs and are applied together. A new run is processed from here (or from
the bar) with the detected window and region.

Dialogs are opened through small methods (``ask_addition`` and friends) so
tests can answer them. Export opens the Export tab with the run chosen.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.messages import LOG
from capa_analyze.gui.names import when_processed
from capa_analyze.gui.units import TEMPERATURE
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.gui.widgets.addendum_dialog import AdditionDialog, AdditionInput
from capa_analyze.gui.widgets.ask import ask
from capa_analyze.gui.widgets.facts_panel import FactsPanel
from capa_analyze.gui.widgets.hint import make_hint
from capa_analyze.gui.widgets.plot_pane import TimePlots

_SEVERITY = {"info": 0, "warning": 1, "error": 2}
PROCESS_TIP = (
    "Process the run: mass, mass loss rate and back-face temperature, with the detected "
    "exposure window and region unless they were set by hand, and with any changes listed "
    "above the tabs"
)


class ReviewWorkspace(QWidget):
    """Facts, health, the result's curves and numbers, Process and Export.

    Signals:
        processRequested: Process was pressed (the window asks for a project
            if needed, then applies the changes and processes the run).
        exportRequested: Export was pressed (the Export tab opens with this run).
    """

    processRequested = Signal()
    exportRequested = Signal()

    def __init__(self, model: RunModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.facts = FactsPanel()
        self.plots = TimePlots()
        self._build_side()

        outer = QSplitter(Qt.Orientation.Horizontal)
        outer.setObjectName("review_main")
        outer.addWidget(self.facts)
        outer.addWidget(self.plots)
        outer.addWidget(self.side)
        outer.setStretchFactor(1, 1)
        outer.setSizes([300, 900, 280])
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(outer)

        model.runOpened.connect(self._run_opened)
        model.runChanged.connect(self._run_changed)
        self.facts.addRequested.connect(self.request_addition)
        model.irReady.connect(self._ir_ready)
        model.cursorChanged.connect(self.plots.set_cursor)
        model.resultChanged.connect(self._result_changed)
        model.pendingChanged.connect(self._update_actions)
        model.jobStarted.connect(self._job_started)
        model.jobEnded.connect(self._job_ended)
        model.queue.changed.connect(self._update_actions)
        model.conflict.connect(self._conflict)
        TEMPERATURE.changed.connect(self._result_changed)
        self.plots.cursorMoved.connect(model.set_time)
        self.plots.time_cursor.describe = model.time_text

    # Construction

    def _build_side(self) -> None:
        self.side = QWidget()
        self.side.setMinimumWidth(260)
        box = QGroupBox("Result")
        box_layout = QVBoxLayout(box)
        self.result_label = QLabel("Not processed yet.")
        self.result_label.setWordWrap(True)
        self.result_label.setTextFormat(Qt.TextFormat.RichText)
        self.result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        self.result_label.linkActivated.connect(lambda _link: self.facts.show_findings())
        box_layout.addWidget(self.result_label)

        self.process_button = QPushButton("Process")
        self.process_button.setToolTip(PROCESS_TIP)
        self.process_button.setEnabled(False)
        self.process_button.clicked.connect(self.processRequested)
        self.export_button = QPushButton("Export…")
        self.export_button.setToolTip(
            "Choose what to export, with this run chosen: tables, formats, plots and report"
        )
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.exportRequested)
        note = QLabel(
            "To change the exposure window or the smoothing, use the Mass & MLR tab; to change "
            "the region, the IR tab. Changes are listed above the tabs and applied together. "
            "The mass plot here shows the balance as recorded."
        )
        make_hint(note)

        layout = QVBoxLayout(self.side)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(box)
        layout.addWidget(self.process_button)
        layout.addWidget(self.export_button)
        layout.addStretch(1)
        layout.addWidget(note)

    # Model updates

    def _show_facts(self) -> None:
        """The facts, and every finding: the recording's and the accepted result's."""
        m = self.model
        self.facts.show_run(m.facts(), m.health(), m.banner(), m.ir_summary(), m.result_findings())

    def _run_opened(self) -> None:
        m = self.model
        self.plots.clear()
        mass = m.mass()
        if mass is not None:
            self.plots.set_mass(*mass)
        self.plots.set_extent(m.run_end_s())
        self.plots.set_windows(m.windows(), m.run_end_s())
        self.plots.set_contact(m.contact())
        self._result_changed()

    def _run_changed(self) -> None:
        self._show_facts()

    def _ir_ready(self) -> None:
        self._show_facts()
        self.plots.set_clock_gaps(self.model.gaps())

    def _result_changed(self) -> None:
        m = self.model
        if not m.has_run:
            return
        counts = m.result()
        temperature = m.temperature()
        mass = m.mass_result()
        lines: list[str] = []
        if temperature is not None:
            self.plots.set_result(*temperature, kelvin=True)
        elif counts is not None:
            self.plots.set_result(counts[0], counts[1])
        else:
            self.plots.result_curve.setData([], [])
            self.plots.result_widget.hide()
        rev_id = mass.rev_id if mass is not None else (counts[2] if counts is not None else None)
        if rev_id is not None:
            lines.append(f"Processed {when_processed(rev_id)}.")
        self.result_label.setToolTip("" if rev_id is None else f"Result {rev_id}")
        if mass is None:
            self.plots.set_mlr(None, None)
        else:
            s = mass.summary
            frame = mass.mlr.to_frame()
            origin = float(s.get("exposure_origin_run_s", 0.0))
            self.plots.set_mlr(frame["time_s"].to_numpy() + origin, frame["mlr"].to_numpy())
            lines.append(
                f"Peak MLR {s['peak_mlr_kg_m2_s']:.5f} kg/m²/s at {s['peak_mlr_time_s']:.0f} s "
                f"of exposure; total loss {s['total_mass_loss_g']:.3f} g."
            )
        if temperature is not None:
            kelvin = temperature[1][np.isfinite(temperature[1])]
            if kelvin.size:
                peak = TEMPERATURE.show_one(float(kelvin.max()))
                lines.append(f"Back-face temperature up to {peak:.0f} {TEMPERATURE.symbol}.")
        if counts is not None:
            lines.append(f"Region {m.region_state()}; {counts[0].size} frames.")
        findings = m.result_findings()
        if findings is not None:
            worst = max(findings, key=lambda q: _SEVERITY.get(str(q["severity"]), 0), default=None)
            lines.append(
                "No findings."
                if worst is None
                else f"Worst finding: {worst['severity']} (<a href='#findings'>see Findings</a>)."
            )
        self.result_label.setText("<br>".join(lines) if lines else "Not processed yet.")
        self._show_facts()
        self._update_actions()

    def _update_actions(self) -> None:
        m = self.model
        running = m.busy()
        has_result = m.has_run and m.has_result()
        # Before a result the bar above the tabs offers Process this run: one button.
        self.process_button.setText("Process this run again")
        self.process_button.setVisible(has_result)
        self.process_button.setEnabled(m.has_run and m.can_process() and not running)
        self.process_button.setToolTip(
            "This run cannot be processed; see the banner."
            if m.has_run and not m.can_process()
            else PROCESS_TIP
        )
        self.export_button.setEnabled(has_result and not running)

    def _job_started(self, title: str) -> None:
        self.result_label.setText(f"Running: {title}")
        self._update_actions()

    def _job_ended(self, state: str, message: str) -> None:
        if state == "finished":
            self._result_changed()
        elif state == "failed":
            self.result_label.setText("The job failed; nothing was saved.")
        elif state == "cancelled":
            self.result_label.setText(message)
        self._update_actions()

    def _conflict(self, result: dict[str, Any]) -> None:
        if self.ask_keep_mine(str(result.get("conflict", ""))):
            self.model.keep_mine(result)

    # Actions

    def request_pack(self) -> None:
        """Ask, then pack the open run's IR file beside the original as a job."""
        if not self.model.has_run:
            return
        if not self.ask_pack():
            return
        try:
            self.model.pack_ir()
        except CapaAnalyzeError as exc:
            self.show_error("The IR file was not packed", str(exc))

    def request_addition(self) -> None:
        """Ask what to add after the test, then add it to the run."""
        if not self.model.has_run:
            return
        value = self.ask_addition(self.model.adoptable())
        if value is None:
            return
        try:
            rid = self.model.add_to_bundle(value)
        except (CapaAnalyzeError, OSError) as exc:
            self.show_error("Nothing was added", str(exc))
            return
        self.show_info(
            "Added to the run",
            f"Saved as addenda/{rid} in the run folder, with its own seal. The recorded data "
            "is unchanged.",
        )

    # Dialogs

    def ask_addition(self, adoptable: list[str]) -> AdditionInput | None:
        """What to add after the test, or None when cancelled."""
        dialog = AdditionDialog(adoptable, self)
        if dialog.exec() != AdditionDialog.DialogCode.Accepted:
            return None
        return dialog.result_input

    def ask_pack(self) -> bool:
        """Confirm packing: it writes a copy of about a quarter of the IR file into the bundle."""
        return ask(
            self,
            "Pack the IR file",
            "Write a lossless packed copy of the IR file, about a quarter of its size, into "
            "the run folder?",
            "Pack",
            "Cancel",
            detail="The original is rebuilt from the copy and checked against the seal, and "
            "the original stays; it can be removed later from the command line "
            "(capa-analyze ir pack --replace). About two minutes for a 45 min run.",
        )

    def ask_keep_mine(self, message: str) -> bool:
        """After a conflict: keep this result over the other person's?"""
        return ask(
            self,
            "Someone else saved a result",
            message,
            "Keep mine",
            "Keep theirs",
            detail="Keep mine makes your new result the accepted one. Keep theirs leaves "
            "theirs accepted; yours stays saved and can be accepted later.",
        )

    def show_error(self, title: str, message: str) -> None:
        """Tell the user something went wrong."""
        LOG.add(f"{title}: {message}", "error")
        QMessageBox.warning(self, title, message)

    def show_info(self, title: str, message: str) -> None:
        """Tell the user something worked."""
        LOG.add(f"{title}: {message}")
        QMessageBox.information(self, title, message)
