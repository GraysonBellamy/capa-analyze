"""The bar above the workspaces: the open run's changes not applied yet.

It lists what was changed on any tab (a region drawn by hand, an exposure
window, a smoothing setting) with **Apply** and
**Discard**. One Apply saves them all and processes the run once. The window
asks before Discard drops more than one change. When nothing
is pending and the run has no result yet, it offers **Process** instead. It is
hidden when there is nothing to say.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from capa_analyze.gui.viewmodels.run import RunModel


class ChangesBar(QFrame):
    """Changes not applied yet, with Apply and Discard.

    Signals:
        applyRequested: Apply (or Process) was pressed.
        discardRequested: Discard was pressed.
    """

    applyRequested = Signal()
    discardRequested = Signal()

    def __init__(self, model: RunModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.setObjectName("changesBar")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "#changesBar { background: palette(alternate-base); border: 1px solid #d8a25f; }"
        )
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.apply_button = QPushButton("Apply")
        self.apply_button.setToolTip("Save these changes and process the run once")
        self.discard_button = QPushButton("Discard")
        self.discard_button.setToolTip("Forget these changes")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.apply_button)
        layout.addWidget(self.discard_button)
        self.apply_button.clicked.connect(self.applyRequested)
        self.discard_button.clicked.connect(self.discardRequested)
        for signal in (
            model.pendingChanged,
            model.runOpened,
            model.resultChanged,
            model.jobEnded,
        ):
            signal.connect(self.refresh)
        model.jobStarted.connect(self.refresh)
        model.queue.changed.connect(self.refresh)
        self.refresh()

    def refresh(self, *_: object) -> None:
        """Show the changes, the offer to process, or nothing."""
        m = self.model
        running = m.busy()
        if not m.has_run or not m.can_process():
            self.hide()
            return
        changes = m.changes.describe()
        assert m.session.run is not None
        state = m.queue.state(m.session.run.run_id)
        if changes:
            self.label.setText("<b>Not applied:</b> " + "; ".join(changes) + ".")
            self.apply_button.setText("Apply")
            self.discard_button.show()
        elif state is not None and state[0] == "queued":
            self.label.setText(
                "<b>Waiting to be processed.</b> It starts when one of the runs being "
                "processed ends."
            )
            self.apply_button.setText("Process this run")
            self.discard_button.hide()
        elif not running and not m.has_result():
            self.label.setText(
                "<b>Not processed yet.</b> Process it with the detected window and region, "
                "or change them on the Mass &amp; MLR and IR tabs first."
            )
            self.apply_button.setText("Process this run")
            self.discard_button.hide()
        else:
            self.hide()
            return
        self.apply_button.setEnabled(not running)
        self.discard_button.setEnabled(not running)
        self.show()


__all__ = ["ChangesBar"]
