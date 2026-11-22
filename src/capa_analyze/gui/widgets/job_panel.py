"""A running job, or the processing queue: what it does, how far it is, and Cancel."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget

STEPS = 1000
"""Resolution of the progress bar (a Qt int cannot hold byte counts)."""


class JobPanel(QWidget):
    """Shows one job at a time in the status bar.

    Signals:
        cancelRequested: The user pressed Cancel.
    """

    cancelRequested = Signal()

    def __init__(self, parent: QWidget | None = None, cancel_text: str = "Cancel") -> None:
        super().__init__(parent)
        self.label = QLabel("")
        self.bar = QProgressBar()
        self.bar.setMaximumWidth(220)
        self.bar.setTextVisible(True)
        self.cancel_button = QPushButton(cancel_text)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.bar)
        layout.addWidget(self.cancel_button)
        self.cancel_button.clicked.connect(self._cancel)
        self.hide()

    def start(self, title: str) -> None:
        """Show a job that has just started."""
        self.label.setText(title)
        self.bar.setRange(0, 0)
        self.cancel_button.setEnabled(True)
        self.show()

    def progress(self, done: int, total: int, message: str) -> None:
        """Show progress. ``done`` and ``total`` may be bytes of a 15 GB file."""
        self.label.setText(message)
        if total > 0:
            self.bar.setRange(0, STEPS)
            self.bar.setValue(min(done, total) * STEPS // total)

    def show_state(self, text: str, fraction: float | None) -> None:
        """Show a line and a fraction done (None: busy) without restarting the panel."""
        if not self.isVisible():
            self.cancel_button.setEnabled(True)
        self.label.setText(text)
        if fraction is None:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, STEPS)
            self.bar.setValue(round(min(max(fraction, 0.0), 1.0) * STEPS))
        self.show()

    def stop(self) -> None:
        """Hide the panel."""
        self.hide()

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self.label.setText("Cancelling…")
        self.cancelRequested.emit()
