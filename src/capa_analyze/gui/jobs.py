"""Turn job observer calls into Qt signals.

The job runner calls the observer from its monitor thread. Emitting a signal
there is safe: connected slots in the GUI thread run through Qt's queue.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal


class QtJobObserver(QObject):
    """A :class:`~capa_analyze.app.jobs.JobObserver` that emits signals."""

    # Python ints, not Qt ints: index building reports bytes of a 15 GB file.
    progress = Signal(object, object, str)
    finished = Signal(dict)
    failed = Signal(str, str)
    cancelled = Signal()

    def job_progress(self, done: int, total: int, message: str) -> None:
        """Forward progress."""
        self.progress.emit(done, total, message)

    def job_finished(self, result: dict[str, Any]) -> None:
        """Forward the result."""
        self.finished.emit(result)

    def job_failed(self, message: str, detail: str) -> None:
        """Forward a failure."""
        self.failed.emit(message, detail)

    def job_cancelled(self) -> None:
        """Forward a cancel."""
        self.cancelled.emit()
