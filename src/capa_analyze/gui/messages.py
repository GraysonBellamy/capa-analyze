"""Every message the app shows, kept for the session, and the status line of a tab.

Messages appear where the action was: a tab's status line, the status bar, or a
box for an error that needs attention. Errors are marked the same way
everywhere, with ⚠ and red. Each one is also kept here, so View, Messages can
list them after the status bar has moved on.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QLabel, QWidget

ERROR_COLOUR = "#c03030"


@dataclass(frozen=True)
class Message:
    """One message: when, how serious (``info`` or ``error``) and what it said."""

    at: datetime
    level: str
    text: str

    def line(self) -> str:
        """``14:02:11  ⚠ The export failed: …``."""
        mark = "⚠ " if self.level == "error" else ""
        return f"{self.at:%H:%M:%S}  {mark}{self.text}"


class MessageLog(QObject):
    """The session's messages, oldest first.

    Signals:
        added: A message was added.
    """

    added = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.messages: list[Message] = []

    def add(self, text: str, level: str = "info") -> None:
        """Keep a message."""
        if text.strip():
            message = Message(datetime.now(), level, text.strip())
            self.messages.append(message)
            self.added.emit(message)


LOG = MessageLog()
"""The app's one log of messages."""


class StatusLine(QLabel):
    """A tab's status line: progress and results in the normal colour, errors marked."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self.setWordWrap(True)

    def setText(self, text: str) -> None:
        """Show a passing state ("Exporting…") in the normal colour, not kept."""
        self.setStyleSheet("")
        super().setText(text)

    def say(self, text: str) -> None:
        """Show a result, and keep it in the log."""
        self.setText(text)
        LOG.add(text)

    def error(self, text: str) -> None:
        """Show an error, marked, and keep it in the log."""
        super().setText(f"⚠ {text}")
        self.setStyleSheet(f"color: {ERROR_COLOUR};")
        LOG.add(text, "error")


__all__ = ["ERROR_COLOUR", "LOG", "Message", "MessageLog", "StatusLine"]
