"""The frame controls, the same on the IR and Video tabs.

◀ and ▶ step one frame, Play plays at the speed chosen, and the slider moves
through the run's timed frames. On the tab, the left and right arrows step a
frame and Space plays or pauses.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QSlider, QWidget

SPEEDS = (("Slow", 1), ("Normal", 3), ("Fast", 10), ("Very fast", 30))
"""Play speed: its name and the frames moved on each step (ten steps a second)."""
DEFAULT_SPEED = "Fast"
STEP_MS = 100


class FrameBar(QWidget):
    """◀, Play, ▶, the slider over the timed frames, and the speed.

    The owner connects ``slider.valueChanged``; the bar only moves the slider.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.prev_button = QPushButton("◀")
        self.prev_button.setToolTip("Previous frame (left arrow)")
        self.prev_button.setAccessibleName("Previous frame")
        self.play_button = QPushButton("Play")
        self.play_button.setCheckable(True)
        self.play_button.setToolTip("Play or pause (Space)")
        self.next_button = QPushButton("▶")
        self.next_button.setToolTip("Next frame (right arrow)")
        self.next_button.setAccessibleName("Next frame")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Frame")
        self.speed = QComboBox()
        for name, frames in SPEEDS:
            self.speed.addItem(name, frames)
        self.speed.setCurrentIndex(self.speed.findText(DEFAULT_SPEED))
        self.speed.setToolTip("How fast Play moves through the frames")
        self.speed.setAccessibleName("Play speed")
        self._timer = QTimer(self)
        self._timer.setInterval(STEP_MS)
        self._timer.timeout.connect(self._tick)

        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        for widget in (self.prev_button, self.play_button, self.next_button):
            self.row.addWidget(widget)
        self.row.addWidget(self.slider, 1)
        self.row.addWidget(self.speed)

        self.prev_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.play_button.toggled.connect(self._play)

    def step(self, frames: int) -> None:
        """Move the slider by ``frames`` (negative: back)."""
        self.slider.setValue(self.slider.value() + frames)

    def frames_per_step(self) -> int:
        """Frames Play moves on each step, from the speed chosen."""
        return int(self.speed.currentData())

    def install_keys(self, tab: QWidget) -> None:
        """Arrows and Space work anywhere on ``tab`` (except in a box being typed in)."""
        for key, action in (
            (Qt.Key.Key_Left, lambda: self.step(-1)),
            (Qt.Key.Key_Right, lambda: self.step(1)),
            (Qt.Key.Key_Space, self.play_button.toggle),
        ):
            shortcut = QShortcut(QKeySequence(key), tab)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

    def _play(self, on: bool) -> None:
        self.play_button.setText("Pause" if on else "Play")
        if on:
            self._timer.start()
        else:
            self._timer.stop()

    def _tick(self) -> None:
        if self.slider.value() >= self.slider.maximum():
            self.play_button.setChecked(False)
            return
        self.step(self.frames_per_step())


__all__ = ["DEFAULT_SPEED", "SPEEDS", "FrameBar"]
