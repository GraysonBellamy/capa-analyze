"""The Video workspace: the visible video at the IR frame's time, side by side.

The IR frame in view (raw counts) on the left and, on the right, the visible
frame whose clock row is nearest the run's shared time cursor. Both are placed
by their own clock rows, never by a nominal frame rate. The slider and play
move the shared time cursor, so the other workspaces follow, and it follows
the cursor moved on any other tab.

The video is opened the first time the tab is shown for a run. Opening a long
video takes a few seconds, so it is done in the background while the video
pane says it is loading; the tab itself switches at once.
"""

from __future__ import annotations

import threading

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.bundle.video import FrameClock, VideoReader
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.gui.widgets.image_view import IrImageView

LOADING_TEXT = "Loading the visible video…"


class VideoWorkspace(QWidget):
    """The visible video beside the IR frame."""

    _videoLoaded = Signal(int, object, object)  # generation, VideoReader, FrameClock
    _videoFailed = Signal(int, str)  # generation, message

    def __init__(self, review: RunModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.review = review
        self._reader: VideoReader | None = None
        self._clock: FrameClock | None = None
        self._loading = False
        self._error: str | None = None
        self._generation = 0
        self._pending_s: float | None = None
        self.visible_frame: int | None = None

        self.ir_view = IrImageView()
        self.graphics = pg.GraphicsLayoutWidget()
        self.view = self.graphics.addViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.picture = pg.ImageItem(axisOrder="row-major")
        self.view.addItem(self.picture)
        self.loading_label = QLabel(LOADING_TEXT)
        self.loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_label.setWordWrap(True)
        self.loading_bar = QProgressBar()
        self.loading_bar.setRange(0, 0)  # moves without a percentage: the length is not known
        self.loading_bar.setTextVisible(False)
        self.loading_bar.setFixedWidth(280)
        self.status = QLabel("No video loaded.")
        self.status.setWordWrap(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.play_button = QPushButton("Play")
        self.play_button.setCheckable(True)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(lambda: self.slider.setValue(self.slider.value() + 3))

        loading = QWidget()
        loading_layout = QVBoxLayout(loading)
        loading_layout.addStretch(1)
        loading_layout.addWidget(self.loading_label)
        loading_layout.addWidget(self.loading_bar, alignment=Qt.AlignmentFlag.AlignCenter)
        loading_layout.addStretch(1)
        self.video_pages = QStackedWidget()
        self.video_pages.addWidget(self.graphics)
        self.video_pages.addWidget(loading)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Visible video"))
        right_layout.addWidget(self.video_pages, 1)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.ir_view)
        split.addWidget(right)
        scrub = QHBoxLayout()
        scrub.addWidget(self.play_button)
        scrub.addWidget(self.slider, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(split, 1)
        layout.addLayout(scrub)
        layout.addWidget(self.status)

        self.slider.valueChanged.connect(self._slid)
        self.play_button.toggled.connect(self._play)
        self._videoLoaded.connect(self._video_loaded)
        self._videoFailed.connect(self._video_failed)
        review.runOpened.connect(self._run_opened)
        review.irReady.connect(self._ir_ready)
        review.frameChanged.connect(self._frame_changed)
        review.cursorChanged.connect(self._cursor_changed)

    @property
    def loading(self) -> bool:
        """True while the video is being opened in the background."""
        return self._loading

    def _run_opened(self) -> None:
        self._generation += 1  # a video still opening is for a run no longer open
        if self._reader is not None:
            self._reader.close()
        self._reader, self._clock = None, None
        self._loading = False
        self._error = None
        self._pending_s = None
        self.visible_frame = None
        self.picture.clear()
        self.video_pages.setCurrentWidget(self.graphics)
        self.status.setText("No video loaded.")
        self._ir_ready()

    def _ir_ready(self) -> None:
        timed = self.review.timed_frames if self.review.ir_ready else np.zeros(0, np.int64)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(int(timed.size) - 1, 0))
        self.slider.blockSignals(False)
        if self.review.frame is not None:
            self._frame_changed(self.review.frame)

    def _start_loading(self) -> None:
        """Open the video and index its frames in the background."""
        if self._loading or self._error is not None or not self.review.has_run:
            return
        self._loading = True
        generation = self._generation
        session = self.review.session
        self.loading_label.setText(LOADING_TEXT)
        self.loading_bar.show()
        self.video_pages.setCurrentIndex(1)
        self.status.setText(LOADING_TEXT)

        def work() -> None:
            reader: VideoReader | None = None
            try:
                reader, clock = session.open_video()
                len(reader)  # index the frames here, not in the window's thread
            except Exception as exc:  # PyAV and polars raise their own error types
                if reader is not None:
                    reader.close()
                lead = "No video" if isinstance(exc, CapaAnalyzeError) else "Cannot read the video"
                self._videoFailed.emit(generation, f"{lead}: {exc}")
                return
            self._videoLoaded.emit(generation, reader, clock)

        threading.Thread(target=work, name="video-open", daemon=True).start()

    def _video_loaded(self, generation: int, reader: VideoReader, clock: FrameClock) -> None:
        """The background answer, in the window's thread. A video opened for a run
        that was closed or replaced since is closed and dropped."""
        if generation != self._generation:
            reader.close()
            return
        self._loading = False
        self._reader, self._clock = reader, clock
        self.video_pages.setCurrentWidget(self.graphics)
        t = self._pending_s if self._pending_s is not None else self.review.cursor_s
        if t is not None:
            self.show_time(t)
        else:
            self.status.setText("Video ready.")

    def _video_failed(self, generation: int, message: str) -> None:
        if generation != self._generation:
            return
        self._loading = False
        self._error = message
        self.loading_label.setText(message)
        self.loading_bar.hide()
        self.status.setText(message)

    def _slid(self, position: int) -> None:
        timed = self.review.timed_frames if self.review.ir_ready else np.zeros(0, np.int64)
        if timed.size:
            self.review.set_frame(int(timed[min(position, timed.size - 1)]))

    def _play(self, on: bool) -> None:
        self.play_button.setText("Pause" if on else "Play")
        if on:
            self._timer.start()
        else:
            self._timer.stop()

    def _frame_changed(self, frame: int) -> None:
        counts = self.review.counts()
        if counts is not None:
            self.ir_view.set_frame(counts)
        timed = self.review.timed_frames if self.review.ir_ready else np.zeros(0, np.int64)
        if timed.size:
            pos = int(np.searchsorted(timed, frame))
            if pos < timed.size and timed[pos] == frame and pos != self.slider.value():
                self.slider.blockSignals(True)
                self.slider.setValue(pos)
                self.slider.blockSignals(False)

    def _cursor_changed(self, t: float) -> None:
        if self._loading:
            self._pending_s = t  # shown once the video is open
            return
        if not self.isVisible() and self._reader is None:
            return
        self.show_time(t)

    def show_time(self, t_s: float) -> None:
        """Show the visible frame nearest to a run time (s).

        Before the video is open this starts opening it, and the frame is shown
        once it is ready.
        """
        if self._reader is None or self._clock is None:
            self._pending_s = t_s
            self._start_loading()
            return
        clock = self._clock
        if len(clock) == 0:
            self.status.setText("The visible camera has no clock rows.")
            return
        target = round(t_s * 1e9)
        k = int(np.clip(np.searchsorted(clock.t_ns, target), 0, len(clock) - 1))
        if k > 0 and abs(clock.t_ns[k - 1] - target) < abs(clock.t_ns[k] - target):
            k -= 1
        index = int(clock.frame_idx[k])
        try:
            image = self._reader.frame(index)
        except (IndexError, CapaAnalyzeError) as exc:
            self.status.setText(f"Visible frame {index}: {exc}")
            return
        self.visible_frame = index
        self.picture.setImage(image, autoLevels=False, levels=(0, 255))
        offset = clock.t_ns[k] / 1e9 - t_s
        self.status.setText(
            f"Time cursor at {t_s:.3f} s; visible frame {index} at {clock.t_ns[k] / 1e9:.3f} s "
            f"({offset * 1e3:+.0f} ms)"
        )

    def showEvent(self, event: object) -> None:
        """Show the frames at the time cursor when the tab is shown."""
        super().showEvent(event)  # type: ignore[arg-type]
        if self.review.frame is not None:
            self._frame_changed(self.review.frame)
        if self.review.cursor_s is not None:
            self.show_time(self.review.cursor_s)


__all__ = ["VideoWorkspace"]
