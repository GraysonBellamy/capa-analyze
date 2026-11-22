"""One time cursor across the run's tabs, moved from any of them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("av")

from pytestqt.qtbot import QtBot

from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.gui.main_window import MainWindow
from tests.conftest import BundleFactory

WAIT_MS = 120_000


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    session = Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/cache"))
    win = MainWindow(session)
    qtbot.addWidget(win)
    win.show()
    return win


def test_one_cursor_on_every_tab(
    qtbot: QtBot, window: MainWindow, bundle_factory: BundleFactory
) -> None:
    bundle = bundle_factory(ir_frames=320, real_video=True)
    assert window.open_bundle(bundle)
    qtbot.waitUntil(lambda: window.model.ir_ready, timeout=WAIT_MS)
    model = window.model
    first = model.cursor_s
    assert first is not None  # at the first IR frame once the frames are indexed

    # Dragged on Channels: Mass & MLR, Review, IR and Video follow.
    window.tabs.setCurrentWidget(window.channels)
    assert window.channels.time_cursor.lines, "a cursor line on each channel plot"
    window.channels.time_cursor.moved.emit(30.0)
    assert model.cursor_s == 30.0
    frame = model.frame
    assert frame is not None
    frame_t = model.frame_time_s(frame)
    assert frame_t is not None and abs(frame_t - 30.0) < 0.1
    assert all(line.value() == 30.0 for line in window.mass.time_cursor.lines)
    assert window.review.plots.cursor_s() == 30.0
    window.tabs.setCurrentWidget(window.ir)
    assert int(window.model.timed_frames[window.ir.slider.value()]) == frame
    window.tabs.setCurrentWidget(window.video)
    qtbot.waitUntil(lambda: window.video.visible_frame is not None, timeout=WAIT_MS)
    assert int(window.model.timed_frames[window.video.slider.value()]) == frame
    assert "Time cursor at 30.000 s" in window.video.status.text()

    # Dragged on Mass & MLR, then moved with the Video slider: the others follow again.
    window.mass.time_cursor.moved.emit(22.5)
    assert model.cursor_s == 22.5 and window.channels.time_cursor.lines[0].value() == 22.5
    window.video.slider.setValue(window.video.slider.value() + 40)
    moved = model.cursor_s
    assert moved is not None and moved > 22.5
    assert window.review.plots.cursor_s() == moved
    assert np.isclose(window.channels.time_cursor.lines[0].value(), moved)
    # The cursor stays within the run.
    window.channels.time_cursor.moved.emit(-50.0)
    assert model.cursor_s == 0.0
