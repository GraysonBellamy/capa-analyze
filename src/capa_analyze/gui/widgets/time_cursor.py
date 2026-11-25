"""The run's shared time cursor on a workspace's plots.

One line per plot in the text colour, so it stands out from every curve, all
at the same time and draggable on any of them; the
first plot's line carries the time as a label. A workspace converts between
its axis and run seconds (the IR workspace's plots are on exposure time) and
connects :attr:`TimeCursor.moved` to ``RunModel.set_time``; the run model's
``cursorChanged`` moves the lines back on every workspace.
"""

from __future__ import annotations

from collections.abc import Callable

import pyqtgraph as pg
from PySide6.QtCore import QObject, Signal

from capa_analyze.gui import colours


def cursor_pen(hover: bool = False) -> pg.QtGui.QPen:
    """The cursor's line, the same on every workspace (thicker under the mouse)."""
    return pg.mkPen(colours.ink(), width=4 if hover else 2)


class _Label(pg.InfLineLabel):  # type: ignore[misc]
    """The time line's label, worded by a function of its value."""

    def __init__(self, line: pg.InfiniteLine, describe: Callable[[float], str], **kw: object):
        self._describe = describe
        super().__init__(line, text="", **kw)

    def valueChanged(self) -> None:
        """Say the time in words when the line moves."""
        if not self.isVisible():
            return
        self.setText(self._describe(float(self.line.value())))
        self.updatePosition()


class TimeCursor(QObject):
    """A time cursor across plots.

    Args:
        label: Text of the first line's label (``{value}`` is the axis value).

    Signals:
        moved: The user dragged a line; carries the axis value.
    """

    moved = Signal(float)

    def __init__(
        self,
        label: str = "{value:.1f} s",
        parent: QObject | None = None,
        describe: Callable[[float], str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.label = label
        self.describe = describe or (lambda value: label.format(value=value))
        self.lines: list[pg.InfiniteLine] = []
        self._value: float | None = None
        self._mute = False

    def attach(self, plot: pg.PlotItem) -> None:
        """Put a cursor line on a plot (the first one gets the label)."""
        line = pg.InfiniteLine(
            angle=90, movable=True, pen=cursor_pen(), hoverPen=cursor_pen(hover=True)
        )
        line.setToolTip("Time cursor: drag it; every tab follows")
        line.setZValue(20)
        plot.addItem(line, ignoreBounds=True)
        line.sigDragged.connect(self._dragged)
        if not self.lines:
            _Label(line, self.describe, position=0.06, color=colours.ink(), movable=True)
        self.lines.append(line)
        self._show()

    def detach(self) -> None:
        """Forget the lines (their plots were cleared)."""
        self.lines = []

    def set(self, value: float | None) -> None:
        """Move the lines to an axis value without emitting :attr:`moved`; None hides them."""
        self._value = value
        self._show()

    def _show(self) -> None:
        self._mute = True
        try:
            for line in self.lines:
                if self._value is None:
                    line.hide()
                else:
                    line.setValue(self._value)
                    line.show()
        finally:
            self._mute = False

    def _dragged(self, line: pg.InfiniteLine) -> None:
        if self._mute:
            return
        value = float(line.value())
        self._value = value
        self._show()
        self.moved.emit(value)


__all__ = ["TimeCursor", "cursor_pen"]
