"""The app's colours in one place, with a light and a dark set.

Plots take the window's own background, so they match the window and paste
cleanly into a report; with a dark window they are dark too. Curves use one
fixed order of eight colours chosen to stay apart for colour-blind readers and
to read on both backgrounds. A ninth curve takes the first colour again with a
dashed line, so no two curves look the same. The time line and marks that must
stand out from every curve use the text colour.
"""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPalette, QPixmap

SERIES_LIGHT = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
SERIES_DARK = (
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
)
_STYLES = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine)

# Roles: which series colour each kind of curve always has.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = range(8)


def _palette() -> QPalette:
    app = QGuiApplication.instance()
    return app.palette() if isinstance(app, QGuiApplication) else QPalette()


def is_dark() -> bool:
    """True when the window is dark (Windows or the desktop in dark mode)."""
    return _palette().color(QPalette.ColorRole.Base).lightness() < 128


def series(index: int) -> str:
    """The colour of curve ``index`` (0-based), in the fixed order."""
    colours = SERIES_DARK if is_dark() else SERIES_LIGHT
    return colours[index % len(colours)]


def series_style(index: int) -> Qt.PenStyle:
    """The line style of curve ``index``: solid for the first eight, then dashed, then dotted."""
    return _STYLES[(index // len(SERIES_LIGHT)) % len(_STYLES)]


def series_pen(index: int, width: float = 1.5) -> pg.QtGui.QPen:
    """A pen for curve ``index``: its colour and, past eight, its dash."""
    return pg.mkPen(series(index), width=width, style=series_style(index))


def swatch(index: int) -> QIcon:
    """A small picture of curve ``index``'s line, for the row that names it."""
    pixmap = QPixmap(22, 12)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    pen = series_pen(index, width=3)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.setPen(pen)
    painter.drawLine(1, 6, 21, 6)
    painter.end()
    return QIcon(pixmap)


STATES = {
    "error": ("#b42828", "#eb6263"),
    "warning": ("#8a5a00", "#fbb315"),
    "quiet": ("#6b6b6b", "#9c9c9c"),
}
"""Text colours for a state, light and dark; a state is always written in words too."""


def state(name: str) -> str:
    """The text colour of a state (``error``, ``warning`` or ``quiet``) on this window."""
    light, dark = STATES[name]
    return dark if is_dark() else light


def state_colour(name: str) -> QColor:
    """:func:`state` as a colour."""
    return QColor(state(name))


def error_style() -> str:
    """The style sheet of a line that reports an error."""
    return f"color: {state('error')};"


def surface() -> QColor:
    """The plot background: the window's base colour."""
    return _palette().color(QPalette.ColorRole.Base)


def ink() -> QColor:
    """Text and marks that must stand out from every curve: the window's text colour."""
    return _palette().color(QPalette.ColorRole.Text)


def secondary_ink() -> str:
    """Axis numbers and titles, and quiet labels on a plot."""
    return "#9c9c9c" if is_dark() else "#666666"


def apply_plot_colours() -> None:
    """Make every plot created from now on take the window's colours."""
    pg.setConfigOptions(background=surface(), foreground=secondary_ink())


__all__ = [
    "AQUA",
    "BLUE",
    "GREEN",
    "MAGENTA",
    "ORANGE",
    "RED",
    "SERIES_DARK",
    "SERIES_LIGHT",
    "STATES",
    "VIOLET",
    "YELLOW",
    "apply_plot_colours",
    "error_style",
    "ink",
    "is_dark",
    "secondary_ink",
    "series",
    "series_pen",
    "series_style",
    "state",
    "state_colour",
    "surface",
    "swatch",
]
