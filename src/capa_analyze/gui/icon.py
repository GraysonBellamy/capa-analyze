"""The app's icon, drawn in code so no image file has to ship: a falling mass curve
on a blue square."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

_BLUE = QColor("#257de0")
_ORANGE = QColor("#f47230")


def _draw(size: int) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = float(size)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_BLUE)
    p.drawRoundedRect(QRectF(0.0, 0.0, s, s), s * 0.18, s * 0.18)
    # The mass: flat, then falling through the exposure, then flat again.
    curve = QPainterPath(QPointF(s * 0.14, s * 0.30))
    curve.lineTo(s * 0.32, s * 0.30)
    curve.cubicTo(s * 0.48, s * 0.30, s * 0.56, s * 0.70, s * 0.72, s * 0.72)
    curve.lineTo(s * 0.86, s * 0.72)
    pen = QPen(QColor("white"), max(1.5, s * 0.09))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(curve)
    # The time line.
    p.setPen(QPen(_ORANGE, max(1.0, s * 0.06)))
    p.drawLine(QPointF(s * 0.5, s * 0.16), QPointF(s * 0.5, s * 0.86))
    p.end()
    return pixmap


def app_icon() -> QIcon:
    """The icon of the window and the taskbar."""
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(_draw(size))
    return icon


__all__ = ["app_icon"]
