"""Guidance under a control or a plot: the normal text colour, a little smaller.

These lines hold the instructions a new user most needs, so they are never in
the faint placeholder grey (about 4 : 1 against the background, under the
4.5 : 1 that small text needs).
"""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QWidget


def make_hint(label: QLabel) -> QLabel:
    """Style a label as guidance: wrapped, one point smaller, normal colour."""
    label.setWordWrap(True)
    font = label.font()
    if font.pointSizeF() > 0:
        font.setPointSizeF(max(font.pointSizeF() - 1, 7.0))
    label.setFont(font)
    return label


def hint(text: str, parent: QWidget | None = None) -> QLabel:
    """A guidance line."""
    return make_hint(QLabel(text, parent))


__all__ = ["hint", "make_hint"]
