"""A tab bar that shows which tabs belong together: a small group name in a gap
before the first tab of each group ("Run", "Project", "Lab")."""

from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QFont, QPaintEvent
from PySide6.QtWidgets import (
    QStyle,
    QStyleOptionTab,
    QStylePainter,
    QTabBar,
    QTabWidget,
    QWidget,
)

from capa_analyze.gui import colours

_PAD = 6


class GroupedTabBar(QTabBar):
    """Tabs in named groups. ``groups`` maps the index of a group's first tab to its name."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.groups: dict[int, str] = {}
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1, 7.0))
        self._caption_font = font

    def _gap(self, index: int) -> int:
        name = self.groups.get(index)
        if name is None:
            return 0
        return self.fontMetrics().horizontalAdvance(name) + 2 * _PAD

    def tabSizeHint(self, index: int) -> QSize:
        """The tab's own size, plus the gap that holds its group's name."""
        size = super().tabSizeHint(index)
        return QSize(size.width() + self._gap(index), size.height())

    def minimumTabSizeHint(self, index: int) -> QSize:
        """As :meth:`tabSizeHint`, so the gap is never squeezed out."""
        size = super().minimumTabSizeHint(index)
        return QSize(size.width() + self._gap(index), size.height())

    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw each tab in its rectangle less the gap, and the group's name in the gap."""
        painter = QStylePainter(self)
        current = self.currentIndex()
        for i in range(self.count()):
            if i == current:
                continue  # drawn last, over its neighbours, as Qt does
            self._paint_tab(painter, i)
        if current >= 0:
            self._paint_tab(painter, current)

    def _paint_tab(self, painter: QStylePainter, index: int) -> None:
        option = QStyleOptionTab()
        self.initStyleOption(option, index)
        gap = self._gap(index)
        if gap:
            caption = QRect(option.rect.left(), option.rect.top(), gap, option.rect.height())
            painter.save()
            painter.setFont(self._caption_font)
            painter.setPen(colours.state_colour("quiet"))
            painter.drawText(caption, Qt.AlignmentFlag.AlignCenter, self.groups[index])
            painter.restore()
            option.rect.adjust(gap, 0, 0, 0)
        painter.drawControl(QStyle.ControlElement.CE_TabBarTab, option)


def grouped_tab_widget(groups: dict[int, str]) -> QTabWidget:
    """A tab widget whose bar shows ``groups``."""
    tabs = QTabWidget()
    bar = GroupedTabBar()
    bar.groups = dict(groups)
    tabs.setTabBar(bar)
    bar.setExpanding(False)  # after setTabBar, which resets it: tabs as wide as their names
    return tabs


__all__ = ["GroupedTabBar", "grouped_tab_widget"]
