"""The run list: every run of the project, by material and condition, and where each stands.

A dock beside the workspaces, so it stays in view from every tab. Groups are
listed under their material (hand-picked groups after them, then the runs in
no group). Each run shows its result (not processed, current, out of date,
queued, processing, failed), the worst QA finding of the accepted result, and
whether its bundle is where the project saw it; a tooltip says why. A run
left out of a group is greyed. The open run is bold.

Double-click opens a run. Process N runs processes the runs of every group
that need it (no result, or an out-of-date one), then averages the groups;
Process N selected processes the
runs chosen. The right-click menu has the actions for one run or group.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.app.status import GroupStatus, RunStatus
from capa_analyze.gui import colours, names
from capa_analyze.gui.viewmodels.runs import RunsModel

ROLE = Qt.ItemDataRole.UserRole
SHOW = (("all", "All runs"), ("needed", "Need processing"), ("problems", "Need attention"))
"""The Show filter: key and label."""
STATE_TEXT = {"none": "not processed", "current": "current", "stale": "out of date"}
AVERAGE_TEXT = {"none": "no average", "current": "average current", "stale": "average out of date"}
BUNDLE_TEXT = {"found": "", "missing": "missing", "other copy": "different copy"}


def condition_label(group: GroupStatus) -> str:
    """``25 kW, 21 % O₂`` from an automatic group's rule; the id for a hand-picked one."""
    return names.condition(group.group_id, group.rule) or group.group_id


class RunsPanel(QWidget):
    """The project's runs, with filters and the processing buttons.

    Signals:
        openRequested: ``(run_id)``.
        addRequested: Add runs was pressed.
        processNeededRequested: ``(group_ids or None)``: process what needs it in
            these groups (None: every group), then average them.
        processRequested: ``(run_ids)``.
        cancelRequested: ``(run_ids)``.
        findBundleRequested: ``(run_id)``.
        averageRequested: ``(group_id)``.
    """

    openRequested = Signal(str)
    addRequested = Signal()
    processNeededRequested = Signal(object)
    processRequested = Signal(list)
    cancelRequested = Signal(list)
    findBundleRequested = Signal(str)
    averageRequested = Signal(str)

    def __init__(self, model: RunsModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.open_run: str | None = None
        self._items: dict[str, list[QTreeWidgetItem]] = {}
        self._collapsed: set[str] = set()

        # The dock's own title says "Runs"; this names the project.
        self.title = QLabel("")
        self.add_button = QPushButton("Add runs…")
        self.add_button.setToolTip("Search a folder for runs and add them to the project")
        self.add_button.clicked.connect(self.addRequested)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find: run, sample, date, group")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _text: self._filter())
        self.show_box = QComboBox()
        for key, label in SHOW:
            self.show_box.addItem(label, key)
        self.show_box.setToolTip(
            "Need attention: a run with an error among its findings, a run folder that is "
            "missing or not the copy the project saw, or a processing that failed"
        )
        self.show_box.currentIndexChanged.connect(lambda _i: self._filter())
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Run", "Result", "Findings", "Run folder"])
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.tree.itemDoubleClicked.connect(self._double_clicked)
        self.tree.setToolTip("Double-click a run, or press Enter, to open it")
        for enter_key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):  # open from the keyboard too
            shortcut = QShortcut(QKeySequence(enter_key), self.tree)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(self._enter_pressed)
        self.tree.itemExpanded.connect(lambda item: self._collapsed.discard(self._key(item)))
        self.tree.itemCollapsed.connect(lambda item: self._collapsed.add(self._key(item)))
        self.tree.itemSelectionChanged.connect(self._update_buttons)
        self.footer = QLabel("")
        self.footer.setWordWrap(True)
        self.process_needed_button = QPushButton("Process what needs it")
        self.process_needed_button.setToolTip(
            "Process every run of the groups that has no result or an out-of-date one, "
            "then average the groups"
        )
        self.process_needed_button.clicked.connect(lambda: self.processNeededRequested.emit(None))
        self.process_selected_button = QPushButton("Process selected")
        self.process_selected_button.setToolTip("Process the selected runs, or a group's runs")
        self.process_selected_button.clicked.connect(
            lambda: self.processRequested.emit(self.selected_runs())
        )

        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(self.add_button)
        show = QHBoxLayout()
        show.addWidget(QLabel("Show"))
        show.addWidget(self.show_box, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self.process_needed_button)
        buttons.addWidget(self.process_selected_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(self.search)
        layout.addLayout(show)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.footer)
        layout.addLayout(buttons)

        model.changed.connect(self.load)
        model.bundlesChecked.connect(self.load)
        model.runChanged.connect(self._update_run)
        self.load()

    # Building the list

    @staticmethod
    def _key(item: QTreeWidgetItem) -> str:
        data = item.data(0, ROLE)
        return f"{data[0]}:{data[1]}" if isinstance(data, tuple) else item.text(0)

    def set_open_run(self, run_id: str | None) -> None:
        """Mark the open run."""
        self.open_run = run_id
        for items in self._items.values():
            for item in items:
                self._style_run(item)

    def load(self) -> None:
        """Rebuild the list from the model, keeping what was collapsed and selected."""
        selected = set(self.selected_runs())
        self.tree.clear()
        self._items = {}
        status = self.model.status
        project = self.model.project
        self.title.setText(f"Project <b>{project.name}</b>" if project else "")
        if status is None:
            self.footer.setText("Open a project to list its runs." if project is None else "")
            self._update_buttons()
            return
        shown: set[str] = set()
        materials: dict[str, QTreeWidgetItem] = {}
        hand_picked: QTreeWidgetItem | None = None
        for group in status.groups.values():
            if group.rule is not None:
                material = str(group.rule.get("material") or "Unknown material")
                parent = materials.get(material)
                if parent is None:
                    parent = materials[material] = self._node(material, ("material", material))
                    self.tree.addTopLevelItem(parent)
            else:
                if hand_picked is None:
                    hand_picked = self._node("Hand-picked groups", ("material", ""))
                parent = hand_picked
            node = self._group_item(group)
            parent.addChild(node)
            for run_id in sorted({*group.members, *group.excluded}):
                run = status.runs.get(run_id)
                if run is not None:
                    node.addChild(self._run_item(run, left_out=run_id in group.excluded))
                    shown.add(run_id)
        if hand_picked is not None:
            self.tree.addTopLevelItem(hand_picked)
        rest = [r for r in status.runs.values() if r.run_id not in shown]
        if rest:
            loose = self._node(f"In no group ({len(rest)})", ("material", "none"))
            self.tree.addTopLevelItem(loose)
            for run in rest:
                loose.addChild(self._run_item(run))
        for item in self._walk():
            item.setExpanded(self._key(item) not in self._collapsed)
            data = item.data(0, ROLE)
            if isinstance(data, tuple) and data[0] == "run" and data[1] in selected:
                item.setSelected(True)
        for column in range(4):
            self.tree.resizeColumnToContents(column)
        widest = self.tree.fontMetrics().horizontalAdvance("processing 100 %") + 16
        self.tree.setColumnWidth(1, max(self.tree.columnWidth(1), widest))
        self._filter()

    def _node(self, text: str, data: tuple[str, str]) -> QTreeWidgetItem:
        item = QTreeWidgetItem([text, "", "", ""])
        item.setData(0, ROLE, data)
        return item

    def _group_item(self, group: GroupStatus) -> QTreeWidgetItem:
        item = self._node(condition_label(group), ("group", group.group_id))
        item.setText(1, AVERAGE_TEXT.get(group.state, group.state))
        tip = f"{group.group_id}: {len(group.members)} runs"
        if group.excluded:
            tip += f", {len(group.excluded)} left out"
        if group.why:
            tip += f"\n{group.why}"
        for column in (0, 1):
            item.setToolTip(column, tip)
        if group.state == "stale":
            item.setForeground(1, QBrush(colours.state_colour("warning")))
        return item

    def _run_item(self, run: RunStatus, left_out: bool = False) -> QTreeWidgetItem:
        item = QTreeWidgetItem([run.label, "", "", ""])
        item.setData(0, ROLE, ("run", run.run_id))
        item.setData(1, ROLE, left_out)
        self._items.setdefault(run.run_id, []).append(item)
        self._fill_run(item, run)
        return item

    def _fill_run(self, item: QTreeWidgetItem, run: RunStatus) -> None:
        left_out = bool(item.data(1, ROLE))
        text, tip, colour = self._result(run)
        item.setText(1, text)
        item.setToolTip(1, tip)
        item.setForeground(1, QBrush(colour) if colour else QBrush())
        item.setText(2, run.worst_qa or "")
        item.setForeground(
            2, QBrush(colours.state_colour("error")) if run.worst_qa == "error" else QBrush()
        )
        bundle = self.model.bundles.get(run.run_id)
        item.setText(3, "" if bundle is None else BUNDLE_TEXT.get(bundle, bundle))
        item.setForeground(3, QBrush(colours.state_colour("error")))
        item.setToolTip(3, run.path or "")
        where = f"\n{run.path}" if run.path else ""
        note = "\nLeft out of the group." if left_out else ""
        if run.unplaced:
            note += f"\nIn no group: {run.unplaced}."
        item.setToolTip(0, f"{run.run_id}{where}{note}")
        if left_out:
            for column in (0, 2):
                item.setForeground(column, QBrush(colours.state_colour("quiet")))
        self._style_run(item)

    def _style_run(self, item: QTreeWidgetItem) -> None:
        data = item.data(0, ROLE)
        is_open = isinstance(data, tuple) and data[1] == self.open_run
        font = QFont(item.font(0))
        font.setBold(is_open)
        item.setFont(0, font)
        label = item.text(0).removeprefix("▶ ")
        item.setText(0, f"▶ {label}" if is_open else label)

    def _result(self, run: RunStatus) -> tuple[str, str, QColor | None]:
        queued = self.model.queue.state(run.run_id)
        if queued is not None:
            state, detail = queued
            if state == "processing":
                percent = self.model.queue.percent(run.run_id)
                text = "processing" if percent is None else f"processing {percent} %"
                return text, detail, None
            if state == "failed":
                return "failed", detail, colours.state_colour("error")
            return "queued", "Waiting for a run being processed to end.", None
        text = STATE_TEXT.get(run.state, run.state)
        tip = run.why or (f"Accepted revision {run.accepted}" if run.accepted else "")
        return text, tip, colours.state_colour("warning") if run.state == "stale" else None

    def _update_run(self, run_id: str) -> None:
        status = self.model.status
        run = None if status is None else status.runs.get(run_id)
        if run is None:
            return
        for item in self._items.get(run_id, []):
            self._fill_run(item, run)
        self._update_buttons()

    def _walk(self) -> Iterator[QTreeWidgetItem]:
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if item is None:
                continue
            yield item
            stack.extend(item.child(i) for i in range(item.childCount()))

    # Filters

    def _matches(self, run: RunStatus, groups: list[str]) -> bool:
        text = self.search.text().strip().lower()
        if text and not any(
            text in s.lower() for s in (run.run_id, run.label, *groups, *run.left_out_of)
        ):
            return False
        show = self.show_box.currentData()
        queued = self.model.queue.state(run.run_id)
        bundle = self.model.bundles.get(run.run_id)
        if show == "needed":
            return run.needs_processing or (queued is not None and queued[0] != "failed")
        if show == "problems":
            return (
                run.worst_qa == "error"
                or bundle in ("missing", "other copy")
                or (queued is not None and queued[0] == "failed")
            )
        return True

    def _filter(self) -> None:
        status = self.model.status
        if status is None:
            return
        filtering = bool(self.search.text().strip()) or self.show_box.currentData() != "all"

        def visit(item: QTreeWidgetItem, groups: list[str]) -> bool:
            data = item.data(0, ROLE)
            if isinstance(data, tuple) and data[0] == "run":
                run = status.runs.get(data[1])
                visible = run is not None and self._matches(run, groups)
            else:
                inner = [*groups, data[1]] if isinstance(data, tuple) else groups
                children = [
                    visit(child, inner)
                    for i in range(item.childCount())
                    if (child := item.child(i)) is not None
                ]
                visible = any(children) or not filtering
            item.setHidden(not visible)
            return visible

        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top is not None:
                visit(top, [])
        self._update_buttons()

    # Selection and actions

    def selected_runs(self) -> list[str]:
        """The selected runs, and the runs of the selected groups, in run-id order."""
        status = self.model.status
        out: set[str] = set()
        for item in self.tree.selectedItems():
            data = item.data(0, ROLE)
            if not isinstance(data, tuple):
                continue
            kind, key = data
            if kind == "run":
                out.add(key)
            elif kind == "group" and status is not None and key in status.groups:
                out.update(status.groups[key].members)
            elif kind == "material":
                out.update(self._runs_under(item))
        return sorted(out)

    def _runs_under(self, item: QTreeWidgetItem) -> set[str]:
        out: set[str] = set()
        for i in range(item.childCount()):
            child = item.child(i)
            if child is None:
                continue
            data = child.data(0, ROLE)
            if isinstance(data, tuple) and data[0] == "run" and not child.data(1, ROLE):
                out.add(data[1])
            out |= self._runs_under(child)
        return out

    def _update_buttons(self) -> None:
        status = self.model.status
        needed = self.model.needed()
        n = len(needed)
        self.process_needed_button.setText(
            f"Process {n} run{'s' if n != 1 else ''}" if needed else "Nothing to process"
        )
        self.process_needed_button.setEnabled(bool(needed))
        selected = len(self.selected_runs())
        self.process_selected_button.setText(
            f"Process {selected} selected" if selected else "Process selected"
        )
        self.process_selected_button.setEnabled(bool(selected))
        self.add_button.setEnabled(self.model.project is not None)
        if status is None:
            return
        missing = sum(1 for s in self.model.bundles.values() if s != "found")
        parts = [f"{len(status.runs)} runs", f"{len(needed)} to process"]
        if missing:
            parts.append(f"{missing} run folder{'s' if missing > 1 else ''} not found")
        self.footer.setText(" · ".join(parts))

    def _enter_pressed(self) -> None:
        item = self.tree.currentItem()
        if item is not None:
            self._double_clicked(item, 0)

    def _double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        data = item.data(0, ROLE)
        if isinstance(data, tuple) and data[0] == "run":
            self.openRequested.emit(data[1])

    def _context_menu(self, point: QPoint) -> None:
        item = self.tree.itemAt(point)
        if item is None:
            return
        menu = self.menu_for(item)
        if menu is not None:
            menu.exec(self.tree.viewport().mapToGlobal(point))

    def menu_for(self, item: QTreeWidgetItem) -> QMenu | None:
        """The right-click menu of a run or a group."""
        data: Any = item.data(0, ROLE)
        if not isinstance(data, tuple):
            return None
        kind, key = data
        menu = QMenu(self)
        if kind == "run":
            menu.addAction("Open", lambda: self.openRequested.emit(key))
            if self.model.queue.active(key):
                menu.addAction("Cancel", lambda: self.cancelRequested.emit([key]))
            else:
                menu.addAction("Process", lambda: self.processRequested.emit([key]))
            if self.model.bundles.get(key) in ("missing", "other copy"):
                menu.addAction("Find run folder…", lambda: self.findBundleRequested.emit(key))
        elif kind == "group":
            menu.addAction("Process what needs it", lambda: self.processNeededRequested.emit([key]))
            menu.addAction("Average", lambda: self.averageRequested.emit(key))
        else:
            return None
        return menu


__all__ = ["RunsPanel", "condition_label"]
