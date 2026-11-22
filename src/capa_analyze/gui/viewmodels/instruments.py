"""View-model of the Instruments workspace: the instrument registry a project uses.

The registry is the open project's own (``capa-project.toml`` names it), else
the package's snapshot, which is shown read only. Changes go through
``app.instruments``: a new entry from a file, or a new ``applies_from`` or
description of an existing one with a reason; before a date is saved the
project's runs whose entry would change are listed.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from capa_analyze.app import instruments as app_instruments
from capa_analyze.app.inputs import registry_rows
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.instrument import BUILTIN, LoadedEntry, Registry


class InstrumentsModel(QObject):
    """State and actions of the Instruments workspace.

    Signals:
        changed: The registry or its entries changed; redraw.
    """

    changed = Signal()

    def __init__(self, review: RunModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.review = review
        review.resultChanged.connect(self.changed)

    @property
    def project(self) -> Any:
        """The open project, or None."""
        return self.review.session.project

    def registry(self) -> Registry:
        """The registry the open project uses, else the package's snapshot."""
        project = self.project
        return project.registry() if project is not None else Registry.builtin()

    @property
    def writable(self) -> bool:
        """False for the package's snapshot, which is never written."""
        return self.registry().root.resolve() != BUILTIN.resolve()

    def rows(self) -> list[dict[str, Any]]:
        """One row per entry: id, kind, dates, digest, file, description."""
        return registry_rows(self.registry())

    def entry(self, entry_id: str) -> LoadedEntry:
        """One entry."""
        return self.registry().get(entry_id)

    def text(self, entry_id: str) -> str:
        """An entry's file as written."""
        return self.entry(entry_id).path.read_text(encoding="utf-8")

    def problems(self) -> list[str]:
        """The registry's own problems and those of each project run date's set."""
        reg = self.registry()
        out = list(reg.check())
        if self.project is not None:
            for day in sorted(set(app_instruments.run_dates(self.project).values())):
                try:
                    found = reg.resolve(day).problems()
                except CapaAnalyzeError as exc:
                    found = [str(exc)]
                out += [f"Runs on {day.isoformat()}: {p}" for p in found]
        return out

    def affected(self, entry_id: str, applies_from: date) -> list[app_instruments.AffectedRun]:
        """The project's runs whose entry would change with this date."""
        if self.project is None:
            return []
        return app_instruments.affected_runs(self.project, self.registry(), entry_id, applies_from)

    def _require_writable(self) -> Path:
        if not self.writable:
            raise CapaAnalyzeError(
                "This is the package's own registry, which is never changed. Make one for the "
                "project first."
            )
        return self.registry().root

    def save(
        self, entry_id: str, *, applies_from: date, description: str, reason: str | None = None
    ) -> LoadedEntry:
        """Save a new date or description of an entry."""
        root = self._require_writable()
        saved = app_instruments.change_entry(
            root, entry_id, reason=reason, applies_from=applies_from, description=description
        )
        self.changed.emit()
        return saved

    def add_file(self, path: Path) -> LoadedEntry:
        """Add an entry written by a workflow elsewhere."""
        root = self._require_writable()
        added = app_instruments.add_entry_file(root, path)
        self.changed.emit()
        return added

    def make_project_registry(self) -> Registry:
        """Give the open project its own copy of the package's registry."""
        if self.project is None:
            raise CapaAnalyzeError("Open a project first.")
        if self.project.registry_path is not None:
            raise CapaAnalyzeError(
                f"The project already has a registry: {self.project.registry_path}"
            )
        reg = app_instruments.make_project_registry(self.project)
        self.changed.emit()
        return reg


__all__ = ["InstrumentsModel"]
