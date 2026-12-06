"""What the Compare workspace shows: the project's groups, their runs and averages.

The data are the accepted results: each run's accepted revision and each
group's accepted average. Averaging runs in this process (it takes a second);
leaving a run out or putting it back is a decision with a reason, saved in the
project file (:mod:`capa_analyze.project.groups`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal

from capa_analyze.app import groups as app_groups
from capa_analyze.app.groups import GroupOutcome, GroupResult
from capa_analyze.app.processing import current_result
from capa_analyze.app.settings import user_name
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.pipeline.group import METRICS
from capa_analyze.project import Group, GroupSet, Project

QUANTITIES = (
    ("mass", "Mass (g)", "mass_g", "mass_g_sem", 1.0),
    ("mlr", "MLR (kg/m²/s)", "mlr", "mlr_sem", 1.0),
    ("tc", "Back-face temperature (K)", "tc_back_1_k", "tc_combined_se_k", 1.0),
)
"""Plot: key, axis label, value column, band column of the average, display scale."""


@dataclass(frozen=True)
class Curve:
    """One curve to draw: time (s) and values per quantity, a label, and an optional band."""

    label: str
    time: NDArray[np.float64]
    values: dict[str, NDArray[np.float64]]
    band: dict[str, NDArray[np.float64]] | None = None


def _unit(unit: str) -> str:
    """A unit as the app writes it: m² rather than the m2 of the exported column names."""
    return unit.replace("m2", "m²")


class CompareModel(QObject):
    """View-model of the Compare workspace.

    Signals:
        changed: The project, its groups or their results changed.
    """

    changed = Signal()

    def __init__(self, review: RunModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.review = review
        review.resultChanged.connect(self.changed)

    @property
    def project(self) -> Project | None:
        """The open project."""
        return self.review.session.project

    def groups(self) -> GroupSet | None:
        """The project's groups, or None without a project."""
        project = self.project
        return None if project is None else project.groups()

    def accepted(self, run_id: str) -> str | None:
        """A run's accepted revision id, or None."""
        project = self.project
        return None if project is None else project.revisions(run_id).current()

    def average(self, group_id: str) -> GroupResult | None:
        """A group's accepted average, or None."""
        project = self.project
        return None if project is None else app_groups.current_group_result(project, group_id)

    def run_curve(self, run_id: str) -> Curve | None:
        """A run's accepted 1 s curves, or None when it has no accepted result."""
        project = self.project
        if project is None:
            return None
        result = current_result(project, run_id)
        if result is None or not result.has_mass:
            return None
        product = result.product
        values = {
            key: product[col].to_numpy().astype(float) * scale
            for key, _, col, _, scale in QUANTITIES
        }
        provider = result.revision.background.get("provider")
        label = f"{run_id} ({provider.replace('_', ' ')})" if provider else run_id
        return Curve(label, product["time_s"].to_numpy(), values)

    def group_curve(self, group_id: str) -> Curve | None:
        """A group's accepted mean with its band (``replicates.band`` standard errors)."""
        result = self.average(group_id)
        if result is None:
            return None
        table = result.average.to_frame()
        k = result.recipe.replicates.band
        values = {
            key: table[col].to_numpy().astype(float) * scale for key, _, col, _, scale in QUANTITIES
        }
        band = {
            key: k * table[se].to_numpy().astype(float) * scale
            for key, _, _, se, scale in QUANTITIES
        }
        return Curve(f"{group_id} (mean)", table["time_s"].to_numpy(), values, band)

    def statistics(self, group_id: str) -> tuple[list[str], list[list[str]]] | None:
        """The replicate statistics table of a group's average: header and rows."""
        result = self.average(group_id)
        if result is None:
            return None
        header = [
            "Run",
            *[f"{label} ({_unit(unit)})" if unit else label for _, label, unit in METRICS],
        ]
        rows: list[list[str]] = []
        for run in result.summary.get("runs", []):
            rows.append([str(run["run_id"]), *[_fmt(run.get(n)) for n, _, _ in METRICS]])
        stats = result.summary.get("statistics", {})
        for label, key in (("Mean", "mean"), ("Standard deviation", "sd"), ("n", "n")):
            rows.append([label, *[_fmt(stats.get(n, {}).get(key)) for n, _, _ in METRICS]])
        return header, rows

    def group(self, group_id: str) -> Group:
        """One group.

        Raises:
            CapaAnalyzeError: No project, or no such group.
        """
        project = self._project()
        return project.group(group_id)

    def _project(self) -> Project:
        project = self.project
        if project is None:
            raise CapaAnalyzeError("Open a project first.")
        return project

    def leave_out(self, group_id: str, run_id: str, reason: str | None = None) -> None:
        """Leave a run out of a group, with an optional reason.

        Raises:
            CapaAnalyzeError: No project, or not a member.
        """
        self._project().exclude(group_id, run_id, reason, user_name())
        self.changed.emit()

    def put_back(self, group_id: str, run_id: str, reason: str | None = None) -> None:
        """Put a run back into a group (or into it by hand).

        Raises:
            CapaAnalyzeError: No project, or an unknown run.
        """
        self._project().include(group_id, run_id, reason, user_name())
        self.changed.emit()

    def make_average(self, group_id: str) -> GroupOutcome:
        """Average a group from its members' accepted results and accept it.

        Raises:
            CapaAnalyzeError: A member has no accepted result, or no project.
        """
        outcome = app_groups.average(self._project(), group_id)
        self.changed.emit()
        return outcome


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


__all__ = ["QUANTITIES", "CompareModel", "Curve"]
