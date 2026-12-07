"""What the Export workspace offers: targets, the choices, the preview and the job.

A target is the open run or one of the project's groups, at its accepted
result. An export is what to write (data tables, and other items such as
plots) and the formats of the data (:mod:`capa_analyze.export.items`). The
preview lists the files before anything is written. Writing runs in a worker
process, so a long export (the video) leaves the window free and can be
cancelled. The last choice is remembered for runs and for groups.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from capa_analyze.app import exports
from capa_analyze.app.jobs import JobHandle, JobSpec
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.plan import PlannedFile
from capa_analyze.gui import names
from capa_analyze.gui.jobs import QtJobObserver
from capa_analyze.gui.viewmodels.run import RunModel


@dataclass(frozen=True)
class Choice:
    """One thing the workspace offers.

    Attributes:
        key: Its name in scripts (``results``, ``csv``, ``plots``, ...).
        title: Its name on screen.
        hint: A few words beside the title.
        detail: What it holds, shown when pointing at it.
    """

    key: str
    title: str
    hint: str
    detail: str


DATA_CHOICES = {
    "run": (
        Choice(
            "results",
            "Results",
            "one row per second",
            "Time, mass, mass loss rate and back-face temperature with their uncertainty, "
            "and the wall and heater temperatures. The CSV file, <run>_detailed.csv, is "
            "the one the Pyrolysis.jl scripts read.",
        ),
        Choice(
            "balance",
            "Balance",
            "every balance reading",
            "Every balance reading during the exposure, with the smoothed mass, the residual "
            "and the mass loss rate at that reading.",
        ),
        Choice(
            "ir_frames",
            "IR frames",
            "one row per IR frame",
            "The signal and temperature of the filtered region in each IR frame, with the "
            "uncertainty parts. The images are not included.",
        ),
        Choice(
            "cavity_bands",
            "Cavity bands",
            "one row per second",
            "Each surface of the cavity under the painted face as the IR camera reads it: "
            "the insulation bore wall, insulation underside, pedestal bore wall, and pedestal "
            "underside, with each one's coldest and hottest sector.",
        ),
    ),
    "group": (
        Choice(
            "average",
            "Average",
            "one row per second",
            "Mean mass, mass loss rate and back-face temperature across the runs, with "
            "standard errors and how many runs each second has. The CSV file, averaged.csv, "
            "is the one the Pyrolysis.jl scripts read.",
        ),
    ),
}
"""The data tables of a run and of a group."""

FORMAT_CHOICES = (
    Choice(
        "excel",
        "Excel",
        "",
        "One workbook: a sheet per table, with Summary, QA, and Columns (what each column means).",
    ),
    Choice("csv", "CSV", "", "One file per table."),
    Choice("parquet", "Parquet", "", "One file per table, with the provenance stored inside."),
)
"""The formats of the data; every format holds the same columns."""

ALSO_CHOICES = {
    "run": (
        Choice(
            "plots",
            "Plots",
            "PDF, PNG",
            "Mass, mass loss rate and back-face temperature with their bands.",
        ),
        Choice(
            "report",
            "Report",
            "PDF, HTML",
            "One page: the run, its specimen, key results, QA findings and the plots.",
        ),
        Choice(
            "ir_maps",
            "IR temperature maps",
            "PNG, CSV",
            "The temperature of every pixel at the start of exposure, peak mass loss rate, "
            "peak back-face temperature and end of exposure; and the mean temperature in "
            "rings out from the region's centre.",
        ),
        Choice(
            "video",
            "Video",
            "MP4 · takes several minutes",
            "Visible video, IR image, and the mass loss rate and back-face temperature "
            "curves side by side, 1920 × 1080.",
        ),
        Choice(
            "band_table",
            "Band table",
            "NPZ",
            "The run's camera-band table in the band-table format, for another project or "
            "the research code.",
        ),
        Choice(
            "tsurr",
            "Back boundary T_surr",
            "CSV",
            "The surroundings temperature the coupon's back face sees through the run, with "
            "its provisional range, for an inverse model.",
        ),
    ),
    "group": (
        Choice(
            "plots",
            "Plots",
            "PDF, PNG",
            "Each run in grey with the mean and its band, for mass, mass loss rate and "
            "back-face temperature.",
        ),
        Choice(
            "report",
            "Report",
            "PDF, HTML",
            "One page: each run's results with mean and standard deviation, runs left out "
            "and why, QA findings and the plots.",
        ),
    ),
}
"""The other items of a run and of a group."""

UNAVAILABLE = {
    "results": "This result has no results; process the run.",
    "balance": "This result has no balance readings; process the run again.",
    "ir_frames": "This run has no IR data.",
    "ir_maps": "This run has no IR data.",
    "cavity_bands": "This result has no cavity bands; process the run again.",
    "band_table": "This result has no camera-band table; process the run again.",
    "tsurr": "This result has no back boundary T_surr (coupon runs); process the run again.",
    "plots": "This result has no results; process the run.",
    "report": "This result has no results; process the run.",
    "video": "This result has no results; process the run.",
    "average": "This group has no average; average it on the Compare tab.",
}
"""Why a choice is greyed out."""

DEFAULTS = {
    "run": {"data": ["results"], "formats": ["excel", "csv"], "also": ["plots"]},
    "group": {"data": ["average"], "formats": ["excel", "csv"], "also": ["plots"]},
}
"""What is ticked the first time."""


class ExportModel(QObject):
    """View-model of the Export workspace.

    Signals:
        changed: The project, the open run or the results changed.
        started: An export job started.
        progress: ``(done, total, message)`` of the job.
        finished: The files written.
        failed: Why the job failed.
    """

    changed = Signal()
    started = Signal()
    progress = Signal(object, object, str)
    finished = Signal(list)
    failed = Signal(str)

    def __init__(self, review: RunModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.review = review
        self.job: JobHandle | None = None
        self._observer: QtJobObserver | None = None
        review.resultChanged.connect(self.changed)
        review.runOpened.connect(self.changed)

    def targets(self) -> list[tuple[exports.Target, str]]:
        """``(target, label)``: the open run first, then the project's groups."""
        session = self.review.session
        project = session.project
        if project is None:
            return []
        out: list[tuple[exports.Target, str]] = []
        if session.run is not None:
            run_id = session.run.run_id
            out.append((exports.Target("run", run_id), f"Run {names.run_name(project, run_id)}"))
        for group_id, group in project.groups().groups.items():
            out.append(
                (
                    exports.Target("group", group_id),
                    f"Group {names.group_name(group_id, group.rule)}",
                )
            )
        return out

    @staticmethod
    def data_choices(kind: str) -> tuple[Choice, ...]:
        """The data tables of a run or a group."""
        return DATA_CHOICES[kind]

    @staticmethod
    def format_choices() -> tuple[Choice, ...]:
        """The formats of the data."""
        return FORMAT_CHOICES

    @staticmethod
    def also_choices(kind: str) -> tuple[Choice, ...]:
        """The other items of a run or a group."""
        return ALSO_CHOICES[kind]

    def available(self, target: exports.Target) -> set[str]:
        """The tables and items the target's result can export."""
        project = self.review.session.project
        return set() if project is None else exports.available(project, target)

    def last_choice(self, kind: str) -> dict[str, list[str]]:
        """What was ticked last time for a run or a group, or the defaults."""
        return self.review.session.settings.export_choice(kind) or DEFAULTS[kind]

    def remember(self, kind: str, data: list[str], formats: list[str], also: list[str]) -> None:
        """Keep what is ticked for the next time."""
        self.review.session.settings.set_export_choice(kind, data, formats, also)

    def default_folder(self, target: exports.Target) -> Path | None:
        """Where the files go by default."""
        project = self.review.session.project
        return None if project is None else exports.default_folder(project, target)

    def plan(
        self, target: exports.Target, data: list[str], formats: list[str], also: list[str]
    ) -> list[PlannedFile]:
        """The files the export will write.

        Raises:
            CapaAnalyzeError: No project, no accepted result, or nothing chosen.
        """
        project = self.review.session.project
        if project is None:
            raise CapaAnalyzeError("Open a project first.")
        return exports.plan(project, target, data, formats, also)

    @property
    def busy(self) -> bool:
        """True while an export job runs."""
        return self.job is not None and not self.job.done

    def export(
        self,
        target: exports.Target,
        data: list[str],
        formats: list[str],
        also: list[str],
        folder: Path,
    ) -> None:
        """Start writing the exports in a worker process.

        Raises:
            CapaAnalyzeError: No project, nothing chosen, or an export already running.
        """
        project = self.review.session.project
        if project is None:
            raise CapaAnalyzeError("Open a project first.")
        if not data and not also:
            raise CapaAnalyzeError("Choose something to export.")
        if self.busy:
            raise CapaAnalyzeError("An export is already running.")
        observer = QtJobObserver(self)
        observer.progress.connect(self.progress)
        observer.finished.connect(lambda result: self.finished.emit(list(result["files"])))
        observer.failed.connect(lambda message, _detail: self.failed.emit(message))
        observer.cancelled.connect(lambda: self.failed.emit("Cancelled."))
        self._observer = observer
        params: dict[str, Any] = {
            "project": str(project.root),
            "kind": target.kind,
            "id": target.id,
            "rev_id": target.rev_id,
            "data": list(data),
            "formats": list(formats),
            "also": list(also),
            "folder": str(folder),
        }
        spec = JobSpec("export", params, f"Export {target.id}")
        self.job = self.review.session.runner.submit(spec, observer)
        self.started.emit()

    def cancel(self) -> None:
        """Ask the export job to stop."""
        if self.job is not None:
            self.job.cancel()


__all__ = [
    "ALSO_CHOICES",
    "DATA_CHOICES",
    "DEFAULTS",
    "FORMAT_CHOICES",
    "UNAVAILABLE",
    "Choice",
    "ExportModel",
]
