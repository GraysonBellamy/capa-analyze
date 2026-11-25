"""Process many runs, and a campaign: every run of some groups, then their averages.

:func:`process_runs` processes runs one after another in this process, or
``jobs`` at a time in worker processes (each with one BLAS thread), and
accepts each new revision unless someone accepted another meanwhile.

:func:`batch` takes groups: it processes each member whose accepted revision
was not made with the run's current recipe, this code version and the bundle
copy the project knows (``force`` processes them all), then averages each
group. One outcome per run and per group; nothing stops at the first failure.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from capa_analyze import __version__
from capa_analyze.app import processing
from capa_analyze.app.groups import GroupOutcome, average, is_current
from capa_analyze.app.jobs import UNEXPECTED, JobRunner, JobState
from capa_analyze.app.results import Result
from capa_analyze.app.settings import Settings
from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.project import Project

Say = Callable[[str, str], None]
"""``say(run_or_group_id, message)``: a progress line, one per stage of a run."""


@dataclass
class RunOutcome:
    """What happened to one run.

    Attributes:
        run_id: The run.
        state: ``processed``, ``current`` (left as it was) or ``failed``.
        outcome: The processing outcome when processed.
        error: Why it failed.
        detail: The full details (a traceback) when an unexpected error stopped it.
    """

    run_id: str
    state: str
    outcome: processing.Outcome | None = None
    error: str | None = None
    detail: str | None = None


def unexpected_error(exc: BaseException) -> str:
    """Why a run failed, for an error nothing expected (a fault in a library, say)."""
    text = str(exc).strip()
    first = text.splitlines()[0] if text else ""
    what = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    return f"an unexpected error stopped it ({what})"


@dataclass
class GroupLine:
    """What happened to one group.

    Attributes:
        group_id: The group.
        outcome: The average when it succeeded.
        error: Why it failed.
        skipped: Why it was not averaged (a group with no runs), when it was not.
    """

    group_id: str
    outcome: GroupOutcome | None = None
    error: str | None = None
    skipped: str | None = None


EMPTY_GROUP = "it has no runs, so it was not averaged"
"""Why a group with no members is skipped when every group is averaged."""


@dataclass
class BatchReport:
    """Every run's and group's outcome."""

    runs: list[RunOutcome] = field(default_factory=list)
    groups: list[GroupLine] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        """True when any run or group failed."""
        return any(r.state == "failed" for r in self.runs) or any(
            g.error is not None for g in self.groups
        )


def open_known_run(project: Project, run_id: str) -> Run:
    """Open a run the project knows from its last location, checking its seal.

    Raises:
        CapaAnalyzeError: The project does not know it, the bundle is not there,
            or it is another copy.
    """
    location = project.location(run_id)
    if location is None:
        raise CapaAnalyzeError(f"{run_id} is not a run of this project. Add its bundle first.")
    try:
        run = Run.open(location.path)
    except (CapaAnalyzeError, OSError) as exc:
        raise CapaAnalyzeError(
            f"The bundle of {run_id} is not at {location.path} ({exc}). Relink it."
        ) from exc
    if location.seal_digest and run.identity.seal_digest != location.seal_digest:
        raise CapaAnalyzeError(
            f"The bundle at {location.path} is not the copy of {run_id} this project saw (its "
            "seal differs)."
        )
    return run


class _Collect:
    def __init__(self) -> None:
        self.result: dict[str, Any] | None = None
        self.error: str | None = None
        self.detail: str | None = None

    def job_progress(self, done: int, total: int, message: str) -> None:
        pass

    def job_finished(self, result: dict[str, Any]) -> None:
        self.result = result

    def job_failed(self, message: str, detail: str) -> None:
        self.error = message
        self.detail = detail or None

    def job_cancelled(self) -> None:
        self.error = "cancelled"


def process_runs(
    project: Project,
    runs: list[Run],
    *,
    recipe_file: Path | None = None,
    specimens: Path | None = None,
    settings: Settings | None = None,
    jobs: int = 1,
    accept: bool = True,
    say: Say | None = None,
) -> list[RunOutcome]:
    """Process runs and accept each new revision; one outcome per run, in the order given.

    ``say`` hears each run's stages, then ``done (3 of 20)`` or ``failed (3 of 20)``
    as each run finishes.
    """
    settings = settings or Settings()
    finished = [0]

    def tell(run_id: str, message: str) -> None:
        if say is not None:
            say(run_id, message)

    def done(outcome: RunOutcome) -> RunOutcome:
        finished[0] += 1
        word = "done" if outcome.state == "processed" else "failed"
        tell(outcome.run_id, f"{word} ({finished[0]} of {len(runs)})")
        return outcome

    if jobs <= 1 or len(runs) <= 1:
        out = []
        stage: dict[str, str] = {}  # each run's stage last told
        for run in runs:
            try:
                recipe, _ = processing.run_recipe(project, run.run_id, recipe_file=recipe_file)
                expected = processing.cost(run, recipe, settings.ir_threads())
                if expected:
                    tell(
                        run.run_id,
                        f"IR passes, about {expected['seconds'] / 60:.0f} min on "
                        f"{expected['cores']} threads and "
                        f"{expected['memory_bytes'] / 2**30:.1f} GB of memory (reused if the "
                        "inputs have not changed)",
                    )

                def report(n: int, total: int, message: str, run_id: str = run.run_id) -> None:
                    # One line per stage: the pipeline repeats the stage's name on every tick.
                    # Its last stage, "Done", is said with the count below instead.
                    if stage.get(run_id) != message and message != "Done":
                        stage[run_id] = message
                        tell(run_id, message)

                outcome = processing.process(
                    run,
                    project,
                    recipe_file=recipe_file,
                    specimens=specimens,
                    settings=settings,
                    accept=accept,
                    report=report,
                )
                out.append(done(RunOutcome(run.run_id, "processed", outcome)))
            except (CapaAnalyzeError, OSError) as exc:
                out.append(done(RunOutcome(run.run_id, "failed", error=str(exc))))
            except Exception as exc:  # one bad run must not stop the others
                out.append(
                    done(
                        RunOutcome(
                            run.run_id,
                            "failed",
                            error=unexpected_error(exc),
                            detail=traceback.format_exc(),
                        )
                    )
                )
        return out
    return _parallel(project, runs, recipe_file, specimens, jobs, accept, tell, done)


def _parallel(
    project: Project,
    runs: list[Run],
    recipe_file: Path | None,
    specimens: Path | None,
    jobs: int,
    accept: bool,
    tell: Callable[[str, str], None],
    done: Callable[[RunOutcome], RunOutcome],
) -> list[RunOutcome]:
    runner = JobRunner()
    pending = list(runs)
    active: list[tuple[Run, Any, _Collect, str | None]] = []
    results: dict[str, RunOutcome] = {}
    while pending or active:
        while pending and len(active) < jobs:
            run = pending.pop(0)
            try:
                recipe, _ = processing.run_recipe(project, run.run_id, recipe_file=recipe_file)
                processing.require_capabilities(recipe)
            except CapaAnalyzeError as exc:
                results[run.run_id] = done(RunOutcome(run.run_id, "failed", error=str(exc)))
                continue
            project.add(run)
            expected = project.revisions(run.run_id).current()
            observer = _Collect()
            spec = processing.job_spec(run, project, specimens, recipe_file=recipe_file)
            tell(run.run_id, "processing in a worker process")
            handle = runner.submit(spec, observer)
            active.append((run, handle, observer, expected))
        if not active:
            break
        run, handle, observer, expected = active.pop(0)
        if handle.wait() != JobState.FINISHED or observer.result is None:
            error = observer.error or "the job failed"
            unexpected = error.startswith(UNEXPECTED)
            results[run.run_id] = done(
                RunOutcome(
                    run.run_id,
                    "failed",
                    error=error,
                    detail=observer.detail if unexpected else None,
                )
            )
            continue
        store = project.revisions(run.run_id)
        rev_id = observer.result["rev_id"]
        accepted, conflict = False, None
        if accept:
            try:
                store.accept(rev_id, expected)
                accepted = True
            except CapaAnalyzeError as exc:
                conflict = str(exc)
        outcome = processing.Outcome(Result(store.load(rev_id), run), accepted, conflict)
        results[run.run_id] = done(RunOutcome(run.run_id, "processed", outcome))
    return [results[run.run_id] for run in runs]


def batch(
    project: Project,
    groups: list[str] | None = None,
    *,
    recipe_file: Path | None = None,
    specimens: Path | None = None,
    settings: Settings | None = None,
    jobs: int = 1,
    force: bool = False,
    say: Say | None = None,
) -> BatchReport:
    """Process every run of the groups that needs it, then average each group.

    Args:
        project: The project.
        groups: Group ids; None for every group of the project.
        recipe_file: A recipe file instead of the project recipe.
        specimens: The specimen database folder (else the project's).
        settings: User settings.
        jobs: Runs processed at once (worker processes when more than one).
        force: Process every run, even those whose accepted result is current.
        say: Progress lines.

    Raises:
        ProjectError: A named group does not exist.
    """
    found = project.groups()
    chosen = [found.get(g) for g in groups] if groups else list(found.groups.values())
    report = BatchReport()
    run_ids = sorted({run_id for g in chosen for run_id in g.members})
    todo: list[Run] = []
    for run_id in run_ids:
        try:
            recipe, _ = processing.run_recipe(project, run_id, recipe_file=recipe_file)
            if not force and is_current(project, run_id, recipe, __version__):
                report.runs.append(RunOutcome(run_id, "current"))
                continue
            todo.append(open_known_run(project, run_id))
        except CapaAnalyzeError as exc:
            report.runs.append(RunOutcome(run_id, "failed", error=str(exc)))
    report.runs += process_runs(
        project,
        todo,
        recipe_file=recipe_file,
        specimens=specimens,
        settings=settings,
        jobs=jobs,
        say=say,
    )
    report.runs.sort(key=lambda r: r.run_id)
    for group in chosen:
        if not groups and not group.members:
            report.groups.append(GroupLine(group.id, skipped=EMPTY_GROUP))
            continue
        try:
            outcome = average(project, group.id)
            report.groups.append(GroupLine(group.id, outcome))
        except CapaAnalyzeError as exc:
            report.groups.append(GroupLine(group.id, error=str(exc)))
        except Exception as exc:  # one bad group must not stop the others
            report.groups.append(GroupLine(group.id, error=unexpected_error(exc)))
    return report


__all__ = [
    "EMPTY_GROUP",
    "BatchReport",
    "GroupLine",
    "RunOutcome",
    "batch",
    "open_known_run",
    "process_runs",
    "unexpected_error",
]
