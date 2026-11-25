"""Processing runs in a project: the recipe a run gets, the specimen database, accept.

Shared by the command line, the API and the GUI, so each of them processes a
run the same way:

1. the recipe is resolved from the defaults, the project recipe (or a recipe
   file) and the run's override file;
2. a recipe that needs a missing extra stops with a message;
3. the specimen database is the one named on the call, else the project's,
   else the user's default;
4. :func:`capa_analyze.pipeline.process.process_run` publishes a revision;
5. the revision is accepted unless someone accepted another one meanwhile.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capa_analyze.app import capabilities
from capa_analyze.app.jobs import JobSpec
from capa_analyze.app.results import Result
from capa_analyze.app.settings import Settings
from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, ConflictError, SpecimenError
from capa_analyze.methods.mass.smooth import SMOOTHERS
from capa_analyze.pipeline.process import Decisions, process_run
from capa_analyze.pipeline.recipe import Recipe, migrate, resolve, settle_background
from capa_analyze.pipeline.region_filter import available_filters, settle_filter
from capa_analyze.project import Project
from capa_analyze.specimens import SpecimenDatabase

Report = Callable[[int, int, str], None]


DEFAULT_DATABASE = 'Your default specimen database (set with "capa-analyze specimens use FOLDER")'
"""How messages name the database a user set as their default."""


def specimen_database(
    path: Path | str | None = None,
    project: Project | None = None,
    settings: Settings | None = None,
) -> SpecimenDatabase | None:
    """The specimen database to use: the one given, the project's, the user's, or None.

    Raises:
        SpecimenError: The named folder is not a specimen database. For the
            project's or the user's default, the message says which it was.
    """
    if path is not None:
        return SpecimenDatabase.open(Path(path))
    chosen: str | Path | None = None
    source = ""
    if project is not None and project.config.specimen_database:
        chosen, source = project.config.specimen_database, "This project's specimen database"
    elif settings is not None:
        chosen, source = settings.specimen_database(), DEFAULT_DATABASE
    if chosen is None:
        return None
    try:
        return SpecimenDatabase.open(Path(chosen))
    except SpecimenError as exc:
        raise SpecimenError(f"{source} cannot be used. {exc}") from exc


def specimen_database_path(
    project: Project | None, settings: Settings | None = None
) -> Path | None:
    """The specimen database folder runs are processed with: the project's, else the
    user's default, else None."""
    if project is not None and project.config.specimen_database:
        return Path(project.config.specimen_database)
    return None if settings is None else settings.specimen_database()


def run_recipe(
    project: Project | None,
    run_id: str,
    *,
    recipe_file: Path | None = None,
) -> tuple[Recipe, Decisions]:
    """The recipe a run is processed with, and who made its manual decisions.

    An ``auto`` background is made definite for the run: its latest imported
    band table, else the fraction table. Importing a band table so
    changes the run's recipe, and its result is then out of date.

    Args:
        project: The project (its recipe, the run's override file and imported
            band tables), or None.
        run_id: The run.
        recipe_file: A recipe file to use instead of the project recipe.

    Raises:
        CapaAnalyzeError: The recipe or a setting is not valid.
    """
    data: dict[str, Any] | None = None
    if recipe_file is not None:
        try:
            data = migrate(tomllib.loads(Path(recipe_file).read_text(encoding="utf-8")))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise CapaAnalyzeError(f"The recipe {recipe_file} cannot be read: {exc}") from exc
    elif project is not None:
        data = project.recipe_data()
    settings: dict[str, Any] = {}
    decisions = Decisions()
    if project is not None:
        overrides, _ = project.overrides.load(run_id)
        if overrides is not None:
            settings = overrides.recipe_settings()
            roi = overrides.ir.roi
            window = overrides.exposure.manual
            decisions = Decisions(
                roi=None if roi is None else _who(roi.author, roi.reason),
                exposure=None if window is None else _who(window.author, window.reason),
            )
    tables = [] if project is None else [i.ref for i in project.inputs(run_id).list()]
    filters = available_filters(project.filters_dir if project is not None else None)
    recipe = settle_filter(settle_background(resolve(data, settings), tables), filters)
    return recipe, decisions


def _who(author: str, reason: str | None) -> str:
    """``"author: reason"``, or just the author when no reason was given."""
    return f"{author}: {reason}" if reason else author


def require_capabilities(recipe: Recipe) -> None:
    """Stop with a message when the recipe needs an extra this install lacks.

    Raises:
        MissingCapabilityError: It does.
    """
    if recipe.mass.smooth.uncertainty == "bayes":
        raise CapaAnalyzeError(
            "The Bayesian mass fit is not available. Use mass.smooth.uncertainty = "
            '"analytic"; its band is widened for the balance\'s correlated noise.'
        )
    needed = SMOOTHERS[recipe.mass.smooth.smoother].capability
    if needed is not None:
        capabilities.require(needed)


IR_SECONDS_PER_FRAME = 0.0017
"""The overview pass, per timed frame on one core (RO-70: 165 s)."""
STATS_SECONDS_PER_FRAME = 0.002
"""Reading a frame and the region's statistics, per frame on one core (RO-70)."""
PIXEL_SECONDS_PER_FRAME = 0.0025
"""Pixel temperatures at 2 Hz, per timed frame of the record on one core (RO-70: about
30 s on 8 threads)."""
MC_SECONDS_PER_FRAME_DRAW = 0.0055 / 800
"""Monte Carlo, per frame and draw on one core (RO-70: 520 s for 800 draws)."""


def cost(run: Run, recipe: Recipe, threads: int = 1) -> dict[str, Any] | None:
    """Expected time and memory of the run's IR stages when they take over a minute.

    The figures come from RO-70 (95 154 frames) on a development laptop; reused keyed
    products cost nothing, so this is the cost of a first processing.
    """
    if not recipe.ir.temperature:
        return None
    try:
        cam = run.camera(recipe.ir.camera)
        frames = len(cam.clock())
    except (CapaAnalyzeError, KeyError):
        return None
    t = max(1, threads)
    seconds = frames * (IR_SECONDS_PER_FRAME + STATS_SECONDS_PER_FRAME / t)
    if recipe.ir.radiometry.quantity == "mean_pixel_temperature":
        seconds += frames * PIXEL_SECONDS_PER_FRAME / t
    memory = 512 * 2**20
    if recipe.ir.uncertainty.method == "montecarlo":
        draws = recipe.ir.uncertainty.draws
        seconds += frames * draws * MC_SECONDS_PER_FRAME_DRAW / t
        memory += draws * frames * 8
    if seconds < 60:
        return None
    return {"seconds": round(seconds), "memory_bytes": int(memory), "cores": t}


def job_spec(
    run: Run,
    project: Project,
    specimens: Path | str | None = None,
    *,
    recipe_file: Path | None = None,
    block: int = 64,
) -> JobSpec:
    """The worker job that processes a run in a project (task ``process``).

    The worker resolves the recipe itself from the project and the run's
    override file, so it processes what is saved, and checks that the bundle is
    the copy opened here. The new revision is not accepted by the job.
    """
    params = {
        "bundle": str(run.path),
        "project": str(project.root),
        "seal_digest": run.identity.seal_digest,
        "recipe_file": None if recipe_file is None else str(recipe_file),
        "specimens": None if specimens is None else str(specimens),
        "block": block,
    }
    return JobSpec("process", params, f"Processing {run.run_id}")


@dataclass(frozen=True)
class Outcome:
    """A processed run.

    Attributes:
        result: The new revision.
        accepted: True when it became the run's accepted revision.
        conflict: Why it was not accepted, or None.
    """

    result: Result
    accepted: bool
    conflict: str | None


def process(
    run: Run,
    project: Project,
    *,
    recipe_file: Path | None = None,
    recipe: Recipe | None = None,
    specimens: SpecimenDatabase | Path | str | None = None,
    settings: Settings | None = None,
    accept: bool = True,
    report: Report | None = None,
    cancelled: Callable[[], bool] | None = None,
    threads: int | None = None,
) -> Outcome:
    """Process one run in a project and publish (and by default accept) a revision.

    Args:
        run: The run.
        project: Where results are kept.
        recipe_file: A recipe file to use instead of the project recipe.
        recipe: A complete recipe to use as is (ignores ``recipe_file``).
        specimens: The specimen database or its folder (else the project's, else the user's).
        settings: User settings, for the default specimen database.
        accept: Accept the new revision when nobody accepted another meanwhile.
        report: Progress callback.
        cancelled: Polled between steps.
        threads: Threads for the IR passes (else the user setting).

    Raises:
        MissingCapabilityError: The recipe needs an extra this install lacks.
        CapaAnalyzeError: Processing failed; the message names the remedy.
    """
    decisions = Decisions()
    if recipe is None:
        recipe, decisions = run_recipe(project, run.run_id, recipe_file=recipe_file)
    require_capabilities(recipe)
    database = (
        specimens
        if isinstance(specimens, SpecimenDatabase)
        else specimen_database(specimens, project, settings)
    )
    project.add(run)
    store = project.revisions(run.run_id)
    expected = store.current()
    revision = process_run(
        run,
        recipe,
        store,
        project.products(run.run_id),
        specimens=database,
        decisions=decisions,
        cache_dir=project.cache_dir,
        report=report,
        cancelled=cancelled,
        inputs=project.inputs(run.run_id),
        registry=project.registry(),
        threads=threads or (settings or Settings()).ir_threads(),
    )
    accepted, conflict = False, None
    if accept:
        try:
            store.accept(revision.rev_id, expected)
            accepted = True
        except ConflictError as exc:
            conflict = str(exc)
    return Outcome(Result(revision, run), accepted, conflict)


def current_result(project: Project, run: Run | str) -> Result | None:
    """The accepted revision of a run as a :class:`Result`, or None."""
    run_id = run if isinstance(run, str) else run.run_id
    store = project.revisions(run_id)
    rev = store.current()
    if rev is None:
        return None
    return Result(store.load(rev), None if isinstance(run, str) else run)
