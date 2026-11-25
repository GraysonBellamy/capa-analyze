"""``process``, ``accept``, ``revisions``, ``export`` and ``recipe``: results from the
command line.

Results live in a project folder, named with ``--project``; no command depends
on the current directory. Runs are given as bundle folders, or as run ids or
sample ids the project already knows.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Annotated, Any

import typer

from capa_analyze.app import capabilities, processing
from capa_analyze.app.batch import process_runs
from capa_analyze.app.exports import existing_files
from capa_analyze.app.groups import GroupResult
from capa_analyze.app.results import Result
from capa_analyze.app.settings import Settings
from capa_analyze.bundle import Run
from capa_analyze.cli import common
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export import ALSO, DATA, DEFAULT_DATA, FORMATS
from capa_analyze.export.group import file_stem
from capa_analyze.export.video import VideoSettings
from capa_analyze.pipeline.recipe import (
    Recipe,
    diff,
    diff_text,
    migrate,
    obsolete_keys,
    resolve,
)
from capa_analyze.project import Project

ProjectOpt = common.ProjectOpt
JsonOpt = Annotated[
    bool, typer.Option("--json", help="Print the result as JSON for scripts.", metavar="")
]


_fail = common.fail


def _open_run(project: Project, value: str) -> Run:
    """A bundle folder, or a run the project knows by its run id or its sample id."""
    path = Path(value)
    if (path / "manifest.json").is_file():
        return Run.open(path)
    run_id = common.find_run_id(project, value)
    location = None if run_id is None else project.location(run_id)
    if run_id is None or location is None:
        raise CapaAnalyzeError(
            f"{value} is neither a bundle folder nor a run this project knows (by run id or "
            "sample id). Give the bundle folder."
        )
    run = Run.open(location.path)
    if location.seal_digest and run.identity.seal_digest != location.seal_digest:
        raise CapaAnalyzeError(
            f"The bundle at {location.path} is not the copy of {run_id} this project saw (its "
            "seal differs). Give the bundle folder."
        )
    return run


def _line(run_id: str, outcome: processing.Outcome) -> dict[str, Any]:
    summary = outcome.result.summary
    return {
        "run_id": run_id,
        "revision": outcome.result.rev_id,
        "accepted": outcome.accepted,
        "conflict": outcome.conflict,
        "peak_mlr_kg_m2_s": summary.get("peak_mlr_kg_m2_s"),
        "peak_mlr_time_s": summary.get("peak_mlr_time_s"),
        "total_mass_loss_g": summary.get("total_mass_loss_g"),
        "closure_error_g": summary.get("closure_error_g"),
        "smoother": summary.get("fit", {}).get("smoother"),
        "fit_reused": summary.get("fit", {}).get("reused"),
        "worst_qa": outcome.result.qa.worst,
        "qa": list(outcome.result.qa.codes),
    }


def process(
    runs: Annotated[
        list[str],
        typer.Argument(help="Bundle folders, or run ids or sample ids the project knows."),
    ],
    project: ProjectOpt,
    recipe: Annotated[
        Path | None, typer.Option("--recipe", help="A recipe file instead of the project recipe.")
    ] = None,
    specimens: Annotated[
        Path | None,
        typer.Option("--specimens", help="Specimen database folder (default: the project's)."),
    ] = None,
    jobs: Annotated[int, typer.Option("--jobs", "-j", min=1, help="Runs processed at once.")] = 1,
    accept: Annotated[
        bool, typer.Option("--accept/--no-accept", help="Accept each new revision.", metavar="")
    ] = True,
    quiet: common.QuietOpt = False,
    as_json: JsonOpt = False,
) -> None:
    """Process runs: exposure, mass, mass loss rate; publish a revision for each.

    Every run given is processed again, even when nothing changed, and each one
    gets a new revision, accepted unless --no-accept is given. "capa-analyze
    batch" processes only the runs whose accepted result is out of date.

    Each run is added to the project first, even one that then fails; "capa-analyze
    project remove" takes such a run out again.

    Progress goes to stderr, a line per stage and one as each run finishes; the
    results go to stdout. Exits non-zero if any run failed.

    Example:

        capa-analyze process RO-70 RO-71 -p ~/capa-analysis
    """
    try:
        proj = Project.open(project)
        common.check_before_processing(proj, recipe)
        opened = [_open_run(proj, value) for value in runs]
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    say = common.progress_lines(quiet, as_json)

    outcomes = process_runs(
        proj,
        opened,
        recipe_file=recipe,
        specimens=specimens,
        settings=Settings(),
        jobs=jobs,
        accept=accept,
        say=say,
    )
    results: list[dict[str, Any]] = [
        _line(o.run_id, o.outcome)
        if o.outcome is not None
        else {"run_id": o.run_id, "error": o.error}
        for o in outcomes
    ]
    details = {o.run_id: o.detail for o in outcomes}
    failed = any(o.state == "failed" for o in outcomes)
    if as_json:
        typer.echo(json.dumps(results, indent=2, default=str))
    else:
        for r in results:
            if "error" in r:
                run_id = str(r["run_id"])
                common.say_failed(run_id, r["error"], details.get(run_id))
                continue
            state = common.accepted_text(r["accepted"], r["conflict"])
            peak = r["peak_mlr_kg_m2_s"]
            typer.echo(
                f"{r['run_id']}: new revision {r['revision']} {state}; peak MLR "
                f"{peak:.5f} kg/m²/s at {r['peak_mlr_time_s']:.0f} s of exposure; total loss "
                f"{r['total_mass_loss_g']:.3f} g; {common.findings_text(r['worst_qa'], r['qa'])}"
            )
    if failed:
        raise typer.Exit(code=1)


def accept(
    run: Annotated[str, typer.Argument(help="Bundle folder, run id or sample id.")],
    revision: Annotated[
        str, typer.Argument(help='The revision to accept; "capa-analyze revisions" lists them.')
    ],
    project: ProjectOpt,
) -> None:
    """Make a revision the run's accepted result.

    Example:

        capa-analyze accept RO-70 2026-11-25T141440_0160d3 -p ~/capa-analysis
    """
    try:
        proj = Project.open(project)
        run_id = common.known_run_id(proj, run)
        store = proj.revisions(run_id)
        store.accept(common.known_revision(proj, run_id, revision), store.current())
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"{run_id}: revision {revision} accepted")


def revisions(
    run: Annotated[str, typer.Argument(help="Bundle folder, run id or sample id.")],
    project: ProjectOpt,
    as_json: JsonOpt = False,
) -> None:
    """List a run's revisions, oldest first, with their findings and which is accepted.

    Example:

        capa-analyze revisions RO-70 -p ~/capa-analysis
    """
    try:
        proj = Project.open(project)
        run_id = common.known_run_id(proj, run)
        store = proj.revisions(run_id)
        current = store.current()
        lines: list[dict[str, Any]] = []
        for rev_id in store.ids():
            result = Result(store.load(rev_id), None)
            lines.append(
                {
                    "revision": rev_id,
                    "created_utc": result.revision.manifest.get("created_utc"),
                    "accepted": rev_id == current,
                    "worst_qa": result.qa.worst,
                    "qa": list(result.qa.codes),
                    "peak_mlr_kg_m2_s": result.summary.get("peak_mlr_kg_m2_s"),
                }
            )
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    # Ids made in the same second differ only in a random suffix: order by time made.
    lines.sort(key=lambda line: (str(line["created_utc"] or ""), line["revision"]))
    if as_json:
        typer.echo(json.dumps({"run_id": run_id, "revisions": lines}, indent=2))
        return
    if not lines:
        typer.echo(f"{run_id} has no revisions yet; process it first.")
        return
    n = len(lines)
    typer.echo(f"{run_id}: {n} revision{'s' if n != 1 else ''}, oldest first")
    for line in lines:
        peak = line["peak_mlr_kg_m2_s"]
        peak_text = "" if peak is None else f"  peak MLR {peak:.5f} kg/m²/s"
        mark = "  (accepted)" if line["accepted"] else ""
        typer.echo(
            f"  {line['revision']}{peak_text}  "
            f"{common.findings_text(line['worst_qa'], line['qa'])}{mark}"
        )


def export(
    target: Annotated[
        str,
        typer.Argument(help="Bundle folder, run id, sample id, or group id (red_oak/25kW_21O2)."),
    ],
    project: ProjectOpt,
    data: Annotated[
        str | None,
        typer.Option(
            "--data",
            help=f"Comma-separated tables. Runs: {', '.join(DATA['run'])}. "
            f"Groups: {', '.join(DATA['group'])}. "
            "Default: results (a group: average) unless --also is given.",
        ),
    ] = None,
    formats: Annotated[
        str | None,
        typer.Option(
            "--formats",
            help=f"Comma-separated formats of the tables: {', '.join(FORMATS)}. "
            "Every format holds the same columns. Default: excel,csv (csv alone when Excel "
            "support is not installed).",
            show_default=False,
        ),
    ] = None,
    also: Annotated[
        str,
        typer.Option(
            "--also",
            help=f"Comma-separated other items. Runs: {', '.join(ALSO['run'])}. "
            f"Groups: {', '.join(ALSO['group'])}.",
        ),
    ] = "",
    revision: Annotated[
        str | None, typer.Option("--revision", help="Revision to export (default: accepted).")
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Folder (default: the project's exports/<run or group>)."),
    ] = None,
    video_start: Annotated[
        float | None,
        typer.Option("--video-start", help="Composite video: first exposure second (default -10)."),
    ] = None,
    video_end: Annotated[
        float | None,
        typer.Option("--video-end", help="Composite video: last exposure second (default: end)."),
    ] = None,
    video_speed: Annotated[
        float, typer.Option("--video-speed", min=0.01, help="Composite video: 1 is real time.")
    ] = 1.0,
    quiet: common.QuietOpt = False,
    as_json: JsonOpt = False,
) -> None:
    """Write a run's or a group's accepted (or a named) revision: tables, plots, reports.

    With neither ``--data`` nor ``--also``, the results (a group: the average) as
    Excel and CSV. The video
    (``--also video``) renders the whole recording in real time by default, which
    takes about 27 min for a 45 min run; ``--video-start``, ``--video-end`` and
    ``--video-speed`` render a window or a time-lapse. Files of the same name in
    the folder are replaced, and each one replaced is marked so.

    Examples:

        capa-analyze export RO-70 -p ~/capa-analysis
        capa-analyze export red_oak/25kW_21O2 -p ~/capa-analysis --also plots,report
    """

    def split(value: str) -> list[str]:
        return [n.strip() for n in value.split(",") if n.strip() and n.strip() != "none"]

    chosen_formats, chosen_also = split(formats or "excel,csv"), split(also)
    excel_note = None
    if formats is None and not capabilities.has("excel"):
        chosen_formats = [f for f in chosen_formats if f != "excel"]
        excel_note = (
            "Excel support is not installed, so the tables were written as CSV only. "
            + capabilities.remedy("excel")
        )

    def default_tables(kind: str) -> list[str]:
        return [] if chosen_also else list(DEFAULT_DATA[kind])

    before: set[Path] = set()
    try:
        proj = Project.open(project)
        run_id = common.find_run_id(proj, target)
        if run_id is None and target not in proj.groups().groups:
            raise CapaAnalyzeError(
                f"{target} is not a bundle folder, a run of this project (by run id or sample "
                'id) or one of its groups. "capa-analyze project status" lists them.'
            )
        if run_id is not None:
            opened = _open_run(proj, target)
            store = proj.revisions(opened.run_id)
            rev_id = revision or store.current()
            if rev_id is None:
                raise CapaAnalyzeError(
                    f"{opened.run_id} has no accepted revision; process it first."
                )
            common.known_revision(proj, opened.run_id, rev_id)
            result = Result(store.load(rev_id), opened)
            folder = out or proj.exports_dir / opened.run_id
            settings = VideoSettings(speed=video_speed, start_s=video_start, end_s=video_end)
            tables = split(data) if data is not None else default_tables("run")
            before = existing_files(folder)
            files = result.export(
                folder,
                tables,
                chosen_formats,
                chosen_also,
                video=settings,
                report=common.step_progress(quiet, as_json),
            )
            written = [str(p) for p in files]
        else:
            group = proj.group(target)
            store = proj.group_revisions(group.id)
            rev_id = revision or store.current()
            if rev_id is None:
                raise CapaAnalyzeError(f"Group {group.id} has no average yet; run average first.")
            group_result = GroupResult(store.load(rev_id), proj)
            folder = out or proj.exports_dir / file_stem(group.id)
            tables = split(data) if data is not None else default_tables("group")
            before = existing_files(folder)
            files = group_result.export(folder, tables, chosen_formats, chosen_also)
            written = [str(p) for p in files]
    except (CapaAnalyzeError, OSError, ValueError) as exc:
        raise _fail(exc) from exc
    replaced = [p for p in written if Path(p) in before]
    if as_json:
        report: dict[str, Any] = {"revision": rev_id, "files": written, "replaced": replaced}
        if excel_note is not None:
            report["note"] = excel_note
        typer.echo(json.dumps(report, indent=2))
        return
    if excel_note is not None:
        typer.echo(excel_note, err=True)
    for path in written:
        typer.echo(f"{path}  (replaced)" if path in replaced else path)
    if replaced:
        n = len(replaced)
        typer.echo(f"{n} file{'s' if n != 1 else ''} replaced an earlier export of the same name.")


recipe_app = typer.Typer(
    rich_markup_mode="markdown",
    help="Create, show, check and compare recipes.",
    no_args_is_help=True,
)


def _recipe_data(path: Path) -> dict[str, Any]:
    try:
        return migrate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CapaAnalyzeError(f"{path} cannot be read: {exc}") from exc


def _named(value: str) -> Recipe:
    """A recipe from a file, or ``default`` for the defaults."""
    if value == "default":
        return resolve()
    if value.startswith("preset:"):
        raise CapaAnalyzeError(
            f"There are no presets; compare with 'default' or a recipe file instead of {value}."
        )
    return resolve(_recipe_data(Path(value)))


@recipe_app.command("init")
def recipe_init(
    project: ProjectOpt,
    force: Annotated[
        bool, typer.Option("--force", help="Replace an existing recipe.", metavar="")
    ] = False,
) -> None:
    """Write the project recipe (recipes/default.toml) from the defaults, every value listed.

    Example:

        capa-analyze recipe init -p ~/capa-analysis
    """
    try:
        proj = Project.open(project)
        if proj.recipe_path.is_file() and not force:
            raise CapaAnalyzeError(
                f"{proj.recipe_path} exists; add --force to replace it with the defaults."
            )
        recipe = resolve()
        header = (
            "# capa-analyze recipe: the defaults, every value listed. Remove a line to take\n"
            "# the default instead.\n"
        )
        path = proj.write_recipe(header + recipe.to_toml())
    except (CapaAnalyzeError, OSError, KeyError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"Wrote {path}")


@recipe_app.command("show")
def recipe_show(
    project: Annotated[
        Path | None, typer.Option("--project", "-p", help="Project whose recipe to show.")
    ] = None,
    run: Annotated[
        str | None, typer.Option("--run", help="Include this run's override decisions.")
    ] = None,
) -> None:
    """Print the fully resolved recipe (defaults, project recipe, run decisions).

    Example:

        capa-analyze recipe show -p ~/capa-analysis --run RO-70
    """
    try:
        proj = Project.open(project) if project else None
        if run is not None:
            if proj is None:
                raise CapaAnalyzeError("--run needs --project (decisions live in the project).")
            recipe, _ = processing.run_recipe(proj, run)
        else:
            recipe = resolve(proj.recipe_data() if proj else None)
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    typer.echo(recipe.to_toml(), nl=False)


@recipe_app.command("validate")
def recipe_validate(
    file: Annotated[Path, typer.Argument(help="A recipe file (whole or partial).")],
) -> None:
    """Check a recipe file; print what is wrong, or that it is valid.

    Example:

        capa-analyze recipe validate ~/capa-analysis/recipes/default.toml
    """
    try:
        raw = tomllib.loads(file.read_text(encoding="utf-8"))
        recipe = resolve(_recipe_data(file))
    except (CapaAnalyzeError, OSError, tomllib.TOMLDecodeError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"{file}: valid (schema {recipe.schema_version})")
    for key in obsolete_keys(raw):
        what = f"preset = {raw[key]!r}" if key == "preset" else f"[{key}]"
        typer.echo(f"{file}: {what} is not used and is ignored.")


@recipe_app.command("diff")
def recipe_diff(
    a: Annotated[str, typer.Argument(help="A recipe file, or default.")],
    b: Annotated[str, typer.Argument(help="A recipe file, or default.")],
    as_json: JsonOpt = False,
) -> None:
    """Show the settings that differ between two recipes.

    Example:

        capa-analyze recipe diff default my-recipe.toml
    """
    try:
        ra, rb = _named(a), _named(b)
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(
            json.dumps([{"setting": p, "a": x, "b": y} for p, x, y in diff(ra, rb)], indent=2)
        )
        return
    text = diff_text(ra, rb, a, b)
    typer.echo(text if text else "The recipes are the same.")
