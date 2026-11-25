"""``project``, ``group``, ``average`` and ``batch``: a campaign from the command line.

```
capa-analyze project init PATH
capa-analyze project add BUNDLE_OR_FOLDER... -p PATH
capa-analyze project status -p PATH
capa-analyze group list | show GROUP | exclude GROUP RUN [--reason R] | include GROUP RUN [--reason R]
capa-analyze average [--group G] -p PATH
capa-analyze batch [--group G] [--jobs N] [--force] -p PATH
```

Exit codes: 0 when everything succeeded, 1 when a run or a group failed, 2
when the command itself could not run (no such project, group or folder).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from capa_analyze.app import batch as campaign
from capa_analyze.app import scan, status
from capa_analyze.app.groups import GroupOutcome, average, current_group_result
from capa_analyze.app.settings import user_name
from capa_analyze.cli import common
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.project import Project

ProjectOpt = common.ProjectOpt
JsonOpt = Annotated[
    bool, typer.Option("--json", help="Print the result as JSON for scripts.", metavar="")
]
GroupsOpt = Annotated[
    list[str] | None,
    typer.Option("--group", "-g", help="A group id; repeat for several (default: every group)."),
]


def _why(reason: str | None) -> str:
    """``": reason"`` when a reason was given, else nothing."""
    return f": {reason}" if reason else ""


_fail = common.fail


def _open(project: Path) -> Project:
    try:
        return Project.open(project)
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc


project_app = typer.Typer(
    rich_markup_mode="markdown",
    help="Create a project, add runs, see where things stand.",
    no_args_is_help=True,
)


@project_app.command("init")
def project_init(
    path: Annotated[Path, typer.Argument(help="A new or empty folder.")],
    name: Annotated[
        str | None, typer.Option("--name", help="Project name (default: folder name).")
    ] = None,
) -> None:
    """Create a project folder.

    Example:

        capa-analyze project init ~/capa-analysis
    """
    try:
        project = Project.create(path, name)
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"Created project {project.name} at {project.root}")


@project_app.command("add")
def project_add(
    paths: Annotated[
        list[Path], typer.Argument(help="Bundle folders, or folders to search for bundles.")
    ],
    project: ProjectOpt,
    as_json: JsonOpt = False,
) -> None:
    """Add runs to the project: where each bundle is, its seal, the facts that group it.

    A run the project has is not added again. A run whose bundle moved is
    found again at its new place. Another copy of a run the project has is
    reported and left out, and so is a folder with no run in it. Exits 1 if a
    bundle could not be read.

    Example:

        capa-analyze project add D:/runs -p ~/capa-analysis
    """
    proj = _open(project)
    found: list[scan.Found] = []
    skipped: list[Path] = []
    for path in paths:
        try:
            result = scan.scan(proj, path)
        except (NotADirectoryError, OSError) as exc:
            raise _fail(exc) from exc
        found += result.found
        skipped += result.skipped
    chosen: dict[str, scan.Found] = {}
    for f in found:
        if f.added_by_default and f.run_id not in chosen:
            chosen[f.run_id] = f
    added = {f.path for f in scan.add(proj, chosen.values())}
    groups = proj.groups()
    failed = any(f.kind == "unreadable" for f in found)
    if as_json:
        lines: list[dict[str, Any]] = [
            {"run_id": f.run_id, "path": str(f.path)} for f in found if f.path in added
        ]
        lines += [{"path": str(f.path), "error": f.note} for f in found if f.kind == "unreadable"]
        out = {
            "added": lines,
            "found": [
                {
                    "path": str(f.path),
                    "run_id": f.run_id,
                    "kind": f.kind,
                    "note": f.note,
                    "group": f.group,
                    "added": f.path in added,
                }
                for f in found
            ],
            "skipped": [str(p) for p in skipped],
            "unplaced": groups.unplaced,
        }
        typer.echo(json.dumps(out, indent=2))
    else:
        for f in found:
            if f.path in added:
                where = f"; the project now uses {f.path}" if f.kind == "moved" else ""
                typer.echo(f"{f.run_id}: {'moved' if f.kind == 'moved' else 'added'}{where}")
            elif f.kind == "known":
                typer.echo(f"{f.run_id}: already in the project")
            elif f.kind == "unreadable":
                typer.echo(f"{f.path}: not added: {f.note}")
            else:
                typer.echo(f"{f.run_id} at {f.path}: not added: {f.note}")
        for folder in skipped:
            typer.echo(f"{folder}: no run here, skipped")
        for run_id, why in groups.unplaced.items():
            typer.echo(f"{run_id}: in no group: {why}")
        known = sum(f.kind == "known" for f in found)
        typer.echo(
            f"{common.count(len(added), 'run')} added, {known} already in the project"
            + (f", {common.count(len(found), 'bundle')} found" if found else ", no bundle found")
            + "."
        )
    if failed:
        raise typer.Exit(code=1)


def _state_text(state: str, why: str | None) -> str:
    """``  current``, ``  out of date (why)``, or nothing for a run not processed."""
    if state == "current":
        return "  current"
    if state == "stale":
        return f"  out of date ({why})" if why else "  out of date"
    return ""


@project_app.command("remove")
def project_remove(
    run: Annotated[str, typer.Argument(help="Bundle folder, run id or sample id.")],
    project: ProjectOpt,
) -> None:
    """Take a run out of the project, such as one that cannot be processed.

    The project forgets where its bundle is and every group decision about it,
    so its groups can be averaged without it. Its revisions stay in the project
    folder and are its results again if the run is added back. The bundle is
    not touched.

    Example:

        capa-analyze project remove RO-72 -p ~/capa-analysis
    """
    proj = _open(project)
    try:
        run_id = common.known_run_id(proj, run)
        proj.remove(run_id)
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    typer.echo(f"Removed {run_id} from the project; its revisions are kept.")


@project_app.command("status")
def project_status(project: ProjectOpt, as_json: JsonOpt = False) -> None:
    """Every run with its accepted revision, whether it is up to date, its group and
    whether its bundle is there; every group with its average.

    Example:

        capa-analyze project status -p ~/capa-analysis
    """
    proj = _open(project)
    found = status.project_status(proj)
    bundles = {run_id: status.bundle_state(proj, run_id) for run_id in found.runs}
    if as_json:
        data = found.to_dict()
        for line in data["runs"]:
            line["bundle"] = bundles[line["run_id"]]
        typer.echo(json.dumps(data, indent=2))
        return
    typer.echo(f"Project {found.name}: {common.count(len(found.runs), 'run')}")
    for r in found.runs.values():
        bundle = "" if bundles[r.run_id] == "found" else f"  bundle {bundles[r.run_id]}"
        findings = "" if r.accepted is None else f"  {common.findings_text(r.worst_qa, r.qa)}"
        group = f"group {', '.join(r.groups)}" if r.groups else "in no group"
        typer.echo(
            f"  {r.run_id}  {r.accepted or 'not processed'}{_state_text(r.state, r.why)}"
            f"{findings}  {group}{bundle}"
        )
    for g in found.groups.values():
        excluded = f", {len(g.excluded)} left out" if g.excluded else ""
        note = ""
        if g.state == "stale":
            note = f" (out of date: {g.why})"
        elif g.why:
            note = f" ({g.why})"
        typer.echo(
            f"Group {g.group_id}: {common.count(len(g.members), 'run')}{excluded}; average "
            f"{g.accepted or 'not made'}{note}"
        )
    for run_id, why in found.unplaced.items():
        typer.echo(f"  {run_id} is in no group: {why}")


group_app = typer.Typer(
    rich_markup_mode="markdown",
    help="See and change the project's replicate groups.",
    no_args_is_help=True,
)


@group_app.command("list")
def group_list(project: ProjectOpt, as_json: JsonOpt = False) -> None:
    """The groups and their members.

    Example:

        capa-analyze group list -p ~/capa-analysis
    """
    proj = _open(project)
    found = proj.groups()
    if as_json:
        typer.echo(json.dumps({g.id: list(g.members) for g in found.groups.values()}, indent=2))
        return
    for group in found.groups.values():
        typer.echo(f"{group.id}: {common.count(len(group.members), 'run')}")
    if not found.groups:
        typer.echo("No groups yet: add runs with capa-analyze project add.")


@group_app.command("show")
def group_show(
    group: Annotated[str, typer.Argument(help="Group id, such as red_oak/25kW_21O2.")],
    project: ProjectOpt,
    as_json: JsonOpt = False,
) -> None:
    """A group's rule, members, decisions and accepted average.

    Example:

        capa-analyze group show red_oak/25kW_21O2 -p ~/capa-analysis
    """
    proj = _open(project)
    try:
        g = proj.group(group)
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    result = current_group_result(proj, g.id)
    members = [{"run_id": r, "accepted": proj.revisions(r).current()} for r in g.members]
    info: dict[str, Any] = {
        "group": g.id,
        "rule": g.rule,
        "members": members,
        "excluded": [d.model_dump(mode="json") for d in g.excluded],
        "included": [d.model_dump(mode="json") for d in g.included],
        "settings": {k: d.model_dump(mode="json") for k, d in g.config.settings.items()},
        "average": None if result is None else result.rev_id,
    }
    if as_json:
        typer.echo(json.dumps(info, indent=2))
        return
    typer.echo(f"Group {g.id}" + ("" if g.rule else " (hand-picked)"))
    for m in members:
        typer.echo(f"  {m['run_id']}  {m['accepted'] or 'not processed'}")
    for d in g.excluded:
        typer.echo(f"  left out {d.run_id} by {d.author} on {d.date:%Y-%m-%d}{_why(d.reason)}")
    for d in g.included:
        typer.echo(f"  put in {d.run_id} by {d.author} on {d.date:%Y-%m-%d}{_why(d.reason)}")
    for path, s in g.config.settings.items():
        typer.echo(f"  {path} = {s.value!r} ({s.author}{_why(s.reason)})")
    typer.echo(f"Average: {info['average'] or 'not made'}")


ReasonOpt = Annotated[
    str | None, typer.Option("--reason", help="Why (optional; kept with the decision).")
]


@group_app.command("exclude")
def group_exclude(
    group: Annotated[str, typer.Argument(help="Group id.")],
    run: Annotated[str, typer.Argument(help="Run id or sample id.")],
    project: ProjectOpt,
    reason: ReasonOpt = None,
) -> None:
    """Leave a run out of a group.

    Example:

        capa-analyze group exclude red_oak/25kW_21O2 RO-72 -p ~/capa-analysis --reason "cracked"
    """
    proj = _open(project)
    try:
        run_id = common.known_run_id(proj, run)
        proj.exclude(group, run_id, reason, user_name())
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    typer.echo(f"{run_id} left out of {group}")


@group_app.command("include")
def group_include(
    group: Annotated[str, typer.Argument(help="Group id (a new id makes a hand-picked group).")],
    run: Annotated[str, typer.Argument(help="Run id or sample id.")],
    project: ProjectOpt,
    reason: ReasonOpt = None,
) -> None:
    """Put a run into a group; a group id the project does not have makes a new group.

    Example:

        capa-analyze group include red_oak/25kW_21O2 RO-72 -p ~/capa-analysis
    """
    proj = _open(project)
    try:
        run_id = common.known_run_id(proj, run)
        new = group not in proj.groups().groups
        proj.include(group, run_id, reason, user_name())
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    if new:
        typer.echo(
            f"Created the group {group} of hand-picked runs, with {run_id}. If you meant an "
            f'existing group, "capa-analyze group remove {group}" takes this one away.'
        )
    else:
        typer.echo(f"{run_id} put in {group}")


@group_app.command("remove")
def group_remove(
    group: Annotated[str, typer.Argument(help="Id of a group of hand-picked runs.")],
    project: ProjectOpt,
) -> None:
    """Remove a group of hand-picked runs. The runs stay in the project, and averages
    already made stay in the project folder.

    Example:

        capa-analyze group remove my_picks -p ~/capa-analysis
    """
    proj = _open(project)
    try:
        proj.remove_group(group)
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    typer.echo(f"Removed the group {group}.")


def _group_line(
    group_id: str, outcome: GroupOutcome | None, error: str | None, skipped: str | None = None
) -> dict[str, Any]:
    if skipped is not None:
        return {"group": group_id, "skipped": skipped}
    if outcome is None:
        return {"group": group_id, "error": error}
    summary = outcome.result.summary
    return {
        "group": group_id,
        "revision": outcome.result.rev_id,
        "reused": outcome.reused,
        "accepted": outcome.accepted,
        "conflict": outcome.conflict,
        "runs": summary.get("n_runs"),
        "rows": summary.get("rows"),
        "peak_mean_mlr_kg_m2_s": summary.get("peak_mean_mlr_kg_m2_s"),
        "peak_mean_mlr_time_s": summary.get("peak_mean_mlr_time_s"),
        "worst_qa": outcome.result.qa.worst,
        "qa": list(outcome.result.qa.codes),
    }


def _say_group(line: dict[str, Any]) -> None:
    if "error" in line:
        common.say_failed(line["group"], line["error"])
        return
    if "skipped" in line:
        typer.echo(f"{line['group']}: {line['skipped']}")
        return
    state = "reused" if line["reused"] else "new"
    if not line["accepted"]:
        state += ", " + common.accepted_text(False, line["conflict"])
    peak = line["peak_mean_mlr_kg_m2_s"]
    peak_text = (
        "no MLR"
        if peak is None
        else f"peak mean MLR {peak:.5f} kg/m²/s at {line['peak_mean_mlr_time_s']:.0f} s of exposure"
    )
    typer.echo(
        f"{line['group']}: average {line['revision']} ({state}); {common.count(line['runs'] or 0, 'run')}, "
        f"{line['rows']} s; {peak_text}; {common.findings_text(line['worst_qa'], line['qa'])}"
    )


def average_command(project: ProjectOpt, group: GroupsOpt = None, as_json: JsonOpt = False) -> None:
    """Average groups from their members' accepted results (all groups by default).

    Exits 1 if a group could not be averaged.

    Example:

        capa-analyze average -g red_oak/25kW_21O2 -p ~/capa-analysis
    """
    proj = _open(project)
    try:
        ids = group or list(proj.groups().groups)
        found = [proj.group(g) for g in ids]
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    lines = []
    for g, members in zip(ids, (f.members for f in found), strict=True):
        if not group and not members:
            lines.append(_group_line(g, None, None, campaign.EMPTY_GROUP))
            continue
        try:
            lines.append(_group_line(g, average(proj, g), None))
        except CapaAnalyzeError as exc:
            lines.append(_group_line(g, None, str(exc)))
    if as_json:
        typer.echo(json.dumps(lines, indent=2, default=str))
    else:
        for line in lines:
            _say_group(line)
    if any("error" in line for line in lines):
        raise typer.Exit(code=1)


def batch_command(
    project: ProjectOpt,
    group: GroupsOpt = None,
    jobs: Annotated[int, typer.Option("--jobs", "-j", min=1, help="Runs processed at once.")] = 1,
    recipe: Annotated[
        Path | None, typer.Option("--recipe", help="A recipe file instead of the project recipe.")
    ] = None,
    specimens: Annotated[
        Path | None, typer.Option("--specimens", help="Specimen database folder.")
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Process every run, even those already current.", metavar=""),
    ] = False,
    quiet: common.QuietOpt = False,
    as_json: JsonOpt = False,
) -> None:
    """Process every run of the groups that needs it, then average each group.

    A run is left as it is when its accepted revision was made with its current
    recipe, this version of capa-analyze and the same bundle copy. Progress goes
    to stderr; then one line per run and per group. Exits 1 if any failed.

    Example:

        capa-analyze batch -p ~/capa-analysis -j 2
    """
    proj = _open(project)
    try:
        common.check_before_processing(proj, recipe)
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    say = common.progress_lines(quiet, as_json)

    try:
        report = campaign.batch(
            proj,
            group,
            recipe_file=recipe,
            specimens=specimens,
            jobs=jobs,
            force=force,
            say=say,
        )
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    runs = []
    for r in report.runs:
        line: dict[str, Any] = {"run_id": r.run_id, "state": r.state}
        if r.error:
            line["error"] = r.error
        if r.outcome is not None:
            line["revision"] = r.outcome.result.rev_id
            line["accepted"] = r.outcome.accepted
            line["worst_qa"] = r.outcome.result.qa.worst
            line["qa"] = list(r.outcome.result.qa.codes)
        runs.append(line)
    groups = [_group_line(g.group_id, g.outcome, g.error, g.skipped) for g in report.groups]
    if as_json:
        typer.echo(json.dumps({"runs": runs, "groups": groups}, indent=2, default=str))
    else:
        details = {r.run_id: r.detail for r in report.runs}
        for line in runs:
            if line["state"] == "failed":
                common.say_failed(line["run_id"], line["error"], details.get(line["run_id"]))
            elif line["state"] == "current":
                typer.echo(f"{line['run_id']}: current, left as it is")
            else:
                typer.echo(
                    f"{line['run_id']}: revision {line['revision']}"
                    f"{'' if line['accepted'] else ' (not accepted)'}; "
                    f"{common.findings_text(line['worst_qa'], line['qa'])}"
                )
        for line in groups:
            _say_group(line)
    if report.failed:
        raise typer.Exit(code=1)
