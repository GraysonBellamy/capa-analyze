"""``capa-analyze instrument`` and ``capa-analyze inputs``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from capa_analyze.app import inputs as app_inputs
from capa_analyze.cli import common
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.project import Project

instrument_app = typer.Typer(
    rich_markup_mode="markdown",
    help="The instrument registry: camera fits, mirror, emissivity, thermocouples, rig.",
    no_args_is_help=True,
)
inputs_app = typer.Typer(
    rich_markup_mode="markdown",
    help="Inputs imported into a project (band tables).",
    no_args_is_help=True,
)

RegOpt = Annotated[
    Path | None,
    typer.Option(
        "--registry", help="A registry folder (default: the package's UMD CAPA snapshot)."
    ),
]
JsonOpt = Annotated[
    bool, typer.Option("--json", help="Print the result as JSON for scripts.", metavar="")
]


_fail = common.fail


@instrument_app.command("list")
def list_(registry: RegOpt = None, as_json: JsonOpt = False) -> None:
    """List the registry's entries.

    Example:

        capa-analyze instrument list
    """
    try:
        rows = app_inputs.registry_rows(app_inputs.registry(registry))
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    for r in rows:
        typer.echo(
            f"{r['kind']:14s} {r['id']:36s} applies from {r['applies_from']}  "
            f"measured {r['measured_on']}  {r['sha256'][:12]}"
        )


@instrument_app.command("init")
def init(
    folder: Annotated[
        Path | None,
        typer.Argument(
            help="An empty or new folder (default PROJECT/instrument).", show_default=False
        ),
    ] = None,
    project: Annotated[
        Path | None,
        typer.Option("--project", "-p", help="Make it this project's registry from now on."),
    ] = None,
) -> None:
    """Copy the package's UMD CAPA registry into a folder that new entries can be added to.

    With --project the project's runs are processed with it. The copy holds the
    same entries, so no result moves until an entry is added that applies to a
    run.

    Example:

        capa-analyze instrument init -p ~/capa-analysis
    """
    try:
        if folder is None and project is None:
            raise CapaAnalyzeError("give a folder, or --project")
        opened = Project.open(project) if project is not None else None
        if folder is not None:
            target = folder
        else:
            assert opened is not None
            target = opened.root / "instrument"
        reg = app_inputs.init_registry(target)
        if opened is not None:
            opened.use_registry(reg.root)
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    typer.echo(f"Copied {len(reg.entries())} entries to {reg.root}.")
    if opened is not None:
        typer.echo(f"{opened.name} processes its runs with it from now on.")


@instrument_app.command("show")
def show(
    entry: Annotated[str, typer.Argument(help="Entry id, such as mirror/2026-10-12.")],
    registry: RegOpt = None,
) -> None:
    """Print one entry's file.

    Example:

        capa-analyze instrument show mirror/2026-10-12
    """
    try:
        loaded = app_inputs.registry(registry).get(entry)
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    typer.echo(f"# {loaded.path}  sha256 {loaded.digest}")
    typer.echo(loaded.path.read_text(encoding="utf-8"))


@instrument_app.command("check")
def check(
    registry: RegOpt = None,
    on: Annotated[
        str | None,
        typer.Option("--on", help="Also resolve the entries for a run date (YYYY-MM-DD)."),
    ] = None,
) -> None:
    """Check every entry and, with --on, the set a run of that date gets.

    Example:

        capa-analyze instrument check --on 2026-10-27
    """
    try:
        reg = app_inputs.registry(registry)
        problems = reg.check()
        if on is not None:
            ins = reg.resolve(common.read_date(on))
            problems += ins.problems()
            for kind, d in ins.digests().items():
                typer.echo(f"{kind:14s} {d['id']}")
    except (CapaAnalyzeError, ValueError) as exc:
        raise _fail(exc) from exc
    if problems:
        for p in problems:
            typer.echo(f"problem: {p}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"{len(reg.entries())} entries, consistent.")


@inputs_app.command("import-band-table")
def import_band_table(
    run: Annotated[str, typer.Argument(help="The run: its id or its bundle folder.")],
    table: Annotated[Path, typer.Argument(help="The run's band table (.npz).")],
    project: common.ProjectOpt,
    reason: Annotated[
        str, typer.Option("--reason", help="One line: where the table came from.")
    ] = "",
    as_json: JsonOpt = False,
) -> None:
    """Import a run's band table (the cavity model's reflection table).

    Example:

        capa-analyze inputs import-band-table RO-70 RO-70.npz -p ~/capa-analysis
    """
    try:
        proj = Project.open(project)
        stored = app_inputs.import_band_table(
            proj, common.known_run_id(proj, run), table, reason=reason
        )
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps({"ref": stored.ref, **stored.record}, indent=2))
        return
    typer.echo(f"Imported {table.name} as {stored.ref} for {stored.record['run_id']}.")


@inputs_app.command("import-band-tables")
def import_band_tables(
    folder: Annotated[
        Path,
        typer.Argument(help="A folder of band tables, one .npz per run (not searched deeper)."),
    ],
    project: common.ProjectOpt,
    reason: Annotated[
        str, typer.Option("--reason", help="One line: where the tables came from.")
    ] = "",
    as_json: JsonOpt = False,
) -> None:
    """Import the band tables in a folder, each for the project's run it names.

    Each imported table becomes its run's background, so the run's result is
    out of date until it is processed again.

    Example:

        capa-analyze inputs import-band-tables band-tables -p ~/capa-analysis
    """
    try:
        proj = Project.open(project)
        found = app_inputs.find_band_tables(proj, folder)
        stored = app_inputs.import_band_tables(
            proj, [f for f in found if f.can_import], reason=reason
        )
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    refs = iter(stored)
    lines = []
    for f in found:
        line: dict[str, object] = {"file": str(f.path), "run_id": f.run_id, "kind": f.kind}
        if f.can_import:
            line["ref"] = next(refs).ref
        else:
            line["note"] = f.note
        lines.append(line)
    if as_json:
        typer.echo(json.dumps(lines, indent=2))
        return
    for f, line in zip(found, lines, strict=True):
        if "ref" in line:
            typer.echo(f"{f.run_id}: imported {f.path.name} as {line['ref']}")
        else:
            typer.echo(f"{f.path.name}: {f.note}")


@inputs_app.command("list")
def list_inputs(
    run: Annotated[str, typer.Argument(help="The run: its id or its bundle folder.")],
    project: common.ProjectOpt,
    as_json: JsonOpt = False,
) -> None:
    """List a run's imported band tables.

    Example:

        capa-analyze inputs list RO-70 -p ~/capa-analysis
    """
    try:
        proj = Project.open(project)
        items = app_inputs.band_tables(proj, common.known_run_id(proj, run))
    except CapaAnalyzeError as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps([{"ref": i.ref, **i.record} for i in items], indent=2))
        return
    if not items:
        typer.echo("No band table imported.")
    for i in items:
        typer.echo(f"{i.ref}  {i.record.get('imported_utc', '')}  {i.record.get('source', '')}")


__all__ = ["inputs_app", "instrument_app"]
