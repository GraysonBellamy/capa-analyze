"""``capa-analyze`` command-line root.

Entry point: ``capa-analyze = "capa_analyze.cli:main"`` in ``pyproject.toml``.
Each later command group gets its own module beside this one and is registered
here, so this file stays a short dispatcher.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Annotated

import typer

from capa_analyze import __version__
from capa_analyze.app import capabilities
from capa_analyze.cli import bundle_commands, campaign_commands, common, process_commands
from capa_analyze.cli.calibration_commands import calibrate_app
from capa_analyze.cli.ir_commands import inputs_app, instrument_app
from capa_analyze.cli.process_commands import recipe_app
from capa_analyze.cli.specimen_commands import specimens_app
from capa_analyze.cli.storage_commands import ir_app
from capa_analyze.core.errors import MissingCapabilityError

app = typer.Typer(
    name="capa-analyze",
    help=f"Analysis of CAPA run bundles.\n\ncapa-analyze {__version__}",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"capa-analyze {__version__}")
        raise typer.Exit


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Print the version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option(
            "--debug",
            help="Show the full details of an unexpected error. Works anywhere on the line.",
        ),
    ] = False,
) -> None:
    """Analysis of CAPA run bundles."""
    if debug:
        common.DEBUG = True


@app.command()
def version() -> None:
    """Print the capa-analyze version."""
    typer.echo(f"capa-analyze {__version__}")


@app.command()
def doctor(
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON for scripts.")
    ] = False,
) -> None:
    """Report the environment and which optional features are installed."""
    found = capabilities.detect()
    report = {
        "capa_analyze": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "capabilities": [
            {
                "name": c.name,
                "purpose": c.purpose,
                "available": c.available,
                "remedy": None if c.available else c.remedy,
            }
            for c in found
        ],
    }
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    typer.echo(f"capa-analyze {report['capa_analyze']}")
    typer.echo(f"Python       {report['python']} ({report['executable']})")
    typer.echo(f"Platform     {report['platform']}")
    typer.echo("Optional features:")
    for c in found:
        state = "installed" if c.available else "not installed"
        typer.echo(f"  {c.name:<8} {state:<14} {c.purpose}")
        if not c.available:
            typer.echo(f"           {c.remedy}")


@app.command()
def gui(
    path: Annotated[
        Path | None,
        typer.Argument(
            help="A run bundle or a project folder to open at start.", show_default=False
        ),
    ] = None,
) -> None:
    """Open the CAPA Analyzer desktop application."""
    try:
        capabilities.require("gui")
    except MissingCapabilityError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    from capa_analyze.gui.main import run_gui

    raise typer.Exit(code=run_gui(open_path=path))


app.command()(bundle_commands.inspect)
app.command()(bundle_commands.verify)
app.command()(bundle_commands.add)
app.command()(process_commands.process)
app.command()(process_commands.accept)
app.command()(process_commands.revisions)
app.command()(process_commands.export)
app.command("average")(campaign_commands.average_command)
app.command("batch")(campaign_commands.batch_command)
app.add_typer(campaign_commands.project_app, name="project")
app.add_typer(campaign_commands.group_app, name="group")
app.add_typer(recipe_app, name="recipe")
app.add_typer(specimens_app, name="specimens")
app.add_typer(instrument_app, name="instrument")
app.add_typer(inputs_app, name="inputs")
app.add_typer(ir_app, name="ir")
app.add_typer(calibrate_app, name="calibrate")


def main(argv: list[str] | None = None) -> None:
    """Entry point referenced by ``[project.scripts]`` and by tests.

    An error nothing expected prints one line instead of a traceback; with
    ``--debug`` (anywhere on the line) the traceback is shown.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv[1:]``.
    """
    debug, args = common.take_debug(list(sys.argv[1:] if argv is None else argv))
    common.DEBUG = common.DEBUG or debug
    try:
        app(args=args)
    except Exception as exc:
        if common.DEBUG:
            raise
        typer.echo(common.unexpected(exc), err=True)
        raise SystemExit(2) from None
