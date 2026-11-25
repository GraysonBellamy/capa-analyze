"""``capa-analyze`` command-line root.

Entry point: ``capa-analyze = "capa_analyze.cli:main"`` in ``pyproject.toml``.
Each later command group gets its own module beside this one and is registered
here, so this file stays a short dispatcher.
"""

from __future__ import annotations

import contextlib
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

USUAL_ORDER = """Analysis of CAPA run bundles: mass loss rate and back-face temperature, with
their uncertainty.

The usual order, with the results kept in a project folder:

    capa-analyze project init ~/capa-analysis
    capa-analyze project add <folder of run bundles> -p ~/capa-analysis
    capa-analyze batch -p ~/capa-analysis
    capa-analyze project status -p ~/capa-analysis
    capa-analyze export <run or group> -p ~/capa-analysis

batch processes each run that needs it and averages each group. Set
CAPA_ANALYZE_PROJECT to the project folder to leave out -p. Each command has
its own --help, with an example.

Every command exits 0 when all went well, 1 when something it did failed (a run,
a group, a check) and 2 when it could not run at all.
"""

RESULTS = "Runs and results"
BUNDLE = "One run's bundle"
LAB = "Lab data"
INSTALL = "This install"

app = typer.Typer(
    rich_markup_mode="markdown",
    name="capa-analyze",
    help=f"{USUAL_ORDER}\ncapa-analyze {__version__}",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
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
            metavar="",
        ),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option(
            "--debug",
            help="Show the full details of an unexpected error. Works anywhere on the line.",
            metavar="",
        ),
    ] = False,
) -> None:
    """Analysis of CAPA run bundles."""
    if debug:
        common.DEBUG = True


def version() -> None:
    """Print the capa-analyze version.

    Example:

        capa-analyze version
    """
    typer.echo(f"capa-analyze {__version__}")


def doctor(
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON for scripts.", metavar="")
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


def gui(
    path: Annotated[
        Path | None,
        typer.Argument(
            help="A run bundle or a project folder to open at start.", show_default=False
        ),
    ] = None,
) -> None:
    """Open the CAPA Analyzer desktop application.

    Example:

        capa-analyze gui ~/capa-analysis
    """
    try:
        capabilities.require("gui")
    except MissingCapabilityError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    from capa_analyze.gui.main import run_gui

    raise typer.Exit(code=run_gui(open_path=path))


# In the order of use, under four headings. Typer lists a heading that holds only
# command groups (Lab data) after those that hold commands.
app.add_typer(campaign_commands.project_app, name="project", rich_help_panel=RESULTS)
app.command("batch", rich_help_panel=RESULTS)(campaign_commands.batch_command)
app.command(rich_help_panel=RESULTS)(process_commands.process)
app.command("average", rich_help_panel=RESULTS)(campaign_commands.average_command)
app.command(rich_help_panel=RESULTS)(process_commands.export)
app.command(rich_help_panel=RESULTS)(process_commands.revisions)
app.command(rich_help_panel=RESULTS)(process_commands.accept)
app.add_typer(campaign_commands.group_app, name="group", rich_help_panel=RESULTS)
app.add_typer(recipe_app, name="recipe", rich_help_panel=RESULTS)
app.command(rich_help_panel=BUNDLE)(bundle_commands.inspect)
app.command(rich_help_panel=BUNDLE)(bundle_commands.verify)
app.command(rich_help_panel=BUNDLE)(bundle_commands.add)
app.add_typer(ir_app, name="ir", rich_help_panel=BUNDLE)
app.add_typer(specimens_app, name="specimens", rich_help_panel=LAB)
app.add_typer(instrument_app, name="instrument", rich_help_panel=LAB)
app.add_typer(inputs_app, name="inputs", rich_help_panel=LAB)
app.add_typer(calibrate_app, name="calibrate", rich_help_panel=LAB)
app.command(rich_help_panel=INSTALL)(gui)
app.command(rich_help_panel=INSTALL)(doctor)
app.command(rich_help_panel=INSTALL)(version)


def main(argv: list[str] | None = None) -> None:
    """Entry point referenced by ``[project.scripts]`` and by tests.

    An error nothing expected prints one line instead of a traceback; with
    ``--debug`` (anywhere on the line) the traceback is shown.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv[1:]``.
    """
    # Output redirected to a file on Windows uses the code page, which lacks some
    # characters (Greek letters, say): print a stand-in rather than stop.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(ValueError, OSError):
                reconfigure(errors="replace")
    debug, args = common.take_debug(list(sys.argv[1:] if argv is None else argv))
    common.DEBUG = common.DEBUG or debug
    try:
        app(args=args)
    except Exception as exc:
        if common.DEBUG:
            raise
        typer.echo(common.unexpected(exc), err=True)
        raise SystemExit(2) from None
