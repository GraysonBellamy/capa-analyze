"""Pieces every command shares: how errors are printed, and ``--debug``."""

from __future__ import annotations

import os
import sys
import time
import tomllib
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.pipeline.recipe import migrate, resolve
from capa_analyze.project import Project

DEBUG = False
"""Set by ``--debug`` (anywhere on the command line): show the details of an unexpected error."""

DEBUG_HINT = "Run the same command again with --debug for the details."


PROJECT_ENV = "CAPA_ANALYZE_PROJECT"
"""The environment variable that names the project when -p is not given."""

ProjectOpt = Annotated[
    Path,
    typer.Option(
        "--project",
        "-p",
        envvar=PROJECT_ENV,
        help="The project folder that holds the results.",
        show_default=False,
    ),
]

QuietOpt = Annotated[
    bool, typer.Option("--quiet", "-q", help="Print no progress, only the results.", metavar="")
]


def progress_lines(quiet: bool, as_json: bool) -> Callable[[str, str], None]:
    """Progress as ``name: message`` lines on stderr, so the results on stdout stay clean.

    None with ``--quiet``; with ``--json``, only when stderr is a terminal.
    """
    show = not quiet and (not as_json or sys.stderr.isatty())

    def say(name: str, message: str) -> None:
        if show:
            typer.echo(f"{name}: {message}", err=True)

    return say


def step_progress(quiet: bool, as_json: bool) -> Callable[[int, int, str], None]:
    """The progress of one long step (such as the video) on stderr, a line at most every 5 s."""
    show = not quiet and (not as_json or sys.stderr.isatty())
    last = [-1e9]

    def report(done: int, total: int, message: str) -> None:
        now = time.monotonic()
        if not show or (done < total and now - last[0] < 5):
            return
        last[0] = now
        pct = 100 * done / total if total else 100.0
        typer.echo(f"  {message}: {pct:5.1f} %", err=True)

    return report


def count(n: int, word: str, words: str | None = None) -> str:
    """``1 run``, ``3 runs``: a number with its noun."""
    return f"{n} {word if n == 1 else (words or word + 's')}"


def describe(exc: BaseException) -> str:
    """Why something failed, in words: no library class names, codes or web addresses."""
    if isinstance(exc, ValidationError):
        parts = []
        for error in exc.errors(include_url=False):
            where = ".".join(str(p) for p in error.get("loc", ()))
            message = str(error.get("msg", "")).removeprefix("Value error, ")
            got = error.get("input")
            if error.get("type") == "literal_error" and isinstance(got, str):
                message += f", not {got!r}"
            parts.append(f"{where}: {message}" if where else message)
        return "; ".join(parts) or "The values given are not valid."
    cause = exc.__cause__
    if isinstance(cause, ValidationError) and "validation error" in str(exc):
        # Such as "The recipe is not valid: 1 validation error for Recipe ...".
        return f"{str(exc).split(': ', 1)[0]}: {describe(cause)}"
    if isinstance(exc, KeyError) and exc.args:
        return f"{exc.args[0]} was not found."
    if isinstance(exc, OSError) and exc.filename is not None:
        name = exc.filename
        if isinstance(exc, FileExistsError):
            return f"{name} already exists."
        if isinstance(exc, FileNotFoundError):
            return f"{name} does not exist."
        if isinstance(exc, NotADirectoryError):
            return f"{name} cannot be used: part of the path is a file, not a folder."
        if isinstance(exc, IsADirectoryError):
            return f"{name} is a folder, not a file."
        if isinstance(exc, PermissionError):
            return (
                f"{name} cannot be used: permission denied. Check that you may write there and "
                "that no other program has the file open."
            )
        return f"{name} cannot be used: {exc.strerror or exc}."
    return str(exc)


def fail(exc: BaseException) -> typer.Exit:
    """Print why a command could not run and return the exit for it (code 2)."""
    typer.echo(describe(exc), err=True)
    return typer.Exit(code=2)


def one_of(choices: Sequence[str]) -> Callable[[str | None], str | None]:
    """An option callback that accepts only ``choices`` (or no value)."""

    def check(value: str | None) -> str | None:
        if value is not None and value not in choices:
            raise typer.BadParameter(f"{value!r} is not one of {', '.join(choices)}.")
        return value

    return check


def read_date(text: str, option: str = "--on") -> date:
    """A date given as YYYY-MM-DD.

    Raises:
        typer.BadParameter: It is not one; the message says what was given.
    """
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise typer.BadParameter(
            f"{text!r} is not a date; give it as YYYY-MM-DD, such as 2026-10-27.",
            param_hint=option,
        ) from exc


def say_failed(name: str, error: str | None, detail: str | None = None) -> None:
    """The FAILED line of one run or group; with ``--debug``, the details after it."""
    hint = f" {DEBUG_HINT}" if detail and not DEBUG else ""
    typer.echo(f"{name}: FAILED: {error}.{hint}" if hint else f"{name}: FAILED: {error}")
    if detail and DEBUG:
        typer.echo(detail.rstrip(), err=True)


def findings_text(worst: str | None, codes: Sequence[str] = ()) -> str:
    """``no findings``, or the codes found with the worst severity, for a result line."""
    if worst is None:
        return "no findings"
    listed = f": {', '.join(codes)}" if codes else ""
    return f"findings{listed} (worst: {worst})"


def accepted_text(accepted: bool, conflict: str | None) -> str:
    """``accepted``, or ``not accepted`` with the reason when there is one."""
    if accepted:
        return "accepted"
    return f"not accepted ({conflict})" if conflict else "not accepted"


def find_run_id(project: Project, value: str) -> str | None:
    """The run of this project that ``value`` names: a bundle folder, a run id, or the
    sample id of exactly one run. None when it names none.

    Raises:
        CapaAnalyzeError: The sample id matches several runs.
    """
    path = Path(value)
    if (path / "manifest.json").is_file():
        return Run.open(path).run_id
    if project.location(value) is not None:
        return value
    matches = [
        run_id
        for run_id in project.run_ids()
        if (meta := project.run_meta(run_id)) is not None
        and (meta.sample_id or "").lower() == value.lower()
    ]
    if len(matches) > 1:
        raise CapaAnalyzeError(
            f"{value} is the sample of {len(matches)} runs: {', '.join(matches)}. Give the run id."
        )
    return matches[0] if matches else None


def known_run_id(project: Project, value: str) -> str:
    """Like :func:`find_run_id`, but a value that names no run is an error.

    Raises:
        CapaAnalyzeError: It names no run of the project, or several.
    """
    run_id = find_run_id(project, value)
    if run_id is None:
        raise CapaAnalyzeError(
            f"{value} is not a bundle folder, a run of this project or the sample of one. "
            '"capa-analyze project status" lists the runs.'
        )
    return run_id


def check_before_processing(project: Project, recipe_file: Path | None) -> None:
    """Find a recipe that cannot be used, or a project that cannot be written, before
    any run is processed rather than after.

    Raises:
        CapaAnalyzeError: Either one; the message says which and why.
    """
    try:
        if recipe_file is not None:
            text = Path(recipe_file).read_text(encoding="utf-8")
            resolve(migrate(tomllib.loads(text)))
        else:
            resolve(project.recipe_data())
    except (CapaAnalyzeError, OSError, ValueError) as exc:
        which = f"The recipe {recipe_file}" if recipe_file else "The project recipe"
        raise CapaAnalyzeError(f"{which} cannot be used: {describe(exc)}") from exc
    probe = project.root / "analysis" / f".write-check-{os.getpid()}"
    try:
        probe.parent.mkdir(exist_ok=True)
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        raise CapaAnalyzeError(
            f"The project {project.root} cannot be written to ({describe(exc)}). Choose a "
            "project folder you can write to."
        ) from exc


def known_revision(project: Project, run_id: str, rev_id: str) -> str:
    """``rev_id`` when it is one of the run's revisions.

    Raises:
        CapaAnalyzeError: It is not; the message lists the run's revisions.
    """
    ids = project.revisions(run_id).ids()
    if rev_id in ids:
        return rev_id
    if not ids:
        raise CapaAnalyzeError(f"{run_id} has no revisions yet; process it first.")
    raise CapaAnalyzeError(
        f"{run_id} has no revision {rev_id}. Its revisions: {', '.join(ids)}. "
        f'"capa-analyze revisions {run_id}" shows them with their findings.'
    )


def unexpected(exc: BaseException) -> str:
    """One line for an error nothing expected, such as a fault in a library."""
    text = str(exc).strip()
    first = text.splitlines()[0] if text else ""
    what = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    return f"capa-analyze stopped on an unexpected error ({what}). {DEBUG_HINT}"


def take_debug(args: list[str]) -> tuple[bool, list[str]]:
    """Remove ``--debug`` from the arguments (before any ``--``); True when it was there."""
    end = args.index("--") if "--" in args else len(args)
    head = [a for a in args[:end] if a != "--debug"]
    return len(head) != end, head + args[end:]


__all__ = [
    "DEBUG",
    "DEBUG_HINT",
    "PROJECT_ENV",
    "ProjectOpt",
    "QuietOpt",
    "accepted_text",
    "check_before_processing",
    "count",
    "describe",
    "fail",
    "find_run_id",
    "findings_text",
    "known_revision",
    "known_run_id",
    "one_of",
    "progress_lines",
    "read_date",
    "say_failed",
    "step_progress",
    "take_debug",
    "unexpected",
]
