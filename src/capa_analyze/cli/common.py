"""Pieces every command shares: how errors are printed, and ``--debug``."""

from __future__ import annotations

from collections.abc import Sequence

import typer

DEBUG = False
"""Set by ``--debug`` (anywhere on the command line): show the details of an unexpected error."""

DEBUG_HINT = "Run the same command again with --debug for the details."


def fail(exc: Exception) -> typer.Exit:
    """Print why a command could not run and return the exit for it (code 2)."""
    typer.echo(str(exc), err=True)
    return typer.Exit(code=2)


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
    "accepted_text",
    "fail",
    "findings_text",
    "say_failed",
    "take_debug",
    "unexpected",
]
