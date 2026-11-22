"""Command line (Typer).

Thin commands over ``capa_analyze.app``. No processing logic lives here.
"""

from __future__ import annotations

from capa_analyze.cli.main import app, main

__all__ = ["app", "main"]
