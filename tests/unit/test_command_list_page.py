"""The command list in the docs matches the commands' own help."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_command_list_page_is_current() -> None:
    spec = importlib.util.spec_from_file_location(
        "command_list", ROOT / "tools" / "docs" / "command_list.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    page = ROOT / "docs" / "command-line" / "commands.md"
    assert page.read_text(encoding="utf-8") == module.render(), (
        "docs/command-line/commands.md is out of date: run uv run python tools/docs/command_list.py"
    )
