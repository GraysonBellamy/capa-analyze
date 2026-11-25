"""The generated docs pages match what they are generated from."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("tool", "page"),
    [
        ("command_list.py", "docs/command-line/commands.md"),
        ("settings_list.py", "docs/reference/recipe-settings.md"),
    ],
)
def test_generated_page_is_current(tool: str, page: str) -> None:
    spec = importlib.util.spec_from_file_location(tool[:-3], ROOT / "tools" / "docs" / tool)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / page).read_text(encoding="utf-8") == module.render(), (
        f"{page} is out of date: run uv run python tools/docs/{tool}"
    )
