"""What kind of install this is, and how to add an optional feature to it.

A feature missing from an install is added in a different way on each kind:
the lab installer puts capa-analyze in its own uv tool environment from an
install folder of wheels; ``uv tool install`` from PyPI does the same from
the internet; a checkout of the source syncs its extras with uv; any other
environment installs the extra with pip.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from typing import Any, Literal

InstallKind = Literal["lab", "tool", "checkout", "package"]

LAB_EXTRAS = frozenset({"gui", "plots", "excel"})
"""The extras the lab installer puts on every PC (the ``app`` extra)."""


def _receipt() -> dict[str, Any] | None:
    """The ``[tool]`` table of uv's receipt for this tool environment, if it is one."""
    path = Path(sys.prefix) / "uv-receipt.toml"
    if not path.is_file():
        return None
    try:
        tool = tomllib.loads(path.read_text(encoding="utf-8")).get("tool", {})
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}
    return tool if isinstance(tool, dict) else {}


def install_kind() -> InstallKind:
    """``lab`` for the lab installer's tool environment (from an install
    folder), ``tool`` for ``uv tool install`` from PyPI, ``checkout`` for a
    source checkout, else ``package``."""
    receipt = _receipt()
    if receipt is not None:
        options = receipt.get("options", {})
        from_folder = isinstance(options, dict) and (
            options.get("find-links") or options.get("no-index")
        )
        return "lab" if from_folder else "tool"
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    if package.parent.name == "src" and (root / "pyproject.toml").is_file():
        return "checkout"
    return "package"


def _tool_command(extra: str) -> str:
    """The ``uv tool install`` command that keeps this tool's extras and adds ``extra``."""
    receipt = _receipt() or {}
    extras = {extra}
    for requirement in receipt.get("requirements", []):
        if isinstance(requirement, dict) and requirement.get("name") == "capa-analyze":
            extras.update(str(e) for e in requirement.get("extras", []))
    python = receipt.get("python")
    option = f"--python {python} " if isinstance(python, str) and python else ""
    return f'uv tool install {option}"capa-analyze[{",".join(sorted(extras))}]"'


def extra_remedy(extra: str) -> str:
    """How to add the optional feature ``extra`` to this install, in one sentence."""
    kind = install_kind()
    if kind == "lab":
        if extra in LAB_EXTRAS:
            return "Run the CAPA Analyzer installer again; it installs this feature."
        return (
            f'The lab install leaves the "{extra}" feature out. Whoever builds the install '
            "folder can add it."
        )
    if kind == "tool":
        return f'Install CAPA Analyzer again with the "{extra}" feature: {_tool_command(extra)}'
    if kind == "checkout":
        return f'Add the "{extra}" extra to this checkout: uv sync --all-extras'
    return f'Install the "{extra}" extra: uv pip install "capa-analyze[{extra}]"'


__all__ = ["LAB_EXTRAS", "InstallKind", "extra_remedy", "install_kind"]
