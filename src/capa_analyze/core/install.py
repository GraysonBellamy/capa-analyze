"""What kind of install this is, and how to add an optional feature to it.

A feature missing from an install is added in a different way on each kind:
the lab installer puts capa-analyze in its own tool environment, a checkout
of the source syncs its extras with uv, and any other environment installs
the extra with pip.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

InstallKind = Literal["lab", "checkout", "package"]

LAB_EXTRAS = frozenset({"gui", "plots", "excel"})
"""The extras the lab installer puts on every PC (the ``app`` extra)."""


def install_kind() -> InstallKind:
    """``lab`` for the installer's tool environment, ``checkout`` for a source
    checkout, else ``package``."""
    if (Path(sys.prefix) / "uv-receipt.toml").is_file():
        return "lab"
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    if package.parent.name == "src" and (root / "pyproject.toml").is_file():
        return "checkout"
    return "package"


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
    if kind == "checkout":
        return f'Add the "{extra}" extra to this checkout: uv sync --all-extras'
    return f'Install the "{extra}" extra: uv pip install "capa-analyze[{extra}]"'


__all__ = ["LAB_EXTRAS", "InstallKind", "extra_remedy", "install_kind"]
