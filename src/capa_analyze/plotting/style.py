"""The paper style: production's figure settings (``average.py`` in the research repo)."""

from __future__ import annotations

from typing import Any

INK = "#222222"
BLUE = "#2a78d6"
GRAY = "#8a8a8a"

RC: dict[str, Any] = {
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
}
"""matplotlib settings, applied with ``matplotlib.rc_context`` while a figure is made and saved."""

FIGSIZE = (6.5, 4.2)
"""Inches, production's group figures."""
