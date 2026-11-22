"""A one-page report as a figure (for PDF), and figures as inline SVG (for HTML).

The page is A4 portrait: a title and subtitle, the key facts in two columns,
up to 14 notes (QA findings, exclusions), and three panels drawn as the
stand-alone figures are (:func:`capa_analyze.plotting.figures.draw`).
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import TYPE_CHECKING

from capa_analyze.plotting.figures import GroupPanel, RunPanel, draw, require_matplotlib
from capa_analyze.plotting.style import INK

if TYPE_CHECKING:
    from matplotlib.figure import Figure

A4 = (8.27, 11.69)
"""Inches."""
MAX_NOTES = 14
FACT_ROWS = 14


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def report_page(
    title: str,
    subtitle: str,
    facts: Sequence[tuple[str, str]],
    notes: Sequence[str],
    panels: Sequence[tuple[GroupPanel | RunPanel, str]],
) -> Figure:
    """One A4 page: facts, notes and up to three panels.

    Args:
        title: The run or group.
        subtitle: Revision and date.
        facts: ``(label, value)`` pairs; the first 28 are shown, in two columns.
        notes: Lines of text (QA findings, exclusions); the first 14 are shown.
        panels: ``(panel, title)``; the first three are drawn.

    Returns:
        A :class:`matplotlib.figure.Figure`.
    """
    require_matplotlib()
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=A4)
    fig.text(0.06, 0.965, _clip(title, 70), fontsize=14, weight="bold", color=INK)
    fig.text(0.06, 0.945, _clip(subtitle, 110), fontsize=8, color=INK)
    y0, step = 0.915, 0.0155
    for i, (label, value) in enumerate(facts[: 2 * FACT_ROWS]):
        x = 0.06 if i < FACT_ROWS else 0.52
        y = y0 - (i % FACT_ROWS) * step
        fig.text(x, y, _clip(label, 33), fontsize=7.5, color="#555555")
        fig.text(x + 0.235, y, _clip(value, 28), fontsize=7.5, color=INK)
    y = y0 - FACT_ROWS * step - 0.01
    if notes:
        fig.text(0.06, y, "Notes", fontsize=8, weight="bold", color=INK)
        for j, note in enumerate(notes[:MAX_NOTES]):
            fig.text(0.06, y - (j + 1) * 0.0135, _clip(note, 140), fontsize=6.5, color=INK)
        if len(notes) > MAX_NOTES:
            more = f"... and {len(notes) - MAX_NOTES} more (see the QA list)"
            fig.text(0.06, y - (MAX_NOTES + 1) * 0.0135, more, fontsize=6.5, color="#555555")
    grid = fig.add_gridspec(
        2, 2, left=0.08, right=0.97, bottom=0.05, top=0.44, hspace=0.45, wspace=0.28
    )
    slots = [grid[0, 0], grid[0, 1], grid[1, :]]
    for (panel, panel_title), slot in zip(panels[:3], slots, strict=False):
        draw(fig.add_subplot(slot), panel, panel_title)
    return fig


def svg(figure: Figure) -> str:
    """The figure as an ``<svg>`` element for inline HTML (no XML header)."""
    buffer = io.StringIO()
    figure.savefig(buffer, format="svg", bbox_inches="tight")
    text = buffer.getvalue()
    return text[text.index("<svg") :]


__all__ = ["A4", "report_page", "svg"]
