"""How the app names a project's groups and runs, the same on every tab.

A run is named by its sample (``SYN_RO-01``) and a group by its material and
test condition (``Red Oak · 25 kW, 21 % O₂``); the ids stay in the tooltips.
"""

from __future__ import annotations

from typing import Any

from capa_analyze.project import Project


def condition(group_id: str, rule: dict[str, Any] | None) -> str | None:
    """``25 kW, 21 % O₂`` from an automatic group's rule, or None without one."""
    if not rule or rule.get("target_flux_kw_m2") is None or rule.get("o2_mole_fraction") is None:
        return None
    text = f"{rule['target_flux_kw_m2']:g} kW, {100 * rule['o2_mole_fraction']:.0f} % O₂"
    if group_id.endswith("mm") and rule.get("nominal_thickness_mm") is not None:
        text += f", {rule['nominal_thickness_mm']:g} mm"
    return text


def group_name(group_id: str, rule: dict[str, Any] | None) -> str:
    """``Red Oak · 25 kW, 21 % O₂``; a hand-picked group keeps its id."""
    shown = condition(group_id, rule)
    if shown is None:
        return group_id
    material = rule.get("material") if rule else None
    return f"{material} · {shown}" if material else shown


def run_name(project: Project | None, run_id: str) -> str:
    """The run's sample id, else its run id."""
    meta = None if project is None else project.run_meta(run_id)
    return meta.sample_id if meta is not None and meta.sample_id else run_id


__all__ = ["condition", "group_name", "run_name"]
