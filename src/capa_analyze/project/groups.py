"""Replicate groups: which runs of a project are averaged together.

A run's place comes from the facts its manifest records at the rig: the
material, the target heat flux, the nominal oxygen fraction of the purge and
the nominal thickness. Runs that share all four form an **automatic group**.
Its id is the research repo's folder name for the condition,
``<material>/<flux>kW_<oxygen>O2`` (``red_oak/25kW_21O2``); the thickness joins
the id (``_7mm``) only when two thicknesses share the rest.

The project keeps those facts beside each run's location
(``capa-project.toml``, ``[runs."<run_id>".meta]``), so groups can be listed
and averaged while the bundles are offline.

A person can change a group, each change with author and date (and an optional
reason), in ``capa-project.toml``:

```toml
[groups."red_oak/25kW_21O2"]

[[groups."red_oak/25kW_21O2".exclude]]
run_id = "2026-11-12_162452_OX25_RO-65"
author = "gbellamy"
date = 2026-11-20T15:02:00Z
reason = "specimen cracked at 300 s"

[groups."red_oak/25kW_21O2".settings."replicates.length"]
value = "available"
author = "gbellamy"
date = 2026-11-20T15:03:00Z
reason = "keep the long tail of RO-72"
```

``include`` adds a run that the rule puts elsewhere; ``manual = true`` makes
a group of hand-picked runs (its includes only). ``settings`` is the group
layer of the recipe (``pipeline.recipe.resolve``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from capa_analyze.bundle import Run
from capa_analyze.core.errors import ProjectError
from capa_analyze.project.overrides import SettingDecision

_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")
_RESERVED = {"revisions", "staging", "current"}


def check_group_id(group_id: str) -> str:
    """Return ``group_id`` when it can name a folder under ``groups/``.

    One to three segments separated by ``/``, each of letters, digits and
    ``_ . + -``, not starting with a dot, none named ``revisions``, ``staging``
    or ``current``.

    Raises:
        ProjectError: It cannot.
    """
    parts = group_id.split("/")
    if not 1 <= len(parts) <= 3 or any(
        not _SEGMENT.match(p) or p.lower() in _RESERVED for p in parts
    ):
        raise ProjectError(
            f"{group_id!r} cannot be a group id: use one to three parts separated by '/', each "
            "of letters, digits and _ . + -"
        )
    return group_id


class RunMeta(BaseModel):
    """The facts of a run that place it in a group, from its manifest.

    Attributes:
        material: ``sample.material`` (``"Red Oak"``).
        target_flux_kw_m2: ``sample.extra.target_flux_kw_m2``.
        o2_mole_fraction: ``sample.extra.o2_mole_fraction_nominal``.
        nominal_thickness_mm: ``sample.extra.nominal_thickness_mm``, else
            ``sample.thickness_mm``.
        sample_id: ``sample.id``.
        started_utc: Run start, ISO 8601.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    material: str | None = None
    target_flux_kw_m2: float | None = None
    o2_mole_fraction: float | None = None
    nominal_thickness_mm: float | None = None
    sample_id: str | None = None
    started_utc: str | None = None

    @classmethod
    def from_run(cls, run: Run) -> RunMeta:
        """The facts of an open run."""
        sample = run.manifest.sample
        extra: Mapping[str, Any] = {} if sample is None else sample.extra
        thickness = _number(extra.get("nominal_thickness_mm"))
        if thickness is None and sample is not None:
            thickness = sample.thickness_mm
        return cls(
            material=None if sample is None else sample.material,
            target_flux_kw_m2=_number(extra.get("target_flux_kw_m2")),
            o2_mole_fraction=run.oxygen_fraction,
            nominal_thickness_mm=thickness,
            sample_id=None if sample is None else sample.id,
            started_utc=run.manifest.started_utc.isoformat(),
        )

    def missing(self) -> list[str]:
        """The facts a group needs that this run lacks."""
        names = ("material", "target_flux_kw_m2", "o2_mole_fraction")
        return [name for name in names if getattr(self, name) is None]


def _number(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_") or "unknown"


def automatic_id(meta: RunMeta, with_thickness: bool = False) -> str:
    """The automatic group id of a run, as the research repo names the folder.

    ``Red Oak``, 25 kW/m², oxygen 0.209 → ``red_oak/25kW_21O2``.

    Raises:
        ProjectError: A fact the id needs is not recorded.
    """
    missing = meta.missing()
    if missing:
        raise ProjectError(f"the manifest does not record {', '.join(missing)}")
    assert meta.material is not None
    assert meta.target_flux_kw_m2 is not None
    assert meta.o2_mole_fraction is not None
    oxygen = round(meta.o2_mole_fraction * 100)
    condition = f"{meta.target_flux_kw_m2:g}kW_{oxygen}O2"
    if with_thickness and meta.nominal_thickness_mm is not None:
        condition += f"_{meta.nominal_thickness_mm:g}mm"
    return f"{_slug(meta.material)}/{condition}"


def _rule_key(meta: RunMeta) -> tuple[str, float, float, float | None]:
    assert meta.material is not None
    assert meta.target_flux_kw_m2 is not None
    assert meta.o2_mole_fraction is not None
    thickness = None if meta.nominal_thickness_mm is None else round(meta.nominal_thickness_mm, 3)
    return (
        _slug(meta.material),
        round(meta.target_flux_kw_m2, 3),
        round(meta.o2_mole_fraction, 3),
        thickness,
    )


class GroupDecision(BaseModel):
    """A run put into or taken out of a group by a person."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    author: str
    date: datetime
    reason: str | None = None


class GroupConfig(BaseModel):
    """A group's decisions, ``[groups."<id>"]`` in ``capa-project.toml``.

    Attributes:
        manual: True for a group of hand-picked runs (its includes only).
        include: Runs added by hand.
        exclude: Runs left out, each with who, when and any reason given.
        settings: The group's recipe settings (dotted paths), each with who and when.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    manual: bool = False
    include: tuple[GroupDecision, ...] = ()
    exclude: tuple[GroupDecision, ...] = ()
    settings: dict[str, SettingDecision] = Field(default_factory=dict)

    def recipe_settings(self) -> dict[str, Any]:
        """The settings as dotted paths and values, for ``pipeline.recipe.resolve``."""
        return {path: d.value for path, d in self.settings.items()}

    def without(self, run_id: str) -> GroupConfig:
        """A copy with no decision about ``run_id``."""
        return self.model_copy(
            update={
                "include": tuple(d for d in self.include if d.run_id != run_id),
                "exclude": tuple(d for d in self.exclude if d.run_id != run_id),
            }
        )


@dataclass(frozen=True)
class Group:
    """A group and its members.

    Attributes:
        id: Group id.
        members: Run ids averaged, in run-id order (production's file order).
        excluded: Exclusions that removed a run the rule placed here.
        included: Inclusions that added a run.
        rule: The shared facts of an automatic group, or None for a manual one.
        config: The group's decisions.
        matched: Runs the rule places here, before any decision.
    """

    id: str
    members: tuple[str, ...]
    excluded: tuple[GroupDecision, ...]
    included: tuple[GroupDecision, ...]
    rule: dict[str, Any] | None
    config: GroupConfig
    matched: tuple[str, ...] = ()


@dataclass(frozen=True)
class GroupSet:
    """Every group of a project, and the runs no group could take.

    Attributes:
        groups: Group id to group, sorted by id.
        unplaced: Run id to why it is in no automatic group.
    """

    groups: dict[str, Group]
    unplaced: dict[str, str]

    def get(self, group_id: str) -> Group:
        """One group.

        Raises:
            ProjectError: There is no such group.
        """
        group = self.groups.get(group_id)
        if group is None:
            known = ", ".join(self.groups) or "none"
            raise ProjectError(f"There is no group {group_id!r}. Groups: {known}.")
        return group


def build_groups(
    runs: Mapping[str, RunMeta | None], configs: Mapping[str, GroupConfig]
) -> GroupSet:
    """Place runs in groups by the rule, then apply each group's decisions.

    Args:
        runs: Run id to its facts (None when they cannot be read).
        configs: Group id to its decisions.
    """
    unplaced: dict[str, str] = {}
    by_key: dict[tuple[str, float, float, float | None], list[str]] = {}
    metas: dict[str, RunMeta] = {}
    for run_id, meta in runs.items():
        if meta is None:
            unplaced[run_id] = (
                "its bundle is not reachable and the project has no copy of its facts"
            )
            continue
        missing = meta.missing()
        if missing:
            unplaced[run_id] = f"the manifest does not record {', '.join(missing)}"
            continue
        metas[run_id] = meta
        by_key.setdefault(_rule_key(meta), []).append(run_id)

    thicknesses: dict[tuple[str, float, float], set[float | None]] = {}
    for key in by_key:
        thicknesses.setdefault(key[:3], set()).add(key[3])
    automatic: dict[str, tuple[list[str], dict[str, Any]]] = {}
    for key, ids in by_key.items():
        meta = metas[ids[0]]
        group_id = automatic_id(meta, with_thickness=len(thicknesses[key[:3]]) > 1)
        rule: dict[str, Any] = {
            "material": meta.material,
            "target_flux_kw_m2": meta.target_flux_kw_m2,
            "o2_mole_fraction": meta.o2_mole_fraction,
            "nominal_thickness_mm": meta.nominal_thickness_mm,
        }
        automatic[group_id] = (ids, rule)

    groups: dict[str, Group] = {}
    for group_id in sorted(set(automatic) | set(configs)):
        config = configs.get(group_id, GroupConfig())
        ids, found = automatic.get(group_id, ([], None))
        base: set[str] = set() if config.manual else set(ids)
        excluded = tuple(d for d in config.exclude if d.run_id in base)
        included = tuple(d for d in config.include if d.run_id in runs)
        members = (base - {d.run_id for d in config.exclude}) | {d.run_id for d in included}
        groups[group_id] = Group(
            group_id,
            tuple(sorted(members)),
            excluded,
            included,
            None if config.manual else found,
            config,
            tuple(sorted(base)),
        )
    return GroupSet(groups, unplaced)


__all__ = [
    "Group",
    "GroupConfig",
    "GroupDecision",
    "GroupSet",
    "RunMeta",
    "automatic_id",
    "build_groups",
    "check_group_id",
]
