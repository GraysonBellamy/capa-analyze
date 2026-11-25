"""Where a project's runs and groups stand, for ``project status`` and the run list.

Read from the project folder only, so it works while the bundles are offline:

- a run's **state**: ``none`` (no accepted result), ``current`` (made with the
  run's recipe as it is now, this version of capa-analyze and the bundle copy
  the project knows) or ``stale``, with why (:func:`~capa_analyze.app.groups.currency`);
- its worst QA finding, the groups it is in and the groups it was left out of;
- a group's **average**: ``none``, ``current`` (made from its members'
  accepted results as they are now) or ``stale``, with why.

Whether a bundle can be reached is a separate call, :func:`bundle_state`: on
a network share that is the slow part, and the GUI asks it in the background.

```python
status = project_status(project)
[r.run_id for r in status.runs.values() if r.needs_processing]
status.groups["red_oak/25kW_21O2"].state      # "current"
bundle_state(project, run_id)                 # "found", "missing" or "other copy"
```
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from capa_analyze import __version__
from capa_analyze.app import processing
from capa_analyze.app.groups import currency, current_group_result
from capa_analyze.bundle.integrity import seal_digest
from capa_analyze.bundle.layout import MANIFEST
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project import Group, Project


@dataclass(frozen=True)
class RunStatus:
    """One run of the project.

    Attributes:
        run_id: The run.
        sample_id: The sample, from the facts the project keeps.
        started_utc: Run start, ISO 8601.
        path: Where the project last saw its bundle.
        accepted: The accepted revision, or None.
        worst_qa: The accepted revision's worst finding, or None.
        state: ``none``, ``current`` or ``stale``.
        why: Why it is stale (or why its state cannot be told), else None.
        groups: The groups it is averaged in.
        left_out_of: The groups it was left out of.
        unplaced: Why it is in no automatic group, or None.
        qa: The accepted revision's finding codes, most severe first.
    """

    run_id: str
    sample_id: str | None
    started_utc: str | None
    path: str | None
    accepted: str | None
    worst_qa: str | None
    state: str
    why: str | None
    groups: tuple[str, ...]
    left_out_of: tuple[str, ...]
    unplaced: str | None
    qa: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """The sample id, else the run id."""
        return self.sample_id or self.run_id

    @property
    def needs_processing(self) -> bool:
        """True when it has no accepted result or the result is out of date."""
        return self.state != "current"


@dataclass(frozen=True)
class GroupStatus:
    """One group of the project.

    Attributes:
        group_id: The group.
        rule: The shared facts of an automatic group, or None for a hand-picked one.
        members: Run ids averaged.
        excluded: Run ids left out.
        accepted: The accepted average's revision, or None.
        state: ``none``, ``current`` or ``stale``.
        why: Why it is stale, or why it cannot be averaged yet, else None.
    """

    group_id: str
    rule: dict[str, Any] | None
    members: tuple[str, ...]
    excluded: tuple[str, ...]
    accepted: str | None
    state: str
    why: str | None


@dataclass(frozen=True)
class ProjectStatus:
    """Every run and group of a project.

    Attributes:
        name: The project name.
        runs: Run id to its status, in run-id order.
        groups: Group id to its status, in group-id order.
        unplaced: Run id to why it is in no automatic group.
    """

    name: str
    runs: dict[str, RunStatus]
    groups: dict[str, GroupStatus]
    unplaced: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Plain data for JSON."""
        runs = []
        for r in self.runs.values():
            line = asdict(r)
            line["group"] = r.groups[0] if r.groups else None
            line["groups"] = list(r.groups)
            line["left_out_of"] = list(r.left_out_of)
            line["qa"] = list(r.qa)
            runs.append(line)
        return {
            "project": self.name,
            "runs": runs,
            "groups": [{**asdict(g), "group": g.group_id} for g in self.groups.values()],
            "unplaced": dict(self.unplaced),
        }


def run_state(project: Project, run_id: str) -> tuple[str, str | None]:
    """``(state, why)`` of one run, as :class:`RunStatus` has them."""
    try:
        recipe, _ = processing.run_recipe(project, run_id)
    except CapaAnalyzeError as exc:
        accepted = project.revisions(run_id).current()
        return ("none" if accepted is None else "stale"), f"its recipe is not valid: {exc}"
    return currency(project, run_id, recipe, __version__)


def _group_status(project: Project, group: Group, labels: dict[str, str]) -> GroupStatus:
    result = current_group_result(project, group.id)
    accepted = {r: project.revisions(r).current() for r in group.members}
    missing = [labels.get(r, r) for r, rev in accepted.items() if rev is None]
    waiting = f"no result yet for {', '.join(missing)}" if missing else None
    if result is None:
        state, why = "none", waiting
    else:
        made = {m["run_id"]: m["rev_id"] for m in result.members}
        joined = [labels.get(r, r) for r in accepted if r not in made]
        gone = [labels.get(r, r) for r in made if r not in accepted]
        newer = [labels.get(r, r) for r, rev in accepted.items() if r in made and rev != made[r]]
        reasons = []
        if joined:
            reasons.append(f"{', '.join(joined)} joined")
        if gone:
            reasons.append(f"{', '.join(gone)} left")
        if newer:
            reasons.append(f"newer results for {', '.join(newer)}")
        if waiting:
            reasons.append(waiting)
        state = "stale" if joined or gone or newer else "current"
        why = "; ".join(reasons) or None
    return GroupStatus(
        group.id,
        group.rule,
        group.members,
        tuple(d.run_id for d in group.excluded),
        None if result is None else result.rev_id,
        state,
        why,
    )


def _codes(rev: Revision) -> tuple[str, ...]:
    """A revision's finding codes; none when its record cannot be read."""
    try:
        items = rev.json("qa.json")
    except (OSError, ValueError, CapaAnalyzeError):
        return ()
    return tuple(str(i.get("code")) for i in items if isinstance(i, dict))


def project_status(project: Project) -> ProjectStatus:
    """Every run's and group's state, from the project folder only."""
    found = project.groups()
    member_of: dict[str, list[str]] = {}
    left_out: dict[str, list[str]] = {}
    for group in found.groups.values():
        for run_id in group.members:
            member_of.setdefault(run_id, []).append(group.id)
        for decision in group.excluded:
            left_out.setdefault(decision.run_id, []).append(group.id)
    runs: dict[str, RunStatus] = {}
    for run_id in project.run_ids():
        meta = project.run_meta(run_id)
        location = project.location(run_id)
        rev_id = project.revisions(run_id).current()
        worst = None
        codes: tuple[str, ...] = ()
        if rev_id is not None:
            rev = project.revisions(run_id).load(rev_id)
            worst = rev.manifest.get("summary", {}).get("worst_qa")
            codes = _codes(rev)
        state, why = run_state(project, run_id)
        runs[run_id] = RunStatus(
            run_id=run_id,
            sample_id=None if meta is None else meta.sample_id,
            started_utc=None if meta is None else meta.started_utc,
            path=None if location is None else location.path,
            accepted=rev_id,
            worst_qa=worst,
            state=state,
            why=why,
            groups=tuple(member_of.get(run_id, ())),
            left_out_of=tuple(left_out.get(run_id, ())),
            unplaced=found.unplaced.get(run_id),
            qa=codes,
        )
    labels = {r.run_id: r.label for r in runs.values()}
    groups = {g.id: _group_status(project, g, labels) for g in found.groups.values()}
    return ProjectStatus(project.name, runs, groups, dict(found.unplaced))


def bundle_state(project: Project, run_id: str) -> str:
    """Whether a run's bundle is where the project last saw it.

    Returns:
        ``found``; ``missing`` (no bundle there, or the place cannot be read);
        or ``other copy`` (a bundle is there, but its seal is not the one the
        project saw).
    """
    location = project.location(run_id)
    if location is None:
        return "missing"
    folder = Path(location.path)
    try:
        if not (folder / MANIFEST).is_file():
            return "missing"
        digest = seal_digest(folder)
    except OSError:
        return "missing"
    if location.seal_digest and digest != location.seal_digest:
        return "other copy"
    return "found"


__all__ = [
    "GroupStatus",
    "ProjectStatus",
    "RunStatus",
    "bundle_state",
    "project_status",
    "run_state",
]
