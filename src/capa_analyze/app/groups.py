"""Groups in a project: their recipe, their members' results, the average.

Shared by the command line, the API and the GUI:

1. a group's members come from the project's rule and decisions
   (:mod:`capa_analyze.project.groups`);
2. each member contributes its **accepted** revision; a member without one
   stops the group with a message naming it;
3. the recipe is the project recipe with the group's own settings
   over them (its ``[replicates]`` section is what averaging reads);
4. :func:`capa_analyze.pipeline.group.average_group` publishes the average, or
   finds it already published with the same key;
5. the group revision is accepted unless someone accepted another one meanwhile.

```python
result = average(project, "red_oak/25kW_21O2").result
result.average.to_frame()      # polars: time_s, mass_g, mass_g_sem, mass_n, ...
result.summary["statistics"]   # per-run metrics: mean, sd, n
result.export("out/")               # averaged.csv and the workbook
```
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from capa_analyze.app.results import QaReport, Result, Table
from capa_analyze.core.errors import CapaAnalyzeError, ConflictError
from capa_analyze.export import DEFAULT_DATA, DEFAULT_FORMATS, export_group
from capa_analyze.pipeline.group import PRODUCT_AVG, Decisions, average_group
from capa_analyze.pipeline.process import SUMMARY
from capa_analyze.pipeline.recipe import Recipe, diff, resolve
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project import Group, Project


class GroupResult:
    """A group revision: the average of its members.

    Args:
        revision: The group revision.
        project: The project, to read the members' revisions (some exports need them).
    """

    def __init__(self, revision: Revision, project: Project | None = None) -> None:
        if revision.kind != "group":
            raise CapaAnalyzeError(f"Revision {revision.rev_id} is not a group's average.")
        self.revision = revision
        self.project = project

    def __repr__(self) -> str:
        return f"GroupResult({self.group_id!r}, {self.rev_id!r})"

    @property
    def group_id(self) -> str:
        """The group."""
        group_id = self.revision.group_id
        assert group_id is not None
        return group_id

    @property
    def rev_id(self) -> str:
        """Revision id."""
        return self.revision.rev_id

    @property
    def path(self) -> Path:
        """Revision folder."""
        return self.revision.path

    @cached_property
    def average(self) -> Table:
        """The average (``product_avg.parquet``)."""
        return Table(self.revision.table(PRODUCT_AVG))

    @property
    def members(self) -> list[dict[str, Any]]:
        """Each member: ``run_id``, ``rev_id``, ``seal_digest``, ``product_sha256``."""
        return list(self.revision.manifest["group"]["members"])

    @property
    def excluded(self) -> list[dict[str, Any]]:
        """Runs left out, with who, when and why."""
        return list(self.revision.manifest["group"].get("excluded", []))

    @cached_property
    def summary(self) -> dict[str, Any]:
        """Per-run metrics and their statistics, the peak of the mean."""
        return dict(self.revision.json(SUMMARY))

    @cached_property
    def qa(self) -> QaReport:
        """The group's findings."""
        return QaReport(tuple(self.revision.json("qa.json")))

    @cached_property
    def recipe(self) -> Recipe:
        """The resolved recipe the average used."""
        return Recipe.from_toml(self.revision.text("recipe.resolved.toml"))

    def member_revisions(self) -> list[Revision]:
        """The members' run revisions, in run-id order.

        Raises:
            CapaAnalyzeError: No project was given, or a member revision is gone.
        """
        if self.project is None:
            raise CapaAnalyzeError("Open the group result with its project to read its members.")
        return [self.project.revisions(m["run_id"]).load(m["rev_id"]) for m in self.members]

    @property
    def runs(self) -> list[Result]:
        """The members' results, in run-id order."""
        return [Result(rev) for rev in self.member_revisions()]

    def export(
        self,
        folder: str | Path,
        data: Sequence[str] = DEFAULT_DATA["group"],
        formats: Sequence[str] = DEFAULT_FORMATS,
        also: Sequence[str] = (),
    ) -> list[Path]:
        """Write the average in the chosen formats, and other items, into a folder.

        Args:
            folder: Where to write.
            data: ``average``.
            formats: ``excel``, ``csv``, ``parquet``; every format holds the same columns.
            also: ``plots``, ``report``.

        Raises:
            CapaAnalyzeError: An unknown name.
        """
        members = self.member_revisions() if self.project is not None else []
        return export_group(self.revision, members, Path(folder), data, formats, also)


def group_recipe(project: Project, group: Group) -> Recipe:
    """The recipe a group is averaged with: the project recipe and the group's settings.

    Raises:
        CapaAnalyzeError: A setting is not valid.
    """
    return resolve(project.recipe_data(), group_settings=group.config.recipe_settings())


def decisions(group: Group) -> Decisions:
    """A group's decisions as plain records for its revision."""

    def plain(d: Any) -> dict[str, Any]:
        return d.model_dump(mode="json")  # type: ignore[no-any-return]

    return Decisions(
        excluded=tuple(plain(d) for d in group.excluded),
        included=tuple(plain(d) for d in group.included),
        settings={path: plain(d) for path, d in group.config.settings.items()},
        rule=group.rule,
    )


def member_revisions(project: Project, group: Group) -> list[Revision]:
    """The accepted revision of every member, in run-id order.

    Raises:
        CapaAnalyzeError: The group has no members, or a member has no accepted revision.
    """
    if not group.members:
        raise CapaAnalyzeError(f"Group {group.id} has no runs.")
    out = []
    for run_id in group.members:
        store = project.revisions(run_id)
        rev_id = store.current()
        if rev_id is None:
            raise CapaAnalyzeError(
                f"{run_id} has no accepted revision. Process it, leave it out of {group.id} "
                "with a reason, or remove it from the project if it cannot be processed."
            )
        out.append(store.load(rev_id))
    return out


@dataclass(frozen=True)
class GroupOutcome:
    """An averaged group.

    Attributes:
        result: The group revision.
        reused: True when an identical average was already published.
        accepted: True when it is the group's accepted revision.
        conflict: Why it was not accepted, or None.
    """

    result: GroupResult
    reused: bool
    accepted: bool
    conflict: str | None


def average(project: Project, group_id: str, *, accept: bool = True) -> GroupOutcome:
    """Average a group's members' accepted results and publish (or reuse) the average.

    Raises:
        ProjectError: There is no such group.
        CapaAnalyzeError: A member has no accepted revision, or averaging failed.
    """
    group = project.group(group_id)
    members = member_revisions(project, group)
    recipe = group_recipe(project, group)
    store = project.group_revisions(group.id)
    expected = store.current()
    revision, reused = average_group(group.id, members, recipe, store, decisions(group))
    accepted, conflict = expected == revision.rev_id, None
    if accept and not accepted:
        try:
            store.accept(revision.rev_id, expected)
            accepted = True
        except ConflictError as exc:
            conflict = str(exc)
    return GroupOutcome(GroupResult(revision, project), reused, accepted, conflict)


def current_group_result(project: Project, group_id: str) -> GroupResult | None:
    """The accepted average of a group, or None."""
    store = project.group_revisions(group_id)
    rev_id = store.current()
    return None if rev_id is None else GroupResult(store.load(rev_id), project)


def currency(project: Project, run_id: str, recipe: Recipe, version: str) -> tuple[str, str | None]:
    """Whether a run's accepted result is up to date, and why not.

    Returns:
        ``("none", None)`` without an accepted revision; ``("current", None)``
        when it was made with this recipe, this code version and the bundle copy
        the project knows; else ``("stale", why)``, the reasons in words.
    """
    store = project.revisions(run_id)
    rev_id = store.current()
    if rev_id is None:
        return "none", None
    location = project.location(run_id)
    if location is None:
        return "stale", "the project does not know where its bundle is"
    rev = store.load(rev_id)
    if rev.kind != "run":
        return "stale", "its accepted revision is not a run's"
    reasons = []
    if rev.run.seal_digest != location.seal_digest:
        reasons.append("made from another copy of the bundle")
    try:
        prov = rev.json("provenance.json")
    except (OSError, ValueError):
        return "stale", "its provenance cannot be read"
    if prov.get("recipe_sha256") != recipe.digest():
        reasons.append(_recipe_change(rev, recipe))
    made_with = prov.get("code", {}).get("version")
    if made_with != version:
        reasons.append(f"made with capa-analyze {made_with}; this is {version}")
    return ("stale", "; ".join(reasons)) if reasons else ("current", None)


def _recipe_change(rev: Revision, recipe: Recipe) -> str:
    try:
        old = Recipe.from_toml(rev.text("recipe.resolved.toml"))
    except (OSError, ValueError, CapaAnalyzeError):
        return "its recipe changed"
    before, now = old.ir.radiometry.background, recipe.ir.radiometry.background
    if (before.provider, before.table) != (now.provider, now.table):
        if now.provider == "band_table" and before.provider != "band_table":
            return "its background is now its imported band table"
        if now.provider == "band_table":
            return "its background is now another imported band table"
        return f"its background is now from the {now.provider.replace('_', ' ')}"
    paths = [path for path, _, _ in diff(old, recipe)]
    if not paths:
        return "its recipe changed"
    more = f" and {len(paths) - 3} more" if len(paths) > 3 else ""
    return "its recipe changed: " + ", ".join(paths[:3]) + more


def is_current(project: Project, run_id: str, recipe: Recipe, version: str) -> bool:
    """True when a run's accepted revision was made with this recipe, this code version
    and the bundle copy the project knows: :func:`batch` then leaves it as it is."""
    return currency(project, run_id, recipe, version)[0] == "current"


__all__ = [
    "GroupOutcome",
    "GroupResult",
    "average",
    "currency",
    "current_group_result",
    "decisions",
    "group_recipe",
    "is_current",
    "member_revisions",
]
