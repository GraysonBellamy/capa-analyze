"""A project folder: where everything derived from bundles is kept.

```
my_project/
├── capa-project.toml          name, the specimen database, the instrument registry, each
│                              run's bundle location and facts, group decisions
├── instrument/                the project's own registry, when it has one (instrument init)
├── recipes/default.toml       the project recipe (partial; over the defaults)
├── overrides/<run_id>.toml    per-run decisions with author, date, reason
├── inputs/<run_id>/           imported inputs (band tables), by content hash
├── analysis/<run_id>/         revisions and keyed products of each run (see pipeline)
├── groups/<group_id>/         revisions of each group's average
├── cache/                     disposable: frame indexes, IR cubes
└── exports/                   files for people
```

Bundles can live anywhere. The project keeps each run's last known location as
a hint beside its identity, so a moved bundle can be found again and checked by
its seal digest, and the manifest facts that place the run in a group
(:mod:`capa_analyze.project.groups`). A project is never created inside a bundle.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import tomli_w
from pydantic import BaseModel, ConfigDict, Field

from capa_analyze.bundle import Run
from capa_analyze.bundle.layout import refuse_inside_bundle
from capa_analyze.core.errors import CapaAnalyzeError, ProjectError
from capa_analyze.core.identity import RunIdentity
from capa_analyze.instrument import Registry
from capa_analyze.pipeline.inputs import InputStore
from capa_analyze.pipeline.products import ProductStore
from capa_analyze.pipeline.recipe import migrate
from capa_analyze.pipeline.revision import RevisionStore, write_atomic
from capa_analyze.project.groups import (
    Group,
    GroupConfig,
    GroupDecision,
    GroupSet,
    RunMeta,
    build_groups,
    check_group_id,
)
from capa_analyze.project.overrides import OverrideStore, SettingDecision

PROJECT_FILE = "capa-project.toml"
PROJECT_SCHEMA = 1
FOLDERS = ("recipes", "overrides", "analysis", "groups", "cache", "exports")
RECIPE_FILE = "recipes/default.toml"


def _reason(text: str | None) -> str | None:
    """A reason on one line, or None when none was given."""
    joined = " ".join((text or "").split())
    return joined or None


class RunLocation(BaseModel):
    """Where a run's bundle was last seen."""

    model_config = ConfigDict(frozen=True, extra="allow")

    path: str
    seal_digest: str | None = None
    meta: RunMeta | None = None


class ProjectConfig(BaseModel):
    """``capa-project.toml``."""

    model_config = ConfigDict(frozen=True, extra="allow", populate_by_name=True)

    schema_version: int = Field(default=PROJECT_SCHEMA, alias="schema")
    name: str
    specimen_database: str | None = None
    registry: str | None = None
    runs: dict[str, RunLocation] = Field(default_factory=dict)
    groups: dict[str, GroupConfig] = Field(default_factory=dict)


class Project:
    """An open project folder. Use :meth:`create` or :meth:`open`."""

    def __init__(self, root: Path, config: ProjectConfig) -> None:
        self.root = root
        self.config = config
        self.overrides = OverrideStore(root / "overrides")

    @classmethod
    def create(cls, root: str | Path, name: str | None = None) -> Project:
        """Make a new project in an empty or new folder.

        Raises:
            ProjectError: The folder holds other files, is already a project, or is
                inside another project.
            BundleError: The folder is inside a run bundle.
        """
        folder = Path(root).expanduser().absolute()
        refuse_inside_bundle(folder, "A project")
        for parent in folder.parents:
            if (parent / PROJECT_FILE).is_file():
                raise ProjectError(
                    f"{folder} is inside the project {parent}. Open that project, or choose a "
                    "folder outside it."
                )
        if (folder / PROJECT_FILE).exists():
            raise ProjectError(f"{folder} is already a project; open it instead")
        if folder.exists() and any(folder.iterdir()):
            raise ProjectError(f"{folder} is not empty; choose an empty or new folder")
        folder.mkdir(parents=True, exist_ok=True)
        for sub in FOLDERS:
            (folder / sub).mkdir()
        project = cls(folder, ProjectConfig(name=name or folder.name))
        project._write()
        return project

    @classmethod
    def open(cls, root: str | Path) -> Project:
        """Open an existing project.

        Raises:
            ProjectError: The folder is not a project or its file cannot be read.
        """
        folder = Path(root).expanduser().absolute()
        path = folder / PROJECT_FILE
        if not path.is_file():
            what = "does not exist" if not folder.exists() else f"has no {PROJECT_FILE}"
            raise ProjectError(
                f"{folder} is not a capa-analyze project: it {what}. Create a project there "
                '("capa-analyze project init", or New project in the desktop app), or give '
                "the folder of an existing one."
            )
        try:
            config = ProjectConfig.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
        except (ValueError, OSError) as exc:
            raise ProjectError(f"{path} cannot be read: {exc}") from exc
        for sub in FOLDERS:
            (folder / sub).mkdir(exist_ok=True)
        return cls(folder, config)

    def _write(self) -> None:
        data = self.config.model_dump(by_alias=True, exclude_none=True, mode="json")
        write_atomic(self.root / PROJECT_FILE, tomli_w.dumps(data))

    def _update(self, change: Callable[[ProjectConfig], ProjectConfig]) -> None:
        """Re-read the file, apply ``change`` and write it, so another process's
        additions since this one opened the project are kept."""
        path = self.root / PROJECT_FILE
        try:
            current = ProjectConfig.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise ProjectError(f"{path} cannot be read: {exc}") from exc
        updated = change(current)
        self.config = updated
        if updated != current:
            self._write()

    @property
    def name(self) -> str:
        """The project name."""
        return self.config.name

    @property
    def cache_dir(self) -> Path:
        """Disposable cache (frame indexes)."""
        return self.root / "cache"

    @property
    def exports_dir(self) -> Path:
        """Default folder for exports."""
        return self.root / "exports"

    @property
    def filters_dir(self) -> Path:
        """The project's own filter files; they stand beside the package's."""
        return self.root / "filters"

    @property
    def registry_path(self) -> Path | None:
        """The project's instrument registry folder, or None for the package's snapshot."""
        if self.config.registry is None:
            return None
        path = Path(self.config.registry)
        return path if path.is_absolute() else self.root / path

    def registry(self) -> Registry:
        """The instrument registry runs in this project are processed with.

        Raises:
            InstrumentError: The project names a folder that is not a registry.
        """
        path = self.registry_path
        return Registry(path) if path is not None else Registry.builtin()

    def use_registry(self, folder: Path) -> Registry:
        """Process this project's runs with the registry in ``folder`` from now on.

        A folder inside the project is recorded relative to it. Runs already
        processed keep their revisions; a run gets new product keys only where
        the entries it resolves to differ.

        Raises:
            InstrumentError: ``folder`` is not a registry.
        """
        target = Path(folder).expanduser().absolute()
        reg = Registry(target)
        try:
            recorded = target.relative_to(self.root).as_posix()
        except ValueError:
            recorded = str(target)
        self._update(lambda c: c.model_copy(update={"registry": recorded}))
        return reg

    def remember_run(
        self, identity: RunIdentity, bundle: Path, meta: RunMeta | None = None
    ) -> None:
        """Record where a run's bundle is, its seal digest and (when given) its facts."""
        known = self.config.runs.get(identity.run_id)
        if meta is None and known is not None and known.path == str(bundle):
            meta = known.meta
        location = RunLocation(path=str(bundle), seal_digest=identity.seal_digest, meta=meta)
        if known == location:
            return

        def change(config: ProjectConfig) -> ProjectConfig:
            return config.model_copy(update={"runs": {**config.runs, identity.run_id: location}})

        self._update(change)

    def remember_runs(self, runs: Sequence[tuple[RunIdentity, Path, RunMeta | None]]) -> None:
        """Record several runs' bundle locations, seals and facts in one write."""
        if not runs:
            return
        refuse_inside_bundle(self.root, "A project")

        def change(config: ProjectConfig) -> ProjectConfig:
            known = dict(config.runs)
            for identity, bundle, meta in runs:
                before = known.get(identity.run_id)
                kept = before.meta if before is not None and before.path == str(bundle) else None
                known[identity.run_id] = RunLocation(
                    path=str(bundle), seal_digest=identity.seal_digest, meta=meta or kept
                )
            return config.model_copy(update={"runs": known})

        self._update(change)

    def add(self, run: Run) -> None:
        """Add an open run to the project: its location, seal digest and group facts."""
        refuse_inside_bundle(self.root, "A project")
        self.remember_run(run.identity, run.path, RunMeta.from_run(run))

    def remove(self, run_id: str) -> None:
        """Forget a run: where its bundle is, and every group decision about it.

        Its revisions stay in the project folder and are its results again if the
        run is added back.

        Raises:
            ProjectError: The project does not have the run.
        """
        if run_id not in self.config.runs:
            raise ProjectError(f"{run_id} is not a run of this project.")

        def change(config: ProjectConfig) -> ProjectConfig:
            runs = {k: v for k, v in config.runs.items() if k != run_id}
            groups = {}
            for group_id, group in config.groups.items():
                kept = group.without(run_id)
                if kept != GroupConfig() or group == GroupConfig():
                    groups[group_id] = kept
            return config.model_copy(update={"runs": runs, "groups": groups})

        self._update(change)

    def run_ids(self) -> list[str]:
        """The runs the project knows, in run-id order."""
        return sorted(self.config.runs)

    def run_meta(self, run_id: str) -> RunMeta | None:
        """A run's group facts: the project's copy, else read from its bundle, else None."""
        location = self.config.runs.get(run_id)
        if location is None:
            return None
        if location.meta is not None:
            return location.meta
        try:
            return RunMeta.from_run(Run.open(location.path))
        except (CapaAnalyzeError, OSError, ValueError):
            return None

    # Groups

    def groups(self) -> GroupSet:
        """Every group of the project and the runs no group could take."""
        runs = {run_id: self.run_meta(run_id) for run_id in self.config.runs}
        return build_groups(runs, self.config.groups)

    def group(self, group_id: str) -> Group:
        """One group and its members.

        Raises:
            ProjectError: There is no such group.
        """
        return self.groups().get(group_id)

    def _change_group(self, group_id: str, change: Callable[[GroupConfig], GroupConfig]) -> None:
        check_group_id(group_id)

        def apply(config: ProjectConfig) -> ProjectConfig:
            group = change(config.groups.get(group_id, GroupConfig()))
            groups = {**config.groups, group_id: group}
            if group == GroupConfig():
                groups.pop(group_id)
            return config.model_copy(update={"groups": groups})

        self._update(apply)

    def exclude(self, group_id: str, run_id: str, reason: str | None, author: str) -> None:
        """Leave a run out of a group, with an optional reason.

        Raises:
            ProjectError: The group is unknown or the run is not a member.
        """
        group = self.group(group_id)
        if run_id not in group.members:
            raise ProjectError(f"{run_id} is not a member of {group_id}.")
        decision = GroupDecision(
            run_id=run_id, author=author, date=datetime.now(UTC), reason=_reason(reason)
        )

        def change(g: GroupConfig) -> GroupConfig:
            g = g.without(run_id)
            if run_id in group.matched:
                return g.model_copy(update={"exclude": (*g.exclude, decision)})
            return g  # it was in by hand: dropping the inclusion leaves it out

        self._change_group(group_id, change)

    def include(self, group_id: str, run_id: str, reason: str | None, author: str) -> None:
        """Put a run into a group (back in after an exclusion, or by hand).

        A group id the project does not have yet makes a group of hand-picked runs.

        Raises:
            ProjectError: The run is unknown to the project.
        """
        if run_id not in self.config.runs:
            raise ProjectError(f"{run_id} is not a run of this project; add its bundle first.")
        known = self.groups().groups.get(group_id)
        decision = GroupDecision(
            run_id=run_id, author=author, date=datetime.now(UTC), reason=_reason(reason)
        )

        def change(g: GroupConfig) -> GroupConfig:
            g = g.without(run_id)
            if known is None:
                return g.model_copy(update={"manual": True, "include": (*g.include, decision)})
            if run_id in known.matched:
                return g  # the rule places it here: no decision needed
            return g.model_copy(update={"include": (*g.include, decision)})

        self._change_group(group_id, change)

    def remove_group(self, group_id: str) -> None:
        """Remove a group of hand-picked runs and its decisions; its averages stay on disk.

        Raises:
            ProjectError: There is no such group, or its members come from the runs'
                facts (leave runs out of such a group instead).
        """
        group = self.group(group_id)
        if group.rule is not None:
            raise ProjectError(
                f"{group_id} is made from the runs' facts, so it cannot be removed; leave runs "
                "out of it instead."
            )

        def change(config: ProjectConfig) -> ProjectConfig:
            groups = {k: v for k, v in config.groups.items() if k != group_id}
            return config.model_copy(update={"groups": groups})

        self._update(change)

    def set_group_setting(
        self, group_id: str, path: str, value: object, reason: str | None, author: str
    ) -> None:
        """Change one recipe setting for a group's average (the group layer).

        Raises:
            ProjectError: The group is unknown.
        """
        self.group(group_id)
        decision = SettingDecision(
            value=value, author=author, date=datetime.now(UTC), reason=_reason(reason)
        )
        self._change_group(
            group_id,
            lambda g: g.model_copy(update={"settings": {**g.settings, path: decision}}),
        )

    def group_revisions(self, group_id: str) -> RevisionStore:
        """The revision store of a group's average."""
        check_group_id(group_id)
        return RevisionStore(self.root / "groups" / group_id)

    def location(self, run_id: str) -> RunLocation | None:
        """Where a run's bundle was last seen, or None."""
        return self.config.runs.get(run_id)

    @property
    def recipe_path(self) -> Path:
        """The project recipe file."""
        return self.root / RECIPE_FILE

    def recipe_data(self) -> dict[str, object] | None:
        """The project recipe as plain data (migrated), or None when the project has none.

        Raises:
            ProjectError: The file cannot be read.
        """
        if not self.recipe_path.is_file():
            return None
        try:
            return migrate(tomllib.loads(self.recipe_path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise ProjectError(f"{self.recipe_path} cannot be read: {exc}") from exc

    def write_recipe(self, text: str) -> Path:
        """Replace the project recipe with TOML text (checked first).

        Raises:
            ProjectError: The text is not TOML.
        """
        try:
            tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ProjectError(f"The recipe is not valid TOML: {exc}") from exc
        write_atomic(self.recipe_path, text)
        return self.recipe_path

    def set_specimen_database(self, path: Path | None) -> None:
        """Name the specimen database this project uses (None to clear); its full path is kept."""
        value = None if path is None else str(Path(path).expanduser().absolute())
        if self.config.specimen_database == value:
            return
        self.config = self.config.model_copy(update={"specimen_database": value})
        self._write()

    def products(self, run_id: str) -> ProductStore:
        """The keyed products of a run."""
        self.overrides.path(run_id)
        return ProductStore(self.root / "analysis" / run_id / "store")

    def inputs(self, run_id: str) -> InputStore:
        """The imported inputs of a run (band tables)."""
        self.overrides.path(run_id)
        return InputStore(self.root / "inputs" / run_id, run_id)

    def revisions(self, run_id: str) -> RevisionStore:
        """The revision store of a run."""
        self.overrides.path(run_id)  # rejects ids that are not safe file names
        return RevisionStore(self.root / "analysis" / run_id)
