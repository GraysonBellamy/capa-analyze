"""Stable public API.

Names listed in ``__all__`` are the supported surface for scripts and
notebooks. ``tests/unit/test_public_api.py`` holds a snapshot of this list, so
adding or removing a name is always a deliberate, reviewed change.

```python
import capa_analyze.api as ca

run = ca.open_run(".../2026-11-09_154440_OX25_RO-70")
run.windows["baseline"], run.channel("balance.mass"), run.health().qa

ca.import_band_table(run, "cavity/RO-70.npz", project="my_project")  # optional
result = ca.process(run, project="my_project")  # the band table if imported, else fraction
result.mlr.to_frame()      # polars: time_s, mlr, mlr_p2_5, mlr_p97_5, mlr_sd, mlr_se
result.mass.to_frame()     # polars: time_s, mass_g, mass_lower_g, mass_upper_g
result.summary["peak_mlr_kg_m2_s"], result.qa.worst
result.export("out/")      # the results as Excel and CSV (<run>_detailed.csv)
result.export("out/", ["results", "balance"], ["parquet"], also=["plots", "report"])

with ca.open_ir(run) as frames:          # the .csq, or its packed copy when replaced
    counts = frames.counts(int(frames.index.timed[0]))

# Storage: a lossless packed copy of the IR file, checked against the seal.
ca.pack_ir(run)                             # beside the original; replace=True deletes it
ca.verify_ir(run)["ok"]                     # rebuild the original from the copy, compare
ca.unpack_ir(run)                           # restore a replaced original
ca.ir_clip(run, "out/", 600, 660)           # 60 s of raw frames as HDF5 (or fmt="csq")

# A campaign: runs processed into one project fall into groups by material,
# heat flux, oxygen and thickness (red_oak/25kW_21O2).
ca.groups("my_project")                                    # {group id: Group}
avg = ca.average("red_oak/25kW_21O2", project="my_project")
avg.average.to_frame()     # polars: time_s, mass_g, mass_g_sem, mass_n, mlr, ...
avg.export("out/")                                         # averaged.csv and the workbook
report = ca.batch("my_project", jobs=2)                    # process what needs it, average
```
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from capa_analyze import __version__
from capa_analyze.app import batch as campaign
from capa_analyze.app import groups as app_groups
from capa_analyze.app import inputs as app_inputs
from capa_analyze.app import processing, storage
from capa_analyze.app.batch import BatchReport
from capa_analyze.app.groups import GroupResult
from capa_analyze.app.results import QaReport, Result, Table, Temperature
from capa_analyze.app.storage import PackOutcome
from capa_analyze.bundle import FoundBundle, Run, discover
from capa_analyze.export.ir_clip import write_clip
from capa_analyze.ir.sources import CsqRawSource, FrameSource, PackedSource
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.sources import open_ir as _open_ir
from capa_analyze.project import Group, Project
from capa_analyze.specimens import SpecimenDatabase

FORMER_PRESETS = ("quick_look", "standard", "production")
"""Names that once chose a preset; :func:`process` warns and ignores them."""


def open_run(path: str | Path) -> Run:
    """Open a run bundle read-only. Reads ``manifest.json`` only."""
    return Run.open(path)


def open_ir(
    run: Run,
    camera: str = "ir_cam0",
    cache_dir: Path | None = None,
    *,
    packed: Path | None = None,
) -> FrameSource:
    """Open the IR frames of a run's camera.

    The original ``.csq`` is read when it is in the bundle; a run whose
    original was replaced by a packed copy is read from that copy with the
    same frame index and counts.

    Args:
        run: An open run.
        camera: Camera name.
        cache_dir: Where to keep the frame index between sessions; never the
            bundle. None indexes the file on every open (about 4 kB read per
            frame).
        packed: Read this packed copy instead.
    """
    return _open_ir(run, camera, cache_dir, packed=packed)


def pack_ir(
    run: Run | str | Path,
    camera: str = "ir_cam0",
    *,
    out_dir: Path | None = None,
    replace: bool = False,
) -> PackOutcome:
    """Pack a run's IR file losslessly and check the copy against the seal.

    Writes ``ir_cam0.irpack.h5`` and ``repack.json`` into the bundle (the one
    write into a sealed bundle), or into ``out_dir/<run_id>/``.
    ``replace`` deletes the original once the copy has been checked.
    """
    return storage.pack_ir(run, camera, out_dir=out_dir, replace=replace)


def verify_ir(
    run: Run | str | Path, camera: str = "ir_cam0", *, packed: Path | None = None
) -> dict[str, Any]:
    """Rebuild a run's IR file from its packed copy and compare it with the seal.

    Returns a dict whose ``ok`` is True when the bytes match.
    """
    return storage.verify_packed(run, camera, packed=packed)


def ir_clip(
    run: Run | str | Path,
    folder: str | Path,
    start_s: float,
    end_s: float,
    *,
    fmt: str = "h5",
    camera: str = "ir_cam0",
) -> Path:
    """Write the IR frames of ``[start_s, end_s]`` (run seconds) as an HDF5 or ``.csq`` clip."""
    return write_clip(
        run if isinstance(run, Run) else Run.open(run),
        Path(folder),
        start_s,
        end_s,
        fmt=fmt,
        camera=camera,
    )


def unpack_ir(run: Run | str | Path, camera: str = "ir_cam0") -> dict[str, Any]:
    """Restore a run's replaced IR file from its packed copy, checked against the seal."""
    return storage.unpack_ir(run, camera)


def open_project(path: str | Path, *, create: bool = False) -> Project:
    """Open a project folder, or create it when ``create`` is True and it does not exist."""
    folder = Path(path)
    if create and not (folder / "capa-project.toml").is_file():
        return Project.create(folder)
    return Project.open(folder)


def open_specimens(path: str | Path) -> SpecimenDatabase:
    """Open the lab's specimen database."""
    return SpecimenDatabase.open(path)


def process(
    run: Run | str | Path,
    *,
    project: Project | str | Path,
    recipe: str | Path | Recipe | None = None,
    specimens: SpecimenDatabase | str | Path | None = None,
    accept: bool = True,
    threads: int | None = None,
) -> Result:
    """Process a run: exposure window, mass and mass loss rate, back-face temperature,
    each with uncertainty.

    Args:
        run: An open run or its bundle folder.
        project: The project folder (created if it does not exist) or an open project.
        recipe: A recipe file, a :class:`Recipe`, or None for the project's recipe.
            The names ``quick_look``, ``standard`` and ``production`` are not
            recipes; they warn and are ignored.
        specimens: The specimen database (else the project's, else the user's default).
        accept: Make the new revision the run's accepted result.
        threads: Threads for the IR passes (else the user setting); results do not
            depend on it.

    Returns:
        The new revision.
    """
    opened = run if isinstance(run, Run) else Run.open(run)
    proj = project if isinstance(project, Project) else open_project(project, create=True)
    if isinstance(recipe, str) and recipe in FORMER_PRESETS:
        warnings.warn(
            f"{recipe!r} is not a recipe; it is ignored and the project's recipe is used.",
            stacklevel=2,
        )
        recipe = None
    recipe_file = Path(recipe) if isinstance(recipe, (str, Path)) else None
    outcome = processing.process(
        opened,
        proj,
        recipe_file=recipe_file,
        recipe=recipe if isinstance(recipe, Recipe) else None,
        specimens=specimens,
        accept=accept,
        threads=threads,
    )
    return outcome.result


def import_band_table(
    run: Run | str | Path, table: str | Path, *, project: Project | str | Path, reason: str = ""
) -> str:
    """Import a run's band table (the cavity model's reflection table) into a project.

    Returns:
        The reference a recipe uses for it, ``sha256:<digest>``.
    """
    proj = project if isinstance(project, Project) else open_project(project, create=True)
    return app_inputs.import_band_table(proj, run, Path(table), reason=reason).ref


def result(run: Run | str, *, project: Project | str | Path) -> Result | None:
    """The accepted result of a run in a project, or None."""
    proj = project if isinstance(project, Project) else Project.open(project)
    return processing.current_result(proj, run)


def _project(project: Project | str | Path) -> Project:
    return project if isinstance(project, Project) else Project.open(project)


def groups(project: Project | str | Path) -> dict[str, Group]:
    """The project's replicate groups, by id, with their members."""
    return _project(project).groups().groups


def average(group: str, *, project: Project | str | Path, accept: bool = True) -> GroupResult:
    """Average a group from its members' accepted results.

    Publishes the group's average as a revision, or returns the one already
    published when nothing changed.

    Raises:
        CapaAnalyzeError: No such group, or a member has no accepted result.
    """
    return app_groups.average(_project(project), group, accept=accept).result


def group_result(group: str, *, project: Project | str | Path) -> GroupResult | None:
    """The accepted average of a group, or None."""
    return app_groups.current_group_result(_project(project), group)


def batch(
    project: Project | str | Path,
    groups: list[str] | None = None,
    *,
    jobs: int = 1,
    force: bool = False,
) -> BatchReport:
    """Process every run of the groups that needs it, then average each group.

    Args:
        project: The project.
        groups: Group ids; None for every group.
        jobs: Runs processed at once (in worker processes when more than one).
        force: Process every run, even those whose accepted result is current.
    """
    return campaign.batch(_project(project), groups, jobs=jobs, force=force)


__all__ = [
    "BatchReport",
    "CsqRawSource",
    "FoundBundle",
    "FrameSource",
    "Group",
    "GroupResult",
    "PackOutcome",
    "PackedSource",
    "Project",
    "QaReport",
    "Recipe",
    "Result",
    "Run",
    "SpecimenDatabase",
    "Table",
    "Temperature",
    "__version__",
    "average",
    "batch",
    "discover",
    "group_result",
    "groups",
    "import_band_table",
    "ir_clip",
    "open_ir",
    "open_project",
    "open_run",
    "open_specimens",
    "pack_ir",
    "process",
    "result",
    "unpack_ir",
    "verify_ir",
]
