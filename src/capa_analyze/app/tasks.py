"""Jobs a worker process can run.

Each task takes plain parameters (strings, numbers, dictionaries) so it can be
sent to another process, and reports through a ``report(done, total, message)``
callback. Tasks are looked up by name in :data:`TASKS`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from capa_analyze.app.processing import process as process_run_in_project
from capa_analyze.bundle import Run
from capa_analyze.core.errors import ConflictError, JobCancelledError
from capa_analyze.pipeline.process import ManualRoi, process_region_counts
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import RevisionStore
from capa_analyze.project import Project

Report = Callable[[int, int, str], None]
Cancelled = Callable[[], bool]
Task = Callable[[dict[str, Any], Report, Cancelled], dict[str, Any]]


def region_counts(params: dict[str, Any], report: Report, cancelled: Cancelled) -> dict[str, Any]:
    """Compute region counts and publish a revision.

    Parameters: ``bundle``, ``run_dir`` (the run's analysis folder), ``recipe``
    (TOML text), ``cache_dir``, ``seal_digest`` (the identity the session
    opened), and optionally ``manual`` (the region was drawn by hand),
    ``author``, ``reason`` and ``block``.

    Returns:
        ``{"rev_id": ..., "frames": ..., "pixels": ...}``.
    """
    run = Run.open(params["bundle"])
    if run.identity.seal_digest != params.get("seal_digest"):
        raise ConflictError(
            "The bundle on disk is not the one that was opened (its seal changed). Reopen the run."
        )
    manual = None
    if params.get("manual") or params.get("reason"):
        manual = ManualRoi(params.get("author") or "unknown", params.get("reason") or None)
    revision = process_region_counts(
        run,
        Recipe.from_toml(params["recipe"]),
        RevisionStore(Path(params["run_dir"])),
        cache_dir=Path(params["cache_dir"]) if params.get("cache_dir") else None,
        manual=manual,
        report=report,
        cancelled=cancelled,
        block=int(params.get("block", 64)),
    )
    summary = revision.manifest["summary"]
    return {"rev_id": revision.rev_id, "frames": summary["frames"], "pixels": summary["pixels"]}


def process(params: dict[str, Any], report: Report, cancelled: Cancelled) -> dict[str, Any]:
    """Process a run in a project and publish a revision (not accepted here).

    Parameters: ``bundle``, ``project``, ``seal_digest`` (the identity the
    caller opened), and optionally ``recipe_file`` and
    ``specimens`` (a specimen database folder).

    Returns:
        ``{"rev_id": ..., "summary": {...}}`` with the revision's short summary.
    """
    run = Run.open(params["bundle"])
    if run.identity.seal_digest != params.get("seal_digest"):
        raise ConflictError(
            "The bundle on disk is not the one that was opened (its seal changed). Reopen the run."
        )
    outcome = process_run_in_project(
        run,
        Project.open(params["project"]),
        recipe_file=Path(params["recipe_file"]) if params.get("recipe_file") else None,
        specimens=params.get("specimens"),
        accept=False,
        report=report,
        cancelled=cancelled,
    )
    revision = outcome.result.revision
    summary = dict(revision.manifest.get("summary", {}))
    return {
        "rev_id": revision.rev_id,
        "summary": summary,
        "frames": summary.get("frames"),
        "pixels": summary.get("pixels"),
    }


def export(params: dict[str, Any], report: Report, cancelled: Cancelled) -> dict[str, Any]:
    """Write exports of a run or a group of a project.

    Parameters: ``project``, ``kind`` (``run`` or ``group``), ``id``, ``data``,
    ``formats`` and ``also`` (:mod:`capa_analyze.export.items`), and optionally
    ``rev_id`` and ``folder``. The data are one step, then each other item.

    Returns:
        ``{"files": [...]}``, the paths written.
    """
    from capa_analyze.app import exports  # noqa: PLC0415 (keeps worker start-up light)

    project = Project.open(params["project"])
    target = exports.Target(params["kind"], params["id"], params.get("rev_id"))
    folder = Path(params["folder"]) if params.get("folder") else None
    data, formats = list(params.get("data", ())), list(params.get("formats", ()))
    steps: list[tuple[str, list[str], list[str]]] = []
    if data:
        steps.append(("data", data, []))
    steps += [(item, [], [item]) for item in params.get("also", ())]
    written: list[str] = []
    for i, (label, step_data, step_also) in enumerate(steps):
        report(i, len(steps), f"Exporting {label.replace('_', ' ')}")
        if cancelled():
            raise JobCancelledError("export cancelled")
        files = exports.write(project, target, step_data, formats, step_also, folder)
        written += [str(p) for p in files]
    report(len(steps), len(steps), "Exported")
    return {"files": written}


def pack_ir(params: dict[str, Any], report: Report, cancelled: Cancelled) -> dict[str, Any]:
    """Pack a run's IR file beside the original and check it against the seal (no replace).

    Parameters: ``bundle``, and optionally ``camera`` and ``cache_dir``.

    Returns:
        The pack's record (``PackOutcome.to_dict``).
    """
    from capa_analyze.app import storage  # noqa: PLC0415 (keeps worker start-up light)

    steps = {"pack": "Packing the IR file", "check": "Checking the copy against the seal"}

    def progress(step: str, done: int, total: int) -> None:
        report(done, total, steps.get(step, step))

    outcome = storage.pack_ir(
        Path(params["bundle"]),
        params.get("camera", "ir_cam0"),
        cache_dir=Path(params["cache_dir"]) if params.get("cache_dir") else None,
        progress=progress,
        cancelled=cancelled,
    )
    return outcome.to_dict()


TASKS: dict[str, Task] = {
    "region_counts": region_counts,
    "process": process,
    "export": export,
    "pack_ir": pack_ir,
}
