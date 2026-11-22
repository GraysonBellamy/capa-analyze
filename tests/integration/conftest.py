"""Shared setup for integration tests: a project with a group of processed synthetic runs."""

from __future__ import annotations

from pathlib import Path

from capa_analyze.bundle import Run
from capa_analyze.pipeline.process import process_run
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project import Project
from capa_analyze.testing import CONTACT_S, make_bundle

GROUP = "red_oak/25kW_21O2"
"""The automatic group of the synthetic runs (Red Oak, 25 kW/m², 0.209)."""


def make_group_project(
    root: Path, cuts: tuple[float, ...] = (0.0, 4.0, 2.0), temperature: bool = False
) -> tuple[Project, list[Revision]]:
    """A project with one processed, accepted synthetic run per entry of ``cuts``.

    Every synthetic run has the same contact window; each is processed with a
    manual window ending ``cut`` seconds early, so the runs differ in length as
    real replicates do. ``temperature`` runs the IR chain (slower).
    """
    project = Project.create(root / "project")
    revisions = []
    for i, cut in enumerate(cuts):
        window = {"start_s": CONTACT_S[0] + 0.2, "end_s": CONTACT_S[1] - 1.0 - cut}
        settings: dict[str, object] = {"exposure.manual": window}
        if not temperature:
            settings["ir.temperature"] = False
        run = Run.open(
            make_bundle(
                root / "bundles",
                run_id=f"2026-01-{5 + i:02d}_120000_SYN_RO-{i + 1:02d}",
                sample_id=f"SYN_RO-{i + 1:02d}",
                mass_noise_g=0.002,
                ir_frames=320 if temperature else 40,
            )
        )
        project.add(run)
        store = project.revisions(run.run_id)
        rev = process_run(
            run, resolve(run_settings=settings), store, project.products(run.run_id), threads=2
        )
        store.accept(rev.rev_id, None)
        revisions.append(rev)
    return project, revisions
