"""A project's own instrument registry: new entries move no existing result unless dated to."""

from __future__ import annotations

import tomllib
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from typer.testing import CliRunner

from capa_analyze.app import processing
from capa_analyze.bundle import Run
from capa_analyze.cli.main import app
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.ir_maps import export_ir
from capa_analyze.instrument import BUILTIN, Registry
from capa_analyze.instrument.write import write_entry
from capa_analyze.pipeline.ir_images import pixel_retrieval
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project import Project
from capa_analyze.testing import make_bundle

CAMERA = "E40_49033158/2026-10_blackbody"


def _process(project: Project, run: Run) -> Revision:
    out = processing.process(
        run,
        project,
        recipe=resolve(
            run_settings={
                "ir.uncertainty.method": "gum",
                "ir.radiometry.background.provider": "fraction_table",
            }
        ),
        threads=2,
    )
    rev = out.result.revision
    assert rev is not None
    return rev


def _keys(rev: Revision) -> dict[str, Any]:
    return dict(rev.manifest["products"])


def _camera_data(**changes: Any) -> dict[str, Any]:
    data = tomllib.loads((BUILTIN / "camera/E40_49033158/2026-10_blackbody.toml").read_text())
    data["response"] = {**data["response"], "R1": data["response"]["R1"] * 1.001}
    return data | changes


def test_a_new_entry_moves_nothing_until_it_is_dated_to(tmp_path: Path) -> None:
    run = Run.open(make_bundle(tmp_path / "bundles", ir_frames=320))
    project = Project.create(tmp_path / "project")
    first = _process(project, run)
    product = pl.read_parquet(first.path / "product_1s.parquet")
    assert product["tc_back_1_k"].is_not_null().any()

    r = CliRunner().invoke(app, ["instrument", "init", "--project", str(project.root)])
    assert r.exit_code == 0, r.output
    project = Project.open(project.root)
    assert project.registry_path == project.root / "instrument"
    assert project.config.registry == "instrument"
    copy = _process(project, run)
    assert _keys(copy) == _keys(first)

    # An entry applying from tomorrow: every run already recorded keeps its entries.
    tomorrow = date.today() + timedelta(days=1)
    write_entry(
        project.registry_path,
        _camera_data(id="E40_49033158/2099-01-01_blackbody", applies_from=tomorrow.isoformat()),
    )
    later = _process(project, run)
    assert _keys(later) == _keys(first)
    assert pl.read_parquet(later.path / "product_1s.parquet").equals(product, null_equal=True)
    # The image retrieval reopens the registry the revision was made with.
    pixel_retrieval(run, later)
    assert export_ir(run, later, tmp_path / "maps")

    # Dated to the run, without a curve extracted with it,
    # the set is inconsistent and processing stops with the remedy.
    write_entry(
        project.registry_path,
        _camera_data(id="E40_49033158/2026-01-01_blackbody", applies_from="2026-01-01"),
    )
    with pytest.raises(CapaAnalyzeError, match="Re-extract it, or pin"):
        _process(project, run)
    # A revision made with an entry that later resolves differently is not reused silently.
    with pytest.raises(CapaAnalyzeError, match="no longer gives"):
        pixel_retrieval(run, later)


def test_a_project_without_its_own_registry_uses_the_snapshot(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "p")
    assert project.registry_path is None
    assert project.registry().root == Registry.builtin().root
    elsewhere = tmp_path / "shared_registry"
    r = CliRunner().invoke(app, ["instrument", "init", str(elsewhere)])
    assert r.exit_code == 0
    project.use_registry(elsewhere)
    assert Project.open(project.root).config.registry == str(elsewhere)
    data = tomllib.loads((project.root / "capa-project.toml").read_text())
    assert data["registry"] == str(elsewhere)
    r = CliRunner().invoke(app, ["instrument", "init", str(elsewhere)])
    assert r.exit_code == 2 and "not empty" in r.output
