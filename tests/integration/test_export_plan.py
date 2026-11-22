"""The export preview lists exactly the files an export writes, and every format has the same columns."""

from __future__ import annotations

import csv
from pathlib import Path

import polars as pl
import pytest

from capa_analyze.app import exports
from capa_analyze.app.groups import average
from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export import AVERAGED_HEADER, FORMATS, LEGACY_HEADER
from capa_analyze.export.plan import plan_run
from capa_analyze.pipeline.process import process_run
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.project import Project
from capa_analyze.testing import make_bundle
from tests.integration.conftest import GROUP, make_group_project


def _written(files: list[Path]) -> list[str]:
    return sorted(f.name for f in files)


def _same_columns(folder: Path, stem: str, sheet: str) -> list[str]:
    """The header of a table's CSV, after checking its Parquet file and workbook sheet match."""
    from openpyxl import load_workbook

    with (folder / f"{stem}.csv").open(newline="") as fh:
        header = next(csv.reader(fh))
    assert list(pl.read_parquet_schema(folder / f"{stem}.parquet")) == header
    book = load_workbook(next(folder.glob("*.xlsx")), read_only=True)
    assert [c.value for c in next(book[sheet].iter_rows(max_row=1))] == header
    return header


def test_group_and_mass_only_run(tmp_path: Path) -> None:
    project, revisions = make_group_project(tmp_path)
    average(project, GROUP)
    group = exports.Target("group", GROUP)
    assert exports.available(project, group) == {"average", "plots", "report"}
    data, also = exports.choices("group")
    planned = exports.plan(project, group, data, FORMATS, also)
    written = exports.write(project, group, data, FORMATS, also, tmp_path / "group")
    assert sorted(p.name for p in planned) == _written(written)
    averaged = next(p for p in planned if p.name == "averaged.csv")
    assert averaged.rows == pl.read_csv(tmp_path / "group" / "averaged.csv").height
    header = _same_columns(tmp_path / "group", "averaged", "Average")
    assert tuple(header[:10]) == AVERAGED_HEADER and averaged.columns == len(header) == 13

    run = exports.Target("run", revisions[0].run.run_id)
    assert exports.available(project, run) == {"results", "balance", "plots", "report", "video"}
    data = ("results", "balance")  # processed without IR
    also = ("plots", "report")
    planned = exports.plan(project, run, data, FORMATS, also)
    written = exports.write(project, run, data, FORMATS, also, tmp_path / "run")
    assert sorted(p.name for p in planned) == _written(written)
    detailed = next(p for p in planned if p.name.endswith("_detailed.csv"))
    assert detailed.rows == pl.read_csv(tmp_path / "run" / detailed.name).height
    run_id = revisions[0].run.run_id
    header = _same_columns(tmp_path / "run", f"{run_id}_detailed", "Results")
    assert tuple(header[:18]) == LEGACY_HEADER and detailed.columns == len(header)
    balance = _same_columns(tmp_path / "run", f"{run_id}_balance", "Balance")
    assert balance[:4] == ["Time (s)", "Run time (s)", "Balance reading (g)", "Mass (g)"]

    assert exports.default_folder(project, group) == project.exports_dir / "red_oak_25kW_21O2"
    with pytest.raises(CapaAnalyzeError, match="A group has no item 'video'"):
        exports.plan(project, group, ["average"], ["csv"], ["video"])
    with pytest.raises(CapaAnalyzeError, match="no IR data"):
        exports.plan(project, run, ["ir_frames"], ["csv"])
    with pytest.raises(CapaAnalyzeError, match="Choose a format"):
        exports.plan(project, run, ["results"], [])
    with pytest.raises(CapaAnalyzeError, match="Choose something"):
        exports.plan(project, run, [], ["csv"])
    with pytest.raises(CapaAnalyzeError, match="average the group"):
        exports.plan(project, exports.Target("group", "picked/none"), ["average"], ["csv"])


def test_run_with_temperature(tmp_path: Path) -> None:
    run = Run.open(make_bundle(tmp_path / "bundles", ir_frames=320))
    project = Project.create(tmp_path / "project")
    project.add(run)
    store = project.revisions(run.run_id)
    rev = process_run(
        run,
        resolve(
            run_settings={
                "ir.uncertainty.method": "gum",
                "ir.radiometry.background.provider": "fraction_table",
            }
        ),
        store,
        project.products(run.run_id),
        cache_dir=project.cache_dir,
    )
    store.accept(rev.rev_id, None)
    target = exports.Target("run", run.run_id)
    data = ["results", "balance", "ir_frames"]
    also = ["plots", "report", "ir_maps"]
    planned = exports.plan(project, target, data, FORMATS, also)
    written = exports.write(project, target, data, FORMATS, also, tmp_path / "out")
    assert sorted(p.name for p in planned) == _written(written)
    assert any(p.name.endswith("_tc.pdf") for p in planned)
    frames = _same_columns(tmp_path / "out", f"{run.run_id}_ir_frames", "IR frames")
    assert frames[:3] == ["Frame", "Time (s)", "Run time (s)"]
    frames_csv = next(p for p in planned if p.name.endswith("_ir_frames.csv"))
    assert frames_csv.columns == len(frames)
    assert [p.name for p in plan_run(rev, [], [], ["video"])] == [
        f"{run.run_id}_video.mp4",
        f"{run.run_id}_video.mp4.provenance.json",
    ]
