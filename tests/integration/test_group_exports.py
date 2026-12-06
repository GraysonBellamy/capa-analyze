"""Group exports: averaged.csv as the research repo reads it, the group workbook, Parquet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from capa_analyze.core.errors import BundleError, CapaAnalyzeError
from capa_analyze.export import AVERAGED_HEADER, export_group, export_run
from capa_analyze.pipeline.group import PRODUCT_AVG, average_group
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project import Project
from tests.integration.conftest import GROUP, make_group_project


@pytest.fixture(scope="module")
def group(tmp_path_factory: pytest.TempPathFactory) -> tuple[Project, Revision, list[Revision]]:
    project, members = make_group_project(tmp_path_factory.mktemp("exports"))
    revision, _ = average_group(GROUP, members, resolve(), project.group_revisions(GROUP))
    return project, revision, members


def test_averaged_csv_starts_with_its_old_columns(
    group: tuple[Project, Revision, list[Revision]], tmp_path: Path
) -> None:
    _, revision, members = group
    files = export_group(revision, members, tmp_path, ["average"], ["csv"])
    assert [f.name for f in files] == ["averaged.csv", "averaged.csv.provenance.json"]
    lines = files[0].read_text().splitlines()
    assert tuple(lines[0].split(",")[:10]) == AVERAGED_HEADER
    assert lines[0].split(",")[10:] == [
        "Mass n replicates",
        "MLR n replicates",
        "TC sigma shared mean (K)",
    ]
    first = lines[1].split(",")
    assert first[0] == "0.0"  # Time printed as a float, as it always was
    assert first[9] == "0.0"  # no temperature: TC n replicates 0, a float
    table = pl.read_csv(files[0])
    average = revision.table(PRODUCT_AVG)
    assert table.height == average.height
    assert np.array_equal(table["Mass (g)"].to_numpy(), average["mass_g"].to_numpy())
    assert np.array_equal(
        table["MLR (kg/m2/s) SE"].to_numpy(), average["mlr_sem"].to_numpy(), equal_nan=True
    )
    prov = json.loads(files[1].read_text())
    assert prov["revision"] == revision.rev_id and prov["group"] == GROUP
    assert [m["run_id"] for m in prov["members"]] == [m.run.run_id for m in members]
    assert [m["background_provider"] for m in prov["members"]] == [
        member.background.get("provider") for member in members
    ]


def test_group_workbook(group: tuple[Project, Revision, list[Revision]], tmp_path: Path) -> None:
    from openpyxl import load_workbook

    _, revision, members = group
    files = export_group(revision, members, tmp_path, ["average"], ["excel"])
    assert files[0].name == "red_oak_25kW_21O2.xlsx"
    book = load_workbook(files[0], read_only=True)
    assert book.sheetnames == [
        "Summary",
        "Runs",
        "Average",
        "Members",
        "Decisions",
        "QA",
        "Columns",
    ]
    runs = list(book["Runs"].iter_rows(values_only=True))
    assert [r[0] for r in runs[1:4]] == [m.run.run_id for m in members]
    assert [r[0] for r in runs[4:]] == ["Mean", "Standard deviation", "n"]
    average = list(book["Average"].iter_rows(values_only=True))
    assert len(average) == revision.table(PRODUCT_AVG).height + 1
    columns = list(book["Columns"].iter_rows(values_only=True))
    assert [r[1] for r in columns[1:]] == list(average[0])
    assert all(r[2] for r in columns[1:])  # every column says what it holds


def test_parquet_carries_its_provenance(
    group: tuple[Project, Revision, list[Revision]], tmp_path: Path
) -> None:
    _, revision, members = group
    [path] = export_group(revision, members, tmp_path, ["average"], ["parquet"])
    assert path.name == "averaged.parquet"
    meta = json.loads(pl.read_parquet_metadata(path)["capa_analyze"])
    assert meta["revision"] == revision.rev_id and PRODUCT_AVG in meta["source"]
    table = pl.read_parquet(path)
    assert np.array_equal(table["Mass (g)"].to_numpy(), revision.table(PRODUCT_AVG)["mass_g"])

    run_files = export_run(None, members[0], tmp_path, ["results", "balance"], ["parquet"])
    run_id = members[0].run.run_id
    assert [p.name for p in run_files] == [
        f"{run_id}_detailed.parquet",
        f"{run_id}_balance.parquet",
    ]
    meta = json.loads(pl.read_parquet_metadata(run_files[0])["capa_analyze"])
    assert meta["revision"] == members[0].rev_id and meta["table"] == "results"
    with pytest.raises(CapaAnalyzeError, match="no IR data"):
        export_run(None, members[0], tmp_path, ["ir_frames"], ["parquet"])  # no IR


def test_refusals(group: tuple[Project, Revision, list[Revision]], tmp_path: Path) -> None:
    _, revision, members = group
    with pytest.raises(CapaAnalyzeError, match="not a group"):
        export_group(members[0], members, tmp_path)
    with pytest.raises(CapaAnalyzeError, match="not the members"):
        export_group(revision, members[:1], tmp_path)
    location = group[0].location(members[0].run.run_id)
    assert location is not None
    with pytest.raises(BundleError):
        export_group(revision, members, Path(location.path) / "out")
    with pytest.raises(CapaAnalyzeError, match="read the run's files"):
        export_run(None, members[0], tmp_path, [], [], ["video"])


def test_figures(group: tuple[Project, Revision, list[Revision]], tmp_path: Path) -> None:
    _, revision, members = group
    files = export_group(revision, members, tmp_path / "group", [], [], ["plots"])
    names = sorted(p.name for p in files if not p.name.endswith(".json"))
    assert names == sorted(f"{q}_avg.{f}" for q in ("tc", "mlr", "mass") for f in ("pdf", "png"))
    prov = json.loads((tmp_path / "group" / "mlr_avg.pdf.provenance.json").read_text())
    assert prov["revision"] == revision.rev_id and prov["figure"].endswith("mlr_avg")
    assert revision.rev_id.encode() in (tmp_path / "group" / "mlr_avg.pdf").read_bytes()
    with pytest.raises(CapaAnalyzeError, match="member"):
        export_group(revision, [], tmp_path / "none", [], [], ["plots"])

    run_files = export_run(None, members[0], tmp_path / "run", [], [], ["plots"])
    run_id = members[0].run.run_id
    # Processed without IR: no temperature figure.
    assert sorted(p.name for p in run_files if p.suffix in (".pdf", ".png")) == sorted(
        f"{run_id}_{q}.{f}" for q in ("mass", "mlr") for f in ("pdf", "png")
    )


def test_reports(group: tuple[Project, Revision, list[Revision]], tmp_path: Path) -> None:
    _, revision, members = group
    files = export_group(revision, members, tmp_path, [], [], ["report"])
    assert sorted(p.name for p in files) == sorted(
        f"red_oak_25kW_21O2_report.{s}"
        for s in ("html", "pdf", "html.provenance.json", "pdf.provenance.json")
    )
    page = (tmp_path / "red_oak_25kW_21O2_report.html").read_text()
    assert revision.rev_id in page and page.count("<svg") == 3
    assert all(m.run.run_id in page for m in members)
    pdf = (tmp_path / "red_oak_25kW_21O2_report.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and revision.rev_id.encode() in pdf

    run_files = export_run(None, members[0], tmp_path / "run", [], [], ["report"])
    run_page = next(p for p in run_files if p.suffix == ".html").read_text()
    assert members[0].rev_id in run_page and run_page.count("<svg") == 2  # no temperature
    assert "Peak MLR" in run_page
