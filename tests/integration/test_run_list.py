"""The project's runs: their status, adding a folder of runs, a preset kept with the run."""

from __future__ import annotations

import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from capa_analyze.app import inputs, processing, scan
from capa_analyze.app.groups import average
from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.app.status import bundle_state, project_status
from capa_analyze.bundle import Run
from capa_analyze.cli.main import app
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.project import Project
from capa_analyze.testing import make_bundle
from tests.conftest import write_band_table

MASS_ONLY = "[ir]\ntemperature = false\n"
RO = "red_oak/25kW_21O2"


def _bundle(parent: Path, i: int, material: str = "Red Oak", flux: float = 25.0) -> Path:
    return make_bundle(
        parent,
        run_id=f"2026-01-{5 + i:02d}_120000_SYN_X-{i:02d}",
        sample_id=f"SYN_X-{i:02d}",
        material=material,
        target_flux_kw_m2=flux,
    )


@pytest.fixture
def project(tmp_path: Path) -> Project:
    proj = Project.create(tmp_path / "project")
    proj.write_recipe(MASS_ONLY)  # these tests are about the runs, not the IR chain
    return proj


def _process(project: Project, bundle: Path) -> None:
    outcome = processing.process(Run.open(bundle), project, threads=1)
    assert outcome.accepted


def test_a_folder_of_runs_and_what_adding_does(project: Project, tmp_path: Path) -> None:
    bundles = tmp_path / "bundles"
    a, b, c = _bundle(bundles, 1), _bundle(bundles, 2), _bundle(bundles, 3, "Douglas Fir", 30)
    (bundles / "old_data/ir").mkdir(parents=True)
    (bundles / "old_data/ir/frames.csq").write_bytes(b"not a bundle")
    (bundles / "broken").mkdir()
    (bundles / "broken/manifest.json").write_text("{ not json")

    found = scan.scan(project, bundles)
    kinds = {f.path.name: f.kind for f in found.found}
    assert kinds == {a.name: "new", b.name: "new", c.name: "new", "broken": "unreadable"}
    assert found.skipped == (bundles / "old_data",)
    assert {f.path.name: f.group for f in found.to_add} == {
        a.name: RO,
        b.name: RO,
        c.name: "douglas_fir/30kW_21O2",
    }
    assert {f.path for f in scan.add(project, found.to_add)} == {a, b, c}

    again = scan.scan(project, bundles)
    assert {f.kind for f in again.found} == {"known", "unreadable"}
    assert again.to_add == []

    # Another copy while the project's copy is still there: reported, not added.
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(a, elsewhere / a.name)
    [copy] = scan.scan(project, elsewhere).found
    assert copy.kind == "other_copy" and str(a) in copy.note and not copy.added_by_default
    # The project's copy goes away: the same copy is now a move, added by default.
    shutil.rmtree(a)
    assert bundle_state(project, a.name) == "missing"
    [moved] = scan.scan(project, elsewhere).found
    assert moved.kind == "moved" and moved.added_by_default
    scan.add(project, [moved])
    location = project.location(a.name)
    assert location is not None and location.path == str(elsewhere / a.name)
    assert bundle_state(project, a.name) == "found"

    # A copy whose seal differs is a different copy: never added by default.
    other = tmp_path / "other"
    shutil.copytree(b, other / b.name)
    with (other / b.name / "manifest.sha256").open("a") as seal:
        seal.write("\n")
    [different] = scan.scan(project, other).found
    assert different.kind == "different" and not different.added_by_default
    # The same bundle replaced in place: the project's copy is not the one it saw.
    shutil.rmtree(b)
    shutil.copytree(other / b.name, b)
    assert bundle_state(project, b.name) == "other copy"

    # Two copies of a new run in one search: the first is added, the second reported.
    dups = tmp_path / "dups"
    d = _bundle(dups / "one", 4)
    shutil.copytree(d, dups / "two" / d.name)
    first, second = scan.scan(project, dups).found
    assert (first.kind, second.kind) == ("new", "duplicate")
    with pytest.raises(CapaAnalyzeError, match="Two copies"):
        scan.add(project, [first, second])


def test_a_project_inside_the_folder_is_skipped(project: Project, tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundles", 1)
    scan.add(project, scan.scan(project, bundle).to_add)
    _process(project, bundle)  # the project now holds revision manifests
    found = scan.scan(project, tmp_path)
    assert [(f.path, f.kind) for f in found.found] == [(bundle, "known")]
    assert project.root in found.skipped


def test_status_says_what_is_out_of_date_and_why(project: Project, tmp_path: Path) -> None:
    bundles = tmp_path / "bundles"
    a, b = _bundle(bundles, 1), _bundle(bundles, 2)
    scan.add(project, scan.scan(project, bundles).to_add)
    status = project_status(project)
    assert {r.state for r in status.runs.values()} == {"none"}
    assert status.groups[RO].state == "none" and "no result yet" in (status.groups[RO].why or "")

    _process(project, a)
    _process(project, b)
    average(project, RO)
    status = project_status(project)
    assert [r.state for r in status.runs.values()] == ["current", "current"]
    assert status.runs[a.name].groups == (RO,) and status.runs[a.name].label == "SYN_X-01"
    assert status.groups[RO].state == "current"

    project.write_recipe(MASS_ONLY + "[mass.smooth]\nsegments = 60\n")
    run = project_status(project).runs[a.name]
    assert run.state == "stale" and run.why == "its recipe changed: mass.smooth.segments"
    _process(project, a)
    status = project_status(project)
    assert status.runs[a.name].state == "current" and status.runs[b.name].state == "stale"
    assert status.groups[RO].state == "stale"
    assert status.groups[RO].why == "newer results for SYN_X-01"

    data = status.to_dict()
    assert data["runs"][0]["group"] == RO and data["runs"][0]["state"] == "current"


def test_an_imported_band_table_is_used_when_the_recipe_names_it(
    project: Project, tmp_path: Path
) -> None:
    bundle = _bundle(tmp_path / "bundles", 1)
    run_id = bundle.name
    scan.add(project, scan.scan(project, bundle).to_add)
    _process(project, bundle)
    recipe, _ = processing.run_recipe(project, run_id)
    background = recipe.ir.radiometry.background
    assert (background.provider, background.refused) == ("camera_bands", "fraction_table")
    assert project_status(project).runs[run_id].state == "current"

    # The default does not use an imported table, so importing one changes nothing.
    first = inputs.import_band_table(
        project, run_id, write_band_table(tmp_path / "p1.npz", run_id, 30.0)
    )
    assert project_status(project).runs[run_id].state == "current"

    project.write_recipe(MASS_ONLY + '[ir.radiometry.background]\nprovider = "band_table"\n')
    run = project_status(project).runs[run_id]
    assert (run.state, run.why) == ("stale", "its background is now its imported band table")
    _process(project, bundle)
    assert project_status(project).runs[run_id].state == "current"

    # Named by its digest, another table imported after it changes nothing.
    named = f'[ir.radiometry.background]\nprovider = "band_table"\ntable = "{first.ref}"\n'
    project.write_recipe(MASS_ONLY + named)
    _process(project, bundle)
    inputs.import_band_table(
        project, run_id, write_band_table(tmp_path / "p2.npz", run_id, 30.0, wall_k=300.0)
    )
    assert project_status(project).runs[run_id].state == "current"


def test_an_override_file_with_a_preset_still_opens(project: Project, tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundles", 1)
    path = project.overrides.path(bundle.name)
    path.write_text(
        f'schema = 3\nrun_id = "{bundle.name}"\n\n[preset]\nvalue = "standard"\n'
        'author = "gbellamy"\ndate = 2026-11-20T09:13:00Z\n\n'
        '[settings."mass.smooth.segments"]\nvalue = 60\nauthor = "gbellamy"\n'
        "date = 2026-11-20T09:14:00Z\n"
    )
    session = Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/c"))
    session.open_project(project.root)
    session.open_bundle(bundle)
    assert session.saved is not None and session.saved.recipe_settings() == {
        "mass.smooth.segments": 60
    }
    session.set_setting("mass.smooth.segments", 50)
    session.save_changes()
    saved = tomllib.loads(path.read_text())
    assert saved["schema"] == 2 and "preset" not in saved
    assert saved["settings"]["mass.smooth.segments"]["value"] == 50


def test_band_tables_from_a_folder(project: Project, tmp_path: Path) -> None:
    bundles = tmp_path / "bundles"
    a, b = _bundle(bundles, 1), _bundle(bundles, 2)
    scan.add(project, scan.scan(project, bundles).to_add)
    folder = tmp_path / "cavity_p3"
    folder.mkdir()
    write_band_table(folder / f"{a.name}.npz", a.name, 30.0)
    write_band_table(folder / "renamed.npz", b.name, 30.0)  # matched by the run it names
    write_band_table(folder / "other.npz", "2026-01-01_000000_SYN_X-99", 30.0)
    np.savez(folder / "rows_red_oak.npz", rows=np.arange(3))
    found = {f.path.name: f for f in inputs.find_band_tables(project, folder)}
    assert {name: f.kind for name, f in found.items()} == {
        f"{a.name}.npz": "new",
        "renamed.npz": "new",
        "other.npz": "other_run",
        "rows_red_oak.npz": "not_a_table",
    }
    assert found["renamed.npz"].run_id == b.name
    stored = inputs.import_band_tables(project, [f for f in found.values() if f.can_import])
    assert [s.record["run_id"] for s in stored] == [a.name, b.name]
    again = inputs.find_band_tables(project, folder)
    assert {f.kind for f in again if f.run_id} == {"in_use"}
    with pytest.raises(CapaAnalyzeError, match="cannot be imported"):
        inputs.import_band_tables(project, again)

    out = CliRunner().invoke(
        app, ["inputs", "import-band-tables", str(folder), "-p", str(project.root), "--json"]
    )
    assert out.exit_code == 0, out.output
    lines = {Path(line["file"]).name: line for line in json.loads(out.output)}
    assert lines["renamed.npz"]["kind"] == "in_use" and "ref" not in lines["renamed.npz"]
