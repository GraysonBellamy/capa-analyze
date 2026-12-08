"""``process``, ``accept``, ``export``, ``recipe`` and ``specimens`` from the command line."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import click
import pytest
from openpyxl import load_workbook
from typer.testing import CliRunner

from capa_analyze.cli.main import app
from capa_analyze.export import LEGACY_HEADER
from capa_analyze.project import Project
from capa_analyze.testing.snapshot import differences, snapshot
from tests.conftest import BundleFactory

runner = CliRunner()


def _ok(args: list[str]) -> str:
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return result.output


def test_process_export_and_accept(bundle: Path, tmp_path: Path) -> None:
    project = tmp_path / "project"
    Project.create(project)
    before = snapshot(bundle)
    lines = json.loads(_ok(["process", str(bundle), "-p", str(project), "--json"]))
    assert len(lines) == 1 and lines[0]["accepted"] is True
    assert lines[0]["smoother"] == "pspline_analytic" and lines[0]["fit_reused"] is False
    rev = lines[0]["revision"]
    out = json.loads(_ok(["export", str(bundle), "-p", str(project), "--json"]))
    assert out["revision"] == rev and out["replaced"] == []
    names = {Path(f).name for f in out["files"]}
    run_id = lines[0]["run_id"]
    assert {f"{run_id}_detailed.csv", f"{run_id}.xlsx"} <= names
    # The same export again says which files it replaced.
    again_text = _ok(["export", str(bundle), "-p", str(project)])
    assert f"{run_id}_detailed.csv  (replaced)" in again_text
    assert "replaced an earlier export of the same name" in again_text
    assert f"{run_id}_detailed.csv.provenance.json" in names
    csv_path = next(Path(f) for f in out["files"] if f.endswith("_detailed.csv"))
    with csv_path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0][:18]) == LEGACY_HEADER and rows[1][0] == "0"
    book = load_workbook(next(Path(f) for f in out["files"] if f.endswith(".xlsx")))
    assert book.sheetnames == ["Summary", "Results", "QA", "Columns"]
    data = list(book["Results"].iter_rows(values_only=True))
    assert list(data[0]) == rows[0]  # the same columns as the CSV
    assert len(data) == len(rows)  # same rows as the CSV, one header each
    summary = {r[0]: r[1] for r in book["Summary"].iter_rows(values_only=True)}
    assert summary["Run"] == run_id and summary["Revision"] == rev
    # A second run reuses the fit; accepting the first again works by id.
    again = json.loads(_ok(["process", run_id, "-p", str(project), "--json"]))
    assert again[0]["fit_reused"] is True
    _ok(["accept", run_id, rev, "-p", str(project)])
    assert Project.open(project).revisions(run_id).current() == rev
    assert differences(before, snapshot(bundle)) == []
    # revisions lists both, oldest first; the sample id names the run.
    listed = json.loads(_ok(["revisions", "SYN_RO-01", "-p", str(project), "--json"]))
    assert listed["run_id"] == run_id
    assert [r["revision"] for r in listed["revisions"]] == [rev, again[0]["revision"]]
    assert [r["accepted"] for r in listed["revisions"]] == [True, False]
    text = _ok(["revisions", run_id, "-p", str(project)])
    assert f"{rev}  peak MLR" in text and "(accepted)" in text
    # A wrong revision lists the right ones; a wrong run names the run, not the revision.
    wrong = runner.invoke(app, ["accept", run_id, "nope", "-p", str(project)])
    assert wrong.exit_code == 2 and "Its revisions: " in wrong.output and rev in wrong.output
    wrong = runner.invoke(app, ["accept", "SYN_XX-99", rev, "-p", str(project)])
    assert wrong.exit_code == 2 and "SYN_XX-99 is not a bundle folder, a run" in wrong.output
    wrong = runner.invoke(app, ["export", "SYN_XX-99", "-p", str(project)])
    assert wrong.exit_code == 2 and "or one of its groups" in wrong.output
    wrong = runner.invoke(app, ["export", run_id, "--revision", "nope", "-p", str(project)])
    assert wrong.exit_code == 2 and "Its revisions:" in wrong.output


def test_process_says_each_stage_once(bundle: Path, tmp_path: Path) -> None:
    project = tmp_path / "project"
    Project.create(project)
    lines = _ok(["process", str(bundle), "-p", str(project)]).splitlines()
    assert len(lines) == len(set(lines))  # the Monte Carlo used to print one line per tick
    assert sum(line.endswith(": Monte Carlo") for line in lines) == 1
    # The result line names the findings and never prints None.
    last = _ok(["process", str(bundle), "-p", str(project), "--no-accept"]).splitlines()[-1]
    assert "not accepted;" in last and "None" not in last
    assert "kg/m²/s at" in last and "findings: " in last and "(worst: " in last
    # Progress goes to stderr, with a line as each run finishes; --quiet drops it.
    result = runner.invoke(app, ["process", str(bundle), "-p", str(project)])
    assert f"{bundle.name}: done (1 of 1)" in result.stderr
    assert result.stdout.count("\n") == 1 and ": Done" not in result.output
    quiet = runner.invoke(app, ["process", str(bundle), "-p", str(project), "-q"])
    assert quiet.stderr == "" and quiet.stdout.startswith(f"{bundle.name}: new revision")


def test_process_several_runs_in_parallel(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    a = bundle_factory()
    b = bundle_factory(run_id="2026-01-06_120000_SYN_RO-02", dead_contact_switch=True)
    project = tmp_path / "project"
    Project.create(project)
    lines = json.loads(
        _ok(["process", str(a), str(b), "-p", str(project), "--jobs", "2", "--json"])
    )
    assert [line["accepted"] for line in lines] == [True, True]
    assert "CONTACT_SWITCH_DEAD" in lines[1]["qa"]


def test_process_failure_exits_non_zero(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    path = bundle_factory(dead_contact_switch=True, wall_channels=False)
    project = tmp_path / "project"
    Project.create(project)
    result = runner.invoke(app, ["process", str(path), "-p", str(project)])
    assert result.exit_code == 1
    assert "by hand" in result.output and "of the desktop app" in result.output


def test_export_without_excel_writes_csv_and_says_so(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capa_analyze.app import capabilities

    project = tmp_path / "project"
    Project.create(project)
    _ok(["process", str(bundle), "-p", str(project), "-q"])
    monkeypatch.setattr(capabilities, "has", lambda name: name != "excel")
    result = runner.invoke(app, ["export", str(bundle), "-p", str(project)])
    assert result.exit_code == 0, result.output
    assert not any(line.endswith(".xlsx") for line in result.stdout.splitlines())
    assert any(line.endswith("_detailed.csv") for line in result.stdout.splitlines())
    assert "Excel support is not installed, so the tables were written as CSV" in result.stderr


def test_the_remedy_fits_the_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from capa_analyze.core import install

    assert install.install_kind() == "checkout"  # the tests run from the source
    assert "uv sync --all-extras" in install.extra_remedy("excel")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    receipt = tmp_path / "uv-receipt.toml"
    tool = '[tool]\nrequirements = [{ name = "capa-analyze", extras = ["app"] }]\npython = "3.13"\n'
    # The lab installer installs from its folder of wheels, which uv records.
    receipt.write_text(tool + '\n[tool.options]\nno-index = true\nfind-links = ["file:///w"]\n')
    assert install.install_kind() == "lab"
    assert "installer again" in install.extra_remedy("excel")
    assert 'leaves the "jpegls" feature out' in install.extra_remedy("jpegls")
    # From PyPI: the same command again, with the feature added to the extras.
    receipt.write_text(tool)
    assert install.install_kind() == "tool"
    assert install.extra_remedy("jpegls").endswith(
        'uv tool install --python 3.13 "capa-analyze[app,jpegls]"'
    )
    receipt.write_text("not toml [")
    assert install.install_kind() == "tool"
    assert install.extra_remedy("gui").endswith('uv tool install "capa-analyze[gui]"')


def test_the_project_comes_from_p_or_the_environment(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    Project.create(project)
    monkeypatch.setenv("CAPA_ANALYZE_PROJECT", str(project))
    _ok(["process", str(bundle), "-q"])
    assert Project.open(project).revisions(bundle.name).current() is not None
    assert "No band table imported." in _ok(["inputs", "list", bundle.name])
    monkeypatch.delenv("CAPA_ANALYZE_PROJECT")
    assert "No band table imported." in _ok(["inputs", "list", bundle.name, "-p", str(project)])
    missing = runner.invoke(app, ["inputs", "list", bundle.name])
    # CI forces colour, and the colour codes split "--project" in the usage box.
    assert missing.exit_code == 2 and "--project" in click.unstyle(missing.output)


def test_a_bad_recipe_or_read_only_project_stops_before_any_run(
    bundle: Path, tmp_path: Path
) -> None:
    project = tmp_path / "project"
    Project.create(project)
    bad = tmp_path / "bad.toml"
    bad.write_text("[mass.smooth]\nsegmentz = 3\n")
    for command in (["process", str(bundle)], ["batch"]):
        result = runner.invoke(app, [*command, "-p", str(project), "--recipe", str(bad)])
        assert result.exit_code == 2
        assert "cannot be used: The recipe is not valid: mass.smooth.segmentz" in result.output
        assert "http" not in result.output and "Finding the exposure window" not in result.output
    if sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0:
        return  # folder permissions do not stop writes there
    (project / "analysis").chmod(0o500)
    try:
        result = runner.invoke(app, ["process", str(bundle), "-p", str(project)])
    finally:
        (project / "analysis").chmod(0o700)
    assert result.exit_code == 2 and "cannot be written to" in result.output


def test_commands_always_say_something(tmp_path: Path) -> None:
    project = tmp_path / "project"
    Project.create(project)
    empty = tmp_path / "empty"
    empty.mkdir()
    added = _ok(["project", "add", str(empty), "-p", str(project)])
    assert "0 runs added, 0 already in the project, no bundle found." in added
    assert "No groups yet" in _ok(["group", "list", "-p", str(project)])
    assert "Project project: 0 runs" in _ok(["project", "status", "-p", str(project)])
    db = tmp_path / "db"
    _ok(["specimens", "init", str(db), "--no-use"])
    assert "0 specimens in" in _ok(["specimens", "list", "--db", str(db)])
    unknown = runner.invoke(app, ["inputs", "list", "NOPE-1", "-p", str(project)])
    assert unknown.exit_code == 2 and "NOPE-1 is not a bundle folder, a run" in unknown.output


def test_recipe_commands(tmp_path: Path) -> None:
    project = tmp_path / "project"
    Project.create(project)
    _ok(["recipe", "init", "-p", str(project)])
    text = (project / "recipes" / "default.toml").read_text()
    assert 'noise = "psd_band"' in text and text.startswith("# capa-analyze recipe")
    assert 'provider = "auto"' in text and "preset" not in text
    assert runner.invoke(app, ["recipe", "init", "-p", str(project)]).exit_code == 2
    shown = _ok(["recipe", "show", "-p", str(project)])
    assert 'method = "montecarlo"' in shown
    assert "valid (schema 6)" in _ok(
        ["recipe", "validate", str(project / "recipes" / "default.toml")]
    )
    old = tmp_path / "old.toml"
    old.write_text('schema = 4\npreset = "quick_look"\n')
    out = _ok(["recipe", "validate", str(old)])
    assert "preset = 'quick_look' is not used and is ignored" in out
    masks = tmp_path / "masks.toml"
    masks.write_text('schema = 5\n[ir.masks.attached]\napply = "always"\n')
    out = _ok(["recipe", "validate", str(masks)])
    assert "[ir.masks] is not used and is ignored." in out
    bad = tmp_path / "bad.toml"
    bad.write_text("schema = 2\n[mass.smooth]\nsegmentz = 3\n")
    assert runner.invoke(app, ["recipe", "validate", str(bad)]).exit_code == 2
    quick = tmp_path / "quick.toml"
    quick.write_text('[ir.uncertainty]\nmethod = "gum"\n')
    changes = json.loads(_ok(["recipe", "diff", "default", str(quick), "--json"]))
    assert {c["setting"] for c in changes} == {"ir.uncertainty.method"}
    assert runner.invoke(app, ["recipe", "diff", "preset:quick_look", "default"]).exit_code == 2


def test_specimens_commands(tmp_path: Path) -> None:
    db = tmp_path / "specimens"
    _ok(["specimens", "init", str(db), "--name", "lab", "--no-use"])
    registry = tmp_path / "specimens.toml"
    registry.write_text(
        'schema_version = 1\nmaterial = "Red Oak"\n\n[specimens.RO-70]\nnumber = 70\n'
        "dry_mass_g = 17.47692\ndry_mass_date = 2026-10-27\nweighings = [\n"
        '  { date = 2026-09-23, item = "wood", mass_g = 17.55598, balance = "analytical" },\n'
        '  { date = 2026-10-27, item = "wood", mass_g = 17.47692, balance = "analytical" },\n]\n'
    )
    report = json.loads(_ok(["specimens", "import", str(registry), "--db", str(db), "--json"]))
    assert report["written"] >= 3 and report["problems"] == []
    again = json.loads(_ok(["specimens", "import", str(registry), "--db", str(db), "--json"]))
    assert again["written"] == 0
    _ok(
        [
            "specimens",
            "log",
            "RO-70",
            "diameter",
            "69.1",
            "69.0",
            "--db",
            str(db),
            "--on",
            "2026-10-28",
        ]
    )
    inches = ["specimens", "log", "RO-70", "thickness", "0.275", "--unit", "in", "--db", str(db)]
    assert "saved as 6.985 mm" in _ok(inches)
    listed = json.loads(_ok(["specimens", "list", "--db", str(db), "--json"]))
    assert listed[0]["id"] == "RO-70" and listed[0]["dry_mass_g"] == 17.47692
    assert abs(listed[0]["diameter_mm"] - 69.05) < 1e-12
    shown = _ok(["specimens", "show", "RO-70", "--db", str(db)])
    assert "Dry mass" in shown and "diameter of wood" in shown
    book_path = tmp_path / "specimens.xlsx"
    _ok(["specimens", "export", str(book_path), "--db", str(db)])
    book = load_workbook(book_path)
    assert book.sheetnames == ["Specimens", "Entries"]
    rows = list(book["Specimens"].iter_rows(values_only=True))
    assert rows[1][0] == "RO-70" and rows[1][5] == 17.47692
    entries = list(book["Entries"].iter_rows(values_only=True))
    assert any(r[5] == "diameter" and r[8] == pytest.approx(69.05) for r in entries[1:])
    assert (tmp_path / "specimens.xlsx.provenance.json").is_file()
    # Mistakes are told in words.
    log = ["specimens", "log", "RO-70", "mass", "17.4", "--db", str(db)]
    for args, said in (
        (["specimens", "show", "RO-99", "--db", str(db)], "There is no specimen RO-99"),
        ([*log, "--on", "2026-13-01"], "'2026-13-01' is not a date"),
        ([*log, "--phase", "before"], "'before' is not one of preparation"),
        (["specimens", "log", "RO-70", "masss", "1", "--db", str(db)], "give its unit with"),
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 2 and said in result.output, result.output
        assert "http" not in result.output and "validation error" not in result.output
    _ok(["specimens", "log", "RO-70", "colour", "3", "--unit", "grade", "--db", str(db)])
    assert "17.55598 g" in shown and "[17.55598]" not in shown
    wrong = runner.invoke(app, ["specimens", "export", str(tmp_path / "s.csv"), "--db", str(db)])
    assert wrong.exit_code == 2 and "ending in .xlsx, such as s.xlsx" in wrong.output
    other = tmp_path / "pine"
    _ok(["specimens", "init", str(other), "--no-use", "--material", "White Pine=WP"])
    assert "White Pine" in (other / "capa-specimens.toml").read_text()


def test_the_default_specimen_database_works_from_any_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capa_analyze.app.settings import Settings
    from capa_analyze.cli import specimen_commands

    settings = Settings(tmp_path / "data", tmp_path / "cache")
    monkeypatch.setattr(specimen_commands, "Settings", lambda: settings)
    monkeypatch.chdir(tmp_path)
    said = _ok(["specimens", "init", "specdb"])
    assert settings.specimen_database() == tmp_path / "specdb"
    assert f"{tmp_path / 'specdb'} is now your default specimen database." in said
    said = _ok(["specimens", "init", "other"])
    assert f"(it was {tmp_path / 'specdb'})" in said
    _ok(["specimens", "use", "specdb"])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    _ok(["specimens", "list"])
    # A default that is no longer a database says where the path came from.
    settings.set_specimen_database(elsewhere)
    result = runner.invoke(app, ["specimens", "list"])
    assert result.exit_code == 2
    assert "Your default specimen database" in result.output
    assert "specimens use" in result.output
    from capa_analyze.app import processing
    from capa_analyze.core.errors import SpecimenError

    with pytest.raises(SpecimenError, match="Your default specimen database"):
        processing.specimen_database(settings=settings)


def test_one_damaged_run_does_not_stop_the_others(
    bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    damaged = bundle_factory()
    good = bundle_factory(run_id="2026-01-06_120000_SYN_RO-02")
    scalars = damaged / "scalars.parquet"
    scalars.write_bytes(scalars.read_bytes()[:20_000])
    project = tmp_path / "project"
    Project.create(project)
    result = runner.invoke(app, ["process", str(damaged), str(good), "-p", str(project)])
    assert result.exit_code == 1, result.output
    assert f"{damaged.name}: FAILED: scalars.parquet in" in result.output
    assert f"{good.name}: new revision" in result.output and "accepted" in result.output


def test_an_unexpected_error_fails_only_its_run(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capa_analyze.app import processing
    from capa_analyze.cli import common

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(common, "DEBUG", False)
    monkeypatch.setattr(processing, "process", boom)
    project = tmp_path / "project"
    Project.create(project)
    result = runner.invoke(app, ["process", str(bundle), "-p", str(project)])
    assert result.exit_code == 1
    assert (
        "FAILED: an unexpected error stopped it (RuntimeError: boom). "
        "Run the same command again with --debug for the details." in result.output
    )


def test_planned_files_that_would_replace_others(tmp_path: Path) -> None:
    from capa_analyze.app.exports import existing_files, replaced
    from capa_analyze.export.plan import PlannedFile

    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "mass.png").write_bytes(b"")
    (tmp_path / "a.csv").write_text("")
    planned = [PlannedFile("results", "a.csv"), PlannedFile("plots", "plots/mass.png")]
    planned.append(PlannedFile("results", "b.csv"))
    assert replaced(tmp_path, planned) == ["a.csv", "plots/mass.png"]
    assert existing_files(tmp_path) == {tmp_path / "a.csv", tmp_path / "plots" / "mass.png"}
    assert existing_files(tmp_path / "none") == set()
