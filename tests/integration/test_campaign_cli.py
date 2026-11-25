"""A campaign from the command line: project, groups, batch, average, export, exit codes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from capa_analyze.cli.main import app
from capa_analyze.export import AVERAGED_HEADER
from capa_analyze.project import Project
from capa_analyze.testing import make_bundle

runner = CliRunner()
RO = "red_oak/25kW_21O2"
DF = "douglas_fir/30kW_21O2"


def _run(args: list[str], code: int = 0) -> str:
    result = runner.invoke(app, args)
    assert result.exit_code == code, result.output
    return result.output


@pytest.fixture
def campaign(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    bundles = tmp_path / "bundles"
    ids = []
    for i, (material, flux) in enumerate(
        (("Red Oak", 25.0), ("Red Oak", 25.0), ("Douglas Fir", 30.0), ("Red Oak", None))
    ):
        run_id = f"2026-01-{5 + i:02d}_120000_SYN_X-{i + 1:02d}"
        make_bundle(
            bundles,
            run_id=run_id,
            sample_id=f"SYN_X-{i + 1:02d}",
            material=material,
            target_flux_kw_m2=flux,
        )
        ids.append(run_id)
    project = tmp_path / "project"
    _run(["project", "init", str(project)])
    # Mass only: these tests are about the campaign, not the IR chain.
    Project.open(project).write_recipe("[ir]\ntemperature = false\n")
    return project, bundles, ids


def test_batch_average_export(campaign: tuple[Path, Path, list[str]], tmp_path: Path) -> None:
    project, bundles, ids = campaign
    added = json.loads(_run(["project", "add", str(bundles), "-p", str(project), "--json"]))
    assert [a["run_id"] for a in added["added"]] == ids
    assert list(added["unplaced"]) == [ids[3]]  # no target flux recorded
    groups = json.loads(_run(["group", "list", "-p", str(project), "--json"]))
    assert groups == {DF: [ids[2]], RO: [ids[0], ids[1]]}

    first = json.loads(_run(["batch", "-p", str(project), "--json"]))
    assert [(r["run_id"], r["state"]) for r in first["runs"]] == [
        (ids[0], "processed"),
        (ids[1], "processed"),
        (ids[2], "processed"),
    ]
    lines = {g["group"]: g for g in first["groups"]}
    assert lines[RO]["runs"] == 2 and lines[RO]["accepted"] and not lines[RO]["reused"]
    assert lines[DF]["runs"] == 1 and lines[DF]["worst_qa"] == "warning"  # one run

    again = json.loads(_run(["batch", "-p", str(project), "--json"]))
    assert {r["state"] for r in again["runs"]} == {"current"}
    assert {g["group"]: g["reused"] for g in again["groups"]} == {RO: True, DF: True}
    assert again["groups"][1]["revision"] == lines[RO]["revision"]

    # A mistyped group id makes a new group, and says so; once empty it is skipped.
    typo = "red_oak/25kW_21O2x"
    made = _run(["group", "include", typo, "SYN_X-01", "-p", str(project)])
    assert f"Created the group {typo} of hand-picked runs, with {ids[0]}" in made
    _run(["group", "exclude", typo, ids[0], "-p", str(project)])
    skipped = json.loads(_run(["batch", "-p", str(project), "--json"]))
    assert {g["group"]: g.get("skipped") for g in skipped["groups"]}[typo] == (
        "it has no runs, so it was not averaged"
    )
    assert f"{typo}: it has no runs" in _run(["average", "-p", str(project)])
    _run(["average", "-g", typo, "-p", str(project)], code=1)  # named: an error
    assert "Removed the group" in _run(["group", "remove", typo, "-p", str(project)])
    _run(["group", "remove", RO, "-p", str(project)], code=2)  # made from the runs' facts
    assert typo not in json.loads(_run(["group", "list", "-p", str(project), "--json"]))

    _run(["group", "exclude", RO, ids[1], "-p", str(project), "--reason", "cracked at 30 s"])
    shown = json.loads(_run(["group", "show", RO, "-p", str(project), "--json"]))
    assert [m["run_id"] for m in shown["members"]] == [ids[0]]
    assert shown["excluded"][0]["reason"] == "cracked at 30 s"
    averaged = json.loads(_run(["average", "-g", RO, "-p", str(project), "--json"]))
    assert averaged[0]["runs"] == 1 and averaged[0]["revision"] != lines[RO]["revision"]

    out = json.loads(
        _run(
            [
                "export",
                RO,
                "-p",
                str(project),
                "--formats",
                "excel,csv,parquet",
                "--out",
                str(tmp_path / "out"),
                "--json",
            ]
        )
    )
    names = sorted(Path(f).name for f in out["files"])
    assert "averaged.csv" in names and "red_oak_25kW_21O2.xlsx" in names
    header = (tmp_path / "out" / "averaged.csv").read_text().splitlines()[0]
    assert tuple(header.split(",")[:10]) == AVERAGED_HEADER

    status = json.loads(_run(["project", "status", "-p", str(project), "--json"]))
    assert {g["group"]: g["accepted"] is not None for g in status["groups"]} == {
        RO: True,
        DF: True,
    }
    text = _run(["project", "status", "-p", str(project)])
    assert "in no group" in text
    assert "None" not in text and "QA" not in text
    assert "findings: " in text and "(worst: warning)" in text
    batch_text = _run(["batch", "-p", str(project), "--force"])
    assert "None" not in batch_text and "worst QA" not in batch_text
    assert "kg/m²/s at" in batch_text and "s of exposure" in batch_text


def test_exit_codes(campaign: tuple[Path, Path, list[str]]) -> None:
    project, bundles, ids = campaign
    _run(["project", "add", str(bundles), "-p", str(project)], code=0)
    _run(["average", "-g", "nope/none", "-p", str(project)], code=2)
    _run(["batch", "-p", str(project.parent / "missing")], code=2)
    _run(["group", "exclude", RO, "no-such-run", "-p", str(project)], code=2)
    # A reason is optional: leave a run out and put it back without one.
    _run(["group", "exclude", RO, ids[0], "-p", str(project)])
    shown = json.loads(_run(["group", "show", RO, "-p", str(project), "--json"]))
    assert shown["excluded"][0]["reason"] is None
    assert f"left out {ids[0]} by " in _run(["group", "show", RO, "-p", str(project)])
    _run(["group", "include", RO, ids[0], "-p", str(project)])
    # Nothing processed yet: averaging fails for each group.
    failed = json.loads(_run(["average", "-p", str(project), "--json"], code=1))
    assert all("no accepted revision" in g["error"] for g in failed)
    # A bundle that moved away fails its run (and so its group); the others go on.
    (bundles / ids[1]).rename(bundles.parent / "elsewhere")
    report = json.loads(_run(["batch", "-p", str(project), "--json"], code=1))
    states = {r["run_id"]: r["state"] for r in report["runs"]}
    assert states == {ids[0]: "processed", ids[1]: "failed", ids[2]: "processed"}
    assert {g["group"]: "error" in g for g in report["groups"]} == {RO: True, DF: False}
    ro = next(g for g in report["groups"] if g["group"] == RO)
    assert "remove it from the project" in ro["error"]
    # Removing the run that cannot be processed lets its group be averaged.
    _run(["group", "exclude", RO, ids[0], "-p", str(project), "--reason", "test"])
    out = _run(["project", "remove", "SYN_X-02", "-p", str(project)])
    assert f"Removed {ids[1]} from the project" in out
    assert ids[1] not in Project.open(project).run_ids()
    assert Project.open(project).config.groups[RO].exclude[0].run_id == ids[0]
    _run(["group", "include", RO, ids[0], "-p", str(project)])
    averaged = json.loads(_run(["average", "-g", RO, "-p", str(project), "--json"]))
    assert averaged[0]["runs"] == 1
    _run(["project", "remove", ids[1], "-p", str(project)], code=2)


def test_parallel_batch(campaign: tuple[Path, Path, list[str]]) -> None:
    """``--jobs 2`` processes in worker processes and accepts each revision."""
    project, bundles, _ = campaign
    _run(["project", "add", str(bundles), "-p", str(project)])
    report = json.loads(_run(["batch", "-p", str(project), "--jobs", "2", "--json"]))
    assert [r["state"] for r in report["runs"]] == ["processed"] * 3
    assert all(r["accepted"] for r in report["runs"])
    assert all("error" not in g for g in report["groups"])


def test_add_says_what_it_did_and_status_what_is_out_of_date(
    campaign: tuple[Path, Path, list[str]], tmp_path: Path
) -> None:
    project, bundles, ids = campaign
    (bundles / "old/30kW/ir_data").mkdir(parents=True)
    first = _run(["project", "add", str(bundles), "-p", str(project)])
    assert f"{ids[0]}: added" in first and "old: no run here, skipped" in first
    again = json.loads(_run(["project", "add", str(bundles), "-p", str(project), "--json"]))
    assert again["added"] == [] and {f["kind"] for f in again["found"]} == {"known"}
    # Another copy of a run the project has: reported, and the project keeps its copy.
    shutil.copytree(bundles / ids[0], tmp_path / "copy" / ids[0])
    text = _run(["project", "add", str(tmp_path / "copy"), "-p", str(project)])
    assert "not added: another copy; the project uses" in text
    assert Project.open(project).location(ids[0]).path == str(bundles / ids[0])  # type: ignore[union-attr]

    _run(["batch", "-g", DF, "-p", str(project)])
    status = json.loads(_run(["project", "status", "-p", str(project), "--json"]))
    states = {r["run_id"]: (r["state"], r["bundle"]) for r in status["runs"]}
    assert states[ids[2]] == ("current", "found") and states[ids[0]] == ("none", "found")
    Project.open(project).write_recipe("[ir]\ntemperature = false\n[mass.smooth]\nsegments = 60\n")
    shutil.rmtree(bundles / ids[0])
    text = _run(["project", "status", "-p", str(project)])
    assert "out of date (its recipe changed: mass.smooth.segments)" in text
    assert "bundle missing" in text
