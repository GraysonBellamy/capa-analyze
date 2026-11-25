from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from capa_analyze.app import services, storage
from capa_analyze.app.settings import Settings
from capa_analyze.cli import app
from tests.conftest import BundleFactory

runner = CliRunner()


@pytest.fixture(autouse=True)
def private_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        services, "Settings", lambda: Settings(tmp_path / "data", tmp_path / "cache")
    )


def test_inspect_text(bundle: Path) -> None:
    result = runner.invoke(app, ["inspect", str(bundle)])
    assert result.exit_code == 0, result.output
    out = result.output
    assert bundle.name in out
    assert "balance.mass" in out and "50.00 Hz" in out
    assert "baseline" in out and "sealed, completed" in out
    assert "40 frames in the file, 40 with a clock row" in out
    assert "Qualified recording profile: yes" in out
    assert "no findings" in out
    assert "video/ir_cam0.csq (present)" in out
    assert "settling     the reading was not yet stable." in out  # explained once, below


def test_inspect_a_packed_run(bundle: Path) -> None:
    storage.pack_ir(bundle, replace=True)
    result = runner.invoke(app, ["inspect", str(bundle)])
    assert result.exit_code == 0, result.output
    assert "video/ir_cam0.csq (packed into video/ir_cam0.irpack.h5)" in result.output
    assert "MISSING" not in result.output
    assert "40 frames in the file, 40 with a clock row" in result.output  # read from the copy
    report = json.loads(runner.invoke(app, ["inspect", str(bundle), "--json"]).output)
    ir = next(c for c in report["cameras"] if c["name"] == "ir_cam0")
    assert (ir["file_present"], ir["packed_file"]) == (False, "video/ir_cam0.irpack.h5")
    assert ir["ir"]["physical_frames"] == 40


def test_inspect_a_missing_ir_file(bundle: Path) -> None:
    (bundle / "video/ir_cam0.csq").unlink()
    result = runner.invoke(app, ["inspect", str(bundle)])
    assert result.exit_code == 0, result.output
    assert "video/ir_cam0.csq (MISSING)" in result.output


def test_inspect_json_with_awkward_bundle(bundle_factory: BundleFactory) -> None:
    path = bundle_factory(trailing_frame_without_clock=True, clock_gap=True, pre_run_event=True)
    result = runner.invoke(app, ["inspect", str(path), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["facts"]["run_status"] == "completed"
    assert [c["name"] for c in report["channels"]] == [
        "ambient.humidity",
        "ambient.pressure",
        "ambient.temperature",
        "balance.mass",
        "contact_switch",
        "heater.pv",
        "inner_wall_temperature",
        "outer_wall_temperature",
    ]
    assert report["windows"][0]["name"] == "checklist"
    ir = next(c for c in report["cameras"] if c["name"] == "ir_cam0")["ir"]
    assert (ir["physical_frames"], ir["timed_frames"]) == (40, 39)
    assert ir["clock_gaps"][0]["label"] == "shutter recalibration"
    codes = {q["code"] for q in report["health"]["qa"]}
    assert codes == set()  # pre-run events, a trailing frame and shutter gaps are expected
    assert report["capabilities"]["run"]["ir_cam0"] == ["counts", "factory_constants"]


def test_inspect_without_frames(bundle: Path) -> None:
    report = json.loads(
        runner.invoke(app, ["inspect", str(bundle), "--json", "--no-frames"]).output
    )
    assert all("ir" not in c for c in report["cameras"])


def test_verify_quick_and_full(bundle: Path) -> None:
    ok = runner.invoke(app, ["verify", str(bundle)])
    assert ok.exit_code == 0, ok.output
    assert "Result   OK" in ok.output and "Not checked in quick mode (use --full): 2" in ok.output
    assert " %  " not in ok.output  # no progress lines when not on a terminal
    whole = runner.invoke(app, ["verify", str(bundle), "--full"])
    assert whole.exit_code == 0, whole.output
    assert "Mode     full" in whole.output and "Not checked" not in whole.output
    csq = bundle / "video/ir_cam0.csq"
    data = bytearray(csq.read_bytes())
    data[100_000] ^= 1
    csq.write_bytes(bytes(data))
    assert runner.invoke(app, ["verify", str(bundle)]).exit_code == 0
    full = runner.invoke(app, ["verify", str(bundle), "--full", "--json"])
    assert full.exit_code == 1
    assert json.loads(full.output)["failed"] == ["video/ir_cam0.csq"]


def test_verify_reports_missing_and_unsealed(bundle_factory: BundleFactory) -> None:
    missing = runner.invoke(app, ["verify", str(bundle_factory(missing_video=True)), "--json"])
    assert missing.exit_code == 1
    assert json.loads(missing.output)["missing"] == ["video/visible_cam0.mkv"]
    unsealed = runner.invoke(app, ["verify", str(bundle_factory(run_id="u", sealed=False))])
    assert unsealed.exit_code == 1 and "Not sealed" in unsealed.output


def test_not_a_bundle(tmp_path: Path) -> None:
    result = runner.invoke(app, ["inspect", str(tmp_path)])
    assert result.exit_code == 2
    assert "not a CAPA run bundle" in result.output
    missing = runner.invoke(app, ["inspect", str(tmp_path / "nope")])
    assert missing.exit_code == 2 and "there is no such folder" in missing.output
    no_project = runner.invoke(app, ["project", "status", "-p", str(tmp_path / "nope")])
    assert no_project.exit_code == 2 and "capa-analyze project init" in no_project.output


def test_inspect_a_half_copied_data_file(bundle: Path) -> None:
    scalars = bundle / "scalars.parquet"
    scalars.write_bytes(scalars.read_bytes()[:20_000])
    result = runner.invoke(app, ["inspect", str(bundle)])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "Channels\n  cannot be read; see Health below" in out
    assert "[error] scalars.parquet in" in out and "interrupted copy" in out
    assert "no findings" not in out


def test_inspect_findings_are_one_list() -> None:
    from capa_analyze.cli.bundle_commands import _findings

    warning = {"severity": "warning", "code": "IR_CLOCK_GAPS", "message": "Gaps."}
    report: dict[str, object] = {
        "health": {"qa": []},
        "cameras": [{"name": "ir_cam0", "ir": {"qa": [warning]}}],
    }
    assert _findings(report) == ["[warning] IR_CLOCK_GAPS: Gaps."]
    report["cameras"] = [{"name": "ir_cam0", "ir_error": "it cannot be read"}]
    assert _findings(report) == ["[error] ir_cam0: it cannot be read"]
