from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

import capa_analyze
from capa_analyze.app import capabilities
from capa_analyze.cli import app, main

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert capa_analyze.__version__ in result.output


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"capa-analyze {capa_analyze.__version__}"


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "doctor" in result.output
    assert "gui" in result.output


def test_doctor_text_report() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Optional features:" in result.output
    assert "gui" in result.output


def test_doctor_json_report() -> None:
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["capa_analyze"] == capa_analyze.__version__
    assert {"python", "platform", "executable", "capabilities"} <= report.keys()
    gui = next(c for c in report["capabilities"] if c["name"] == "gui")
    assert isinstance(gui["available"], bool)
    assert (gui["remedy"] is None) == gui["available"]


def test_gui_command_stops_with_a_remedy_when_qt_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(capabilities, "_has_module", lambda name: False)
    result = runner.invoke(app, ["gui"])
    assert result.exit_code == 2
    assert "capa-analyze[gui]" in result.output


def test_main_entry_point(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["version"])
    assert excinfo.value.code == 0
    assert capa_analyze.__version__ in capsys.readouterr().out
