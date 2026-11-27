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
    assert '"gui" extra' in result.output


def test_main_entry_point(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["version"])
    assert excinfo.value.code == 0
    assert capa_analyze.__version__ in capsys.readouterr().out


def test_an_unexpected_error_prints_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from capa_analyze.cli import common

    def boom() -> None:
        raise RuntimeError("a fault in a library\nwith a second line")

    monkeypatch.setattr(common, "DEBUG", False)
    monkeypatch.setattr(capabilities, "detect", boom)
    with pytest.raises(SystemExit) as stop:
        main(["doctor"])
    assert stop.value.code == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert err == [
        "capa-analyze stopped on an unexpected error (RuntimeError: a fault in a library). "
        "Run the same command again with --debug for the details."
    ]
    # --debug anywhere on the line shows the traceback instead.
    with pytest.raises(RuntimeError, match="a fault in a library"):
        main(["doctor", "--debug"])


def test_output_to_a_code_page_does_not_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import sys

    raw = io.BytesIO()
    stdout = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")  # "\r\n" on Windows
    monkeypatch.setattr(sys, "stdout", stdout)
    with pytest.raises(SystemExit):
        main(["version"])
    print("rho is ρ")  # a character cp1252 lacks
    stdout.flush()
    assert raw.getvalue().decode("cp1252").endswith("rho is ?\n")


def test_take_debug() -> None:
    from capa_analyze.cli.common import take_debug

    assert take_debug(["process", "--debug", "x"]) == (True, ["process", "x"])
    assert take_debug(["process", "x"]) == (False, ["process", "x"])
    assert take_debug(["add", "--", "--debug"]) == (False, ["add", "--", "--debug"])


def _commands(group: object, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Every leaf command of the command line, as its words."""
    out: list[tuple[str, ...]] = []
    for name, command in getattr(group, "commands", {}).items():
        if hasattr(command, "commands"):
            out += _commands(command, (*prefix, name))
        else:
            out.append((*prefix, name))
    return out


def test_the_help_shows_the_usual_order_and_each_command_an_example() -> None:
    import typer

    top = runner.invoke(app, ["-h"])
    assert top.exit_code == 0
    assert "The usual order" in top.output and "capa-analyze batch -p" in top.output
    for heading in ("Runs and results", "One run's bundle", "Lab data", "This install"):
        assert heading in top.output
    no_example = []
    for words in _commands(typer.main.get_command(app)):
        if words in {("doctor",), ("calibrate", "emissivity")}:
            continue
        text = runner.invoke(app, [*words, "--help"]).output
        if "Example" not in text:
            no_example.append(" ".join(words))
    assert no_example == []


def test_errors_are_described_in_words() -> None:
    from typing import Literal

    from pydantic import BaseModel, ValidationError

    from capa_analyze.cli.common import describe

    class Entry(BaseModel):
        phase: Literal["preparation", "after_test"]

    with pytest.raises(ValidationError) as caught:
        Entry.model_validate({"phase": "before"})
    text = describe(caught.value)
    assert text == "phase: Input should be 'preparation' or 'after_test', not 'before'"
    assert "http" not in text and "validation error" not in text
    assert describe(KeyError("RO-99")) == "RO-99 was not found."
    assert describe(FileExistsError(17, "File exists", "db")) == "db already exists."
    assert describe(FileNotFoundError(2, "No such file", "x.toml")) == "x.toml does not exist."
    assert "permission denied" in describe(PermissionError(13, "Permission denied", "out.csv"))
    assert describe(ValueError("plain")) == "plain"


def test_step_progress(capsys: pytest.CaptureFixture[str]) -> None:
    from capa_analyze.cli.common import step_progress

    report = step_progress(quiet=False, as_json=False)
    for done in (0, 5, 10):
        report(done, 10, "Composite video")
    # The first line at once, then at most one every 5 s, and always the last.
    assert capsys.readouterr().err.splitlines() == [
        "  Composite video:   0.0 %",
        "  Composite video: 100.0 %",
    ]
    quiet = step_progress(quiet=True, as_json=False)
    quiet(10, 10, "Composite video")
    assert capsys.readouterr().err == ""
