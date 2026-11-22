from __future__ import annotations

import pytest

from capa_analyze.app import capabilities
from capa_analyze.core.errors import CapaAnalyzeError, MissingCapabilityError


def test_detect_lists_the_gui() -> None:
    names = [c.name for c in capabilities.detect()]
    assert "gui" in names


def test_detect_lists_excel_and_the_video() -> None:
    by_name = {c.name: c for c in capabilities.detect()}
    assert by_name["excel"].modules == ("fastexcel", "openpyxl")
    assert "av" in by_name["gui"].modules
    assert "bayes" not in by_name  # removed with the Bayesian fit


def test_available_follows_the_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities, "_has_module", lambda name: name != "pyqtgraph")
    gui = next(c for c in capabilities.detect() if c.name == "gui")
    assert not gui.available
    assert "capa-analyze[gui]" in gui.remedy


def test_require_returns_an_installed_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities, "_has_module", lambda name: True)
    assert capabilities.require("gui").available


def test_require_names_the_remedy_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities, "_has_module", lambda name: False)
    with pytest.raises(MissingCapabilityError) as excinfo:
        capabilities.require("gui")
    assert excinfo.value.capability == "gui"
    assert "capa-analyze[gui]" in str(excinfo.value)
    assert isinstance(excinfo.value, CapaAnalyzeError)


def test_require_rejects_an_unknown_name() -> None:
    with pytest.raises(KeyError):
        capabilities.require("no-such-feature")
