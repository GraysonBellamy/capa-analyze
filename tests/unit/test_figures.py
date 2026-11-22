"""Figures hold the arrays they are given, with production's band rule and style."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest

from capa_analyze.plotting.figures import Series, group_figure, group_title, run_figure, save, style
from capa_analyze.plotting.style import BLUE, GRAY, RC

NAN = np.nan


def _band(fig: object) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper edges of the figure's filled band."""
    ax = fig.axes[0]  # type: ignore[attr-defined]
    [poly] = ax.collections
    vertices = poly.get_paths()[0].vertices
    n = (len(vertices) - 1) // 2
    return vertices[1:n, 1], vertices[n + 1 : 2 * n][::-1, 1]


def test_group_figure_temperature() -> None:
    t = np.arange(5.0)
    mean = np.array([300.0, 310.0, 320.0, NAN, NAN])
    se = np.array([1.0, 2.0, 3.0, NAN, NAN])
    runs = [Series(t, mean + 1), Series(t, mean - 1), Series(t, np.full(5, NAN))]
    with style():
        inside = bool(mpl.rcParams["axes.spines.top"])
        fig = group_figure("tc", runs, t, mean, se, group_title("red_oak/25kW_21O2"))
    after = bool(mpl.rcParams["axes.spines.top"])
    assert (inside, after) == (False, True)  # nothing global is left behind
    ax = fig.axes[0]
    assert ax.get_title() == "red oak 25 kW_21O2"
    assert ax.get_ylabel() == "Back-face temperature (K)"
    *greys, line = ax.lines
    assert len(greys) == 2  # the run without a temperature is left out
    assert all(g.get_color() == GRAY and g.get_alpha() == 0.45 for g in greys)
    assert line.get_color() == BLUE and line.get_linewidth() == 1.9
    assert np.array_equal(line.get_ydata(), mean[:3])  # only where the mean is finite
    lower, upper = _band(fig)
    assert np.allclose(lower, mean[:3] - se[:3]) and np.allclose(upper, mean[:3] + se[:3])
    legend = ax.get_legend()
    assert legend is not None and "combined SE" in legend.get_texts()[1].get_text()


def test_group_figure_two_standard_errors() -> None:
    t = np.arange(4.0)
    mean = np.array([10.0, 9.0, 8.0, 7.0])
    se = np.array([0.1, 0.2, 0.1, NAN])
    fig = group_figure("mass", [Series(t, mean)], t, mean, se, "g", k=2)
    lower, upper = _band(fig)
    assert np.allclose(lower[:3], mean[:3] - 2 * se[:3])
    assert np.allclose(upper[:3], mean[:3] + 2 * se[:3])
    legend = fig.axes[0].get_legend()
    assert legend is not None and legend.get_texts()[1].get_text() == r"$\pm$ 2 SEM"
    assert np.asarray(fig.axes[0].lines[-1].get_ydata()).size == 4  # mass and MLR: every row


def test_run_figure_and_save(tmp_path: Path) -> None:
    t = np.arange(3.0)
    v = np.array([1.0, 2.0, NAN])
    with style():
        fig = run_figure("mlr", t, v, v - 0.1, v + 0.1, "RO-70", "95 % band")
        assert fig.axes[0].get_ylabel().startswith("MLR")
        pdf = save(fig, tmp_path / "a.pdf", {"Title": "t", "Subject": "rev 1", "Other": "x"})
        png = save(fig, tmp_path / "a.png", {"Title": "t", "Subject": "rev 1"})
    assert pdf.read_bytes().startswith(b"%PDF") and b"rev 1" in pdf.read_bytes()
    assert png.read_bytes()[:4] == b"\x89PNG" and b"rev 1" in png.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pdf", "a.png"]
    assert RC["savefig.dpi"] == 300


def test_missing_matplotlib_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from capa_analyze.core.errors import MissingCapabilityError

    real = builtins.__import__

    def refuse(name: str, *args: object, **kwargs: object) -> object:
        if name == "matplotlib":
            raise ImportError(name)
        return real(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(MissingCapabilityError, match="plots"):
        group_figure("mass", [], np.arange(2.0), np.ones(2), np.ones(2), "t")
