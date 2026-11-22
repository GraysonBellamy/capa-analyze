"""One-page reports of a run or a group, as HTML and PDF.

| Item | Files |
|---|---|
| ``report`` of a run | ``<run_id>_report.html`` and ``.pdf``: the run, its revision, the specimen and where its dry mass and diameter came from, the exposure, the key metrics, the QA findings, and the mass, MLR and temperature figures |
| ``report`` of a group | ``<group>_report.html`` and ``.pdf``: the group, its revision and rule, each run's metrics with their mean and standard deviation, the runs left out and why, QA, and production's three group figures |

The HTML file is self-contained (figures inline as SVG), so it can be mailed
or opened anywhere. Both name their revision, and each has a
``.provenance.json`` beside it. Needs matplotlib (the ``plots`` extra).
"""

from __future__ import annotations

import html
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.figures import group_panels, run_panels
from capa_analyze.export.files import prepare, write_sidecar
from capa_analyze.export.group import file_stem, prepare_group
from capa_analyze.pipeline.group import METRICS
from capa_analyze.pipeline.process import PRODUCT_1S, SUMMARY
from capa_analyze.pipeline.revision import Revision
from capa_analyze.plotting.figures import GroupPanel, RunPanel, figure, group_title, style
from capa_analyze.plotting.report import report_page, svg

CSS = """
body { font-family: system-ui, sans-serif; color: #222; max-width: 60rem; margin: 2rem auto;
       padding: 0 1rem; font-size: 14px; }
h1 { font-size: 1.5rem; margin-bottom: 0.2rem; }
.sub { color: #555; margin-top: 0; }
table { border-collapse: collapse; margin: 1rem 0; }
td, th { padding: 0.2rem 0.8rem 0.2rem 0; text-align: left; vertical-align: top; }
th { border-bottom: 1px solid #ccc; }
td.n { text-align: right; font-variant-numeric: tabular-nums; }
.facts td:first-child { color: #555; }
.error { color: #b00020; } .warning { color: #8a5a00; }
figure { margin: 1rem 0; } svg { max-width: 100%; height: auto; }
"""


def _fmt(value: Any, spec: str = ".4g", unit: str = "") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        text = format(value, spec)
    else:
        text = str(value)
    return f"{text} {unit}".strip()


def _qa_notes(items: Sequence[dict[str, Any]]) -> list[tuple[str, str]]:
    """``(severity, line)`` of each finding, most severe first."""
    order = {"error": 0, "warning": 1, "info": 2}
    ranked = sorted(items, key=lambda q: order.get(str(q.get("severity")), 3))
    return [(str(q["severity"]), f"{q['severity']}: {q['code']}: {q['message']}") for q in ranked]


def run_facts(revision: Revision) -> list[tuple[str, str]]:
    """The key facts of a run revision, for people."""
    s = revision.json(SUMMARY) if SUMMARY in revision.manifest.get("files", {}) else {}
    exposure = s.get("exposure", {})
    return [
        ("Run", revision.run.run_id),
        ("Revision", revision.rev_id),
        ("Specimen", _fmt(s.get("specimen_id"))),
        ("Dry mass", f"{_fmt(s.get('dry_mass_g'), '.4f', 'g')} ({_fmt(s.get('dry_mass_source'))})"),
        (
            "Diameter",
            f"{_fmt(s.get('diameter_mm'), '.2f', 'mm')} ({_fmt(s.get('diameter_source'))})",
        ),
        ("Exposure source", _fmt(exposure.get("source"))),
        ("Exposure duration", _fmt(s.get("exposure_duration_s"), ".1f", "s")),
        ("Tare", f"{_fmt(s.get('tare_g'), '.4f', 'g')} ({_fmt(s.get('tare_source'))})"),
        ("Peak MLR", _fmt(s.get("peak_mlr_kg_m2_s"), ".5f", "kg/m²/s")),
        ("Peak MLR time", _fmt(s.get("peak_mlr_time_s"), ".0f", "s")),
        ("Total mass loss", _fmt(s.get("total_mass_loss_g"), ".3f", "g")),
        ("Closure error", _fmt(s.get("closure_error_g"), ".4f", "g")),
        ("Residue fraction", _fmt(s.get("residue_fraction"), ".3f")),
        ("Peak back-face T", _fmt(s.get("peak_back_temperature_k"), ".1f", "K")),
        ("Median σ_T", _fmt(s.get("median_tc_sigma_k"), ".2f", "K")),
        ("Mass fit", _fmt(s.get("fit", {}).get("smoother"))),
        ("Worst QA", _fmt(s.get("worst_qa"))),
    ]


def group_facts(revision: Revision) -> list[tuple[str, str]]:
    """The key facts of a group revision, for people."""
    s = revision.json(SUMMARY)
    group = revision.manifest["group"]
    rule = group.get("rule") or {}
    facts = [
        ("Group", str(group["id"])),
        ("Revision", revision.rev_id),
        ("Runs averaged", _fmt(s.get("n_runs"))),
        ("Runs left out", str(len(group.get("excluded", [])))),
        ("Rows", f"{_fmt(s.get('rows'))} ({_fmt(s.get('length'))})"),
        ("Peak mean MLR", _fmt(s.get("peak_mean_mlr_kg_m2_s"), ".5f", "kg/m²/s")),
        ("Peak mean MLR time", _fmt(s.get("peak_mean_mlr_time_s"), ".0f", "s")),
        ("Peak mean back-face T", _fmt(s.get("peak_mean_back_temperature_k"), ".1f", "K")),
        ("Worst QA", _fmt(revision.manifest.get("summary", {}).get("worst_qa"))),
    ]
    facts += [(f"Rule: {k}", _fmt(v)) for k, v in rule.items()]
    for name, label, unit in METRICS:
        stat = s.get("statistics", {}).get(name, {})
        sd = stat.get("sd")
        value = _fmt(stat.get("mean"), ".4g", unit)
        facts.append((f"{label}, mean ± sd", f"{value} ± {_fmt(sd, '.2g')}"))
    return facts


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], numeric_from: int = 1) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join(
        "<tr>"
        + "".join(
            f"<td{' class=n' if i >= numeric_from else ''}>{html.escape(c)}</td>"
            for i, c in enumerate(row)
        )
        + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _html(
    title: str,
    subtitle: str,
    facts: Sequence[tuple[str, str]],
    extra: str,
    notes: Sequence[tuple[str, str]],
    panels: Sequence[tuple[GroupPanel | RunPanel, str]],
    panel_title: str,
) -> str:
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in facts)
    qa = "".join(f'<li class="{html.escape(sev)}">{html.escape(line)}</li>' for sev, line in notes)
    figures = "".join(f"<figure>{svg(figure(panel, panel_title))}</figure>" for panel, _ in panels)
    return (
        "<!doctype html>\n<html lang=en><head><meta charset=utf-8>"
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"
        f"<h1>{html.escape(title)}</h1><p class=sub>{html.escape(subtitle)}</p>"
        f'<table class="facts">{rows}</table>{extra}'
        + (f"<h2>QA</h2><ul>{qa}</ul>" if qa else "<h2>QA</h2><p>No findings.</p>")
        + f"{figures}</body></html>\n"
    )


def _write(
    folder: Path,
    stem: str,
    page_html: str,
    title: str,
    subtitle: str,
    facts: list[tuple[str, str]],
    notes: list[str],
    panels: Sequence[tuple[GroupPanel | RunPanel, str]],
    panel_title: str,
    provenance: dict[str, Any],
) -> list[Path]:
    path = folder / f"{stem}_report.html"
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(page_html, encoding="utf-8")
    os.replace(tmp, path)
    written = [path, write_sidecar(path, {**provenance, "format": "report"})]
    titled = [(panel, panel_title) for panel, _ in panels]
    page = report_page(title, subtitle, facts, notes, titled)
    pdf = folder / f"{stem}_report.pdf"
    tmp = pdf.with_name(pdf.name + ".partial.pdf")
    page.savefig(
        tmp,
        metadata={
            "Title": title,
            "Subject": f"capa-analyze revision {provenance['revision']}",
        },
    )
    os.replace(tmp, pdf)
    written += [pdf, write_sidecar(pdf, {**provenance, "format": "report"})]
    return written


def export_run_report(run: Run | None, revision: Revision, folder: Path) -> list[Path]:
    """Write ``<run_id>_report.html`` and ``.pdf``."""
    if PRODUCT_1S not in revision.manifest.get("files", {}):
        raise CapaAnalyzeError(f"Revision {revision.rev_id} has no 1 s product; process the run.")
    common = prepare(run, revision, folder)
    run_id = revision.run.run_id
    subtitle = (
        f"Revision {revision.rev_id}, made {revision.manifest.get('created_utc', '')[:19]} UTC"
    )
    facts = run_facts(revision)
    notes = _qa_notes(revision.json("qa.json"))
    with style():
        panels: list[tuple[GroupPanel | RunPanel, str]] = list(
            run_panels(revision.table(PRODUCT_1S), run_id)
        )
        page = _html(run_id, subtitle, facts, "", notes, panels, run_id)
        return _write(
            folder,
            run_id,
            page,
            run_id,
            subtitle,
            facts,
            [n for _, n in notes],
            panels,
            run_id,
            common,
        )


def export_group_report(
    revision: Revision, members: Sequence[Revision], folder: Path
) -> list[Path]:
    """Write ``<group>_report.html`` and ``.pdf``.

    Raises:
        CapaAnalyzeError: The member revisions are not given (the figures draw every run).
    """
    common = prepare_group(revision, members, folder)
    if not members:
        raise CapaAnalyzeError("The group report draws every run: give the member revisions.")
    group_id = revision.group_id
    assert group_id is not None
    subtitle = (
        f"Revision {revision.rev_id}, made {revision.manifest.get('created_utc', '')[:19]} UTC"
    )
    facts = group_facts(revision)
    summary = revision.json(SUMMARY)
    header = ["Run", *[f"{label} ({unit})" if unit else label for _, label, unit in METRICS]]
    rows = [
        [str(r["run_id"]), *[_fmt(r.get(name), ".4g") for name, _, _ in METRICS]]
        for r in summary.get("runs", [])
    ]
    excluded = revision.manifest["group"].get("excluded", [])
    extra = "<h2>Runs</h2>" + _table(header, rows)
    if excluded:
        extra += "<h2>Left out</h2>" + _table(
            ["Run", "By", "Date", "Reason"],
            [
                [d["run_id"], d["author"], str(d["date"])[:10], d.get("reason") or ""]
                for d in excluded
            ],
            numeric_from=99,
        )
    qa = _qa_notes(revision.json("qa.json"))
    notes = [
        f"left out {d['run_id']} ({d['author']})" + (f": {d['reason']}" if d.get("reason") else "")
        for d in excluded
    ]
    notes += [line for _, line in qa if "GROUP_RUN_EXCLUDED" not in line]
    title = group_title(group_id)
    with style():
        panels: list[tuple[GroupPanel | RunPanel, str]] = list(group_panels(revision, members))
        page = _html(group_id, subtitle, facts, extra, qa, panels, title)
        return _write(
            folder,
            file_stem(group_id),
            page,
            group_id,
            subtitle,
            facts,
            notes,
            panels,
            title,
            common,
        )


__all__ = ["export_group_report", "export_run_report", "group_facts", "run_facts"]
