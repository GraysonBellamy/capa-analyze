"""Run facts and health, as text for people."""

from __future__ import annotations

from html import escape
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QPushButton, QTextBrowser, QVBoxLayout, QWidget

_SEVERITY_COLOURS = {"error": "#d04040", "warning": "#d69e2e", "info": "#8c8c8c"}


def _row(label: str, value: object) -> str:
    return f"<tr><td><b>{escape(label)}</b></td><td>{escape(str(value))}</td></tr>"


def facts_html(facts: dict[str, Any], health: dict[str, Any], ir: dict[str, Any] | None) -> str:
    """The facts and health of a run as HTML."""
    rows = [
        _row("Run", facts["run_id"]),
        _row("Sample", f"{facts['sample']} ({facts['material']})"),
        _row("Operator", facts["operator"]),
        _row("Started (UTC)", facts["started_utc"].replace("T", " ")[:19]),
        _row(
            "Duration",
            "unknown" if facts["duration_s"] is None else f"{facts['duration_s'] / 60:.1f} min",
        ),
        _row("Status", health["state"]),
        _row("Seal", "sealed" if health["sealed"] else "not sealed"),
        _row("Missing files", len(health["missing"])),
        _row("Extra files", len(health["extra"])),
    ]
    if ir is not None:
        rows += [
            _row("IR frames", f"{ir['physical']} in the file, {ir['timed']} with a clock row"),
            _row("IR clock gaps", ir["gaps"]),
            _row(
                "IR profile", "qualified" if ir["qualified"] else "not qualified (raw counts only)"
            ),
        ]
    parts = ["<table cellspacing='4'>", *rows, "</table>"]
    for a in facts.get("addenda", []):
        when = (a["created_utc"] or "")[:16].replace("T", " ")
        head = f"Added after the run, {when} by {a['author']}"
        if a["reason"]:
            head += f": {a['reason']}"
        if not a["valid"]:
            head = f"Addition {a['id']} is not valid: {a['error']}"
        lines = [escape(m["text"]) for m in a["measurements"]]
        lines += [
            escape(("" if o["run_time_s"] is None else f"at {o['run_time_s']:g} s: ") + o["text"])
            for o in a["observations"]
        ]
        lines += [escape(f"{f['kind']}: {f['path'].rsplit('/', 1)[-1]}") for f in a["files"]]
        parts.append(f"<p><b>{escape(head)}</b></p><ul>")
        parts += [f"<li>{line}</li>" for line in lines]
        parts.append("</ul>")
    for title, key in (
        ("Missing", "missing"),
        ("Extra (no seal covers them)", "extra"),
        ("SQLite side files (no run data)", "side_files"),
    ):
        if health[key]:
            items = "".join(f"<li>{escape(p)}</li>" for p in health[key])
            parts.append(f"<p><b>{title}</b></p><ul>{items}</ul>")
    qa = health["qa"] + (ir["qa"] if ir else [])
    if qa:
        parts.append("<p><b>Findings</b></p><ul>")
        for q in qa:
            colour = _SEVERITY_COLOURS.get(q["severity"], "#8c8c8c")
            parts.append(
                f"<li><span style='color:{colour}'>{escape(q['severity'])}</span> "
                f"<code>{escape(q['code'])}</code>: {escape(q['message'])}</li>"
            )
        parts.append("</ul>")
    else:
        parts.append("<p>No findings.</p>")
    return "".join(parts)


class FactsPanel(QWidget):
    """A banner for unusual runs, then the facts and findings.

    Signals:
        addRequested: The user wants to add photos, masses or notes.
    """

    addRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet(
            "background:#d69e2e; color:black; padding:6px; border-radius:3px; font-weight:bold"
        )
        self.banner.hide()
        self.text = QTextBrowser()
        self.text.setOpenLinks(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.banner)
        layout.addWidget(self.text, 1)
        self.add_button = QPushButton("Add photos, masses or notes…")
        self.add_button.setToolTip(
            "Keep things made after the test with the run, in their own sealed folder"
        )
        self.add_button.setEnabled(False)
        self.add_button.clicked.connect(self.addRequested)
        layout.addWidget(self.add_button)

    def show_run(
        self,
        facts: dict[str, Any],
        health: dict[str, Any],
        banner: str | None,
        ir: dict[str, Any] | None = None,
    ) -> None:
        """Show a run."""
        self.banner.setText(banner or "")
        self.banner.setVisible(bool(banner))
        self.text.setHtml(facts_html(facts, health, ir))
        self.add_button.setEnabled(health["sealed"])

    def clear(self) -> None:
        """Show nothing."""
        self.banner.hide()
        self.text.clear()
        self.add_button.setEnabled(False)
