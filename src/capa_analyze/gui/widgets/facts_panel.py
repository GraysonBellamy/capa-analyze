"""Run facts and health, as text for people."""

from __future__ import annotations

from html import escape
from typing import Any

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QLabel, QPushButton, QTextBrowser, QToolTip, QVBoxLayout, QWidget

from capa_analyze.gui import colours, links
from capa_analyze.gui.names import local_time

_SEVERITY_STATES = {"error": "error", "warning": "warning", "info": "quiet"}
_SEVERITY_ORDER = {"info": 0, "warning": 1, "error": 2}


TERMS = {
    "Started": "Local time; the run folder records it in UTC.",
    "Seal": "The list of every recorded file with its checksum, written when the "
    "recording ended. Sealed: every file is there and unchanged.",
    "IR clock gaps": "Places where the camera's frames are further apart in time than "
    "they should be (frames dropped or the clock jumped).",
    "IR profile": "Qualified: the camera's constants are known, so frames convert to "
    "temperature. Not qualified: raw counts only.",
    "Missing files": "Files the seal lists that are not in the folder.",
    "Extra files": "Files in the folder that the seal does not list, such as a photo "
    "copied in later; they are not part of the recording.",
}
"""What the less familiar facts mean, shown when the pointer rests on their name."""


def _row(label: str, value: object) -> str:
    name = escape(label)
    if label in TERMS:  # a link only so the browser reports the hover; it opens nothing
        name = f"<a href='term:{name}' style='text-decoration:none'>{name}</a>"
    return f"<tr><td><b>{name}</b></td><td>{escape(str(value))}</td></tr>"


def facts_html(
    facts: dict[str, Any],
    health: dict[str, Any],
    ir: dict[str, Any] | None,
    result_qa: list[dict[str, Any]] | None = None,
) -> str:
    """The facts and health of a run as HTML, then every finding: the recording's and,
    once processed, the accepted result's (``result_qa``)."""
    rows = [
        _row("Run", facts["run_id"]),
        _row("Sample", f"{facts['sample']} ({facts['material']})"),
        _row("Operator", facts["operator"]),
        _row("Started", local_time(facts["started_utc"])),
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
        ("Extra files, not part of the recording", "extra"),
        ("Database side files (made when the data was read; no run data)", "side_files"),
    ):
        if health[key]:
            items = "".join(f"<li>{escape(p)}</li>" for p in health[key])
            parts.append(f"<p><b>{title}</b></p><ul>{items}</ul>")
    parts.append(findings_html(health["qa"] + (ir["qa"] if ir else []), result_qa))
    return "".join(parts)


def merge_findings(
    recording: list[dict[str, Any]], result: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """The recording's and the result's findings in one list, worst first, each once."""
    seen: set[tuple[str, str]] = set()
    out = []
    for q in [*recording, *(result or [])]:
        key = (str(q["code"]), str(q["message"]))
        if key not in seen:
            seen.add(key)
            out.append(q)
    return sorted(out, key=lambda q: -_SEVERITY_ORDER.get(str(q["severity"]), 0))


def findings_html(recording: list[dict[str, Any]], result: list[dict[str, Any]] | None) -> str:
    """The Findings section: the sentence first, the code small after it.

    ``result`` is None before the run is processed: the list then holds only what
    reading the recording found, and says so.
    """
    findings = merge_findings(recording, result)
    head = "<p><a name='findings'></a><b>Findings</b></p>"
    if not findings:
        if result is None:
            return head + "<p>None in the recording. Processing checks more.</p>"
        return head + "<p>None.</p>"
    items = []
    for q in findings:
        severity = str(q["severity"])
        colour = colours.state(_SEVERITY_STATES.get(severity, "quiet"))
        items.append(
            f"<li><span style='color:{colour}'><b>{escape(severity.capitalize())}.</b></span> "
            f"{escape(str(q['message']))} <small><a href='{links.finding(str(q['code']))}'>"
            f"<code>{escape(str(q['code']))}</code></a></small></li>"
        )
    note = "" if result is not None else "<p>From the recording; processing checks more.</p>"
    return head + note + "<ul>" + "".join(items) + "</ul>"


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
        self.text.setToolTip("A finding's code links to what it means and what to do")
        self.text.anchorClicked.connect(self._link)
        self.text.highlighted.connect(self._hover)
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
        result_qa: list[dict[str, Any]] | None = None,
    ) -> None:
        """Show a run, with the accepted result's findings when there is one."""
        self.banner.setText(banner or "")
        self.banner.setVisible(bool(banner))
        self.text.setHtml(facts_html(facts, health, ir, result_qa))
        self.add_button.setEnabled(health["sealed"])

    def _hover(self, url: QUrl) -> None:
        """The pointer rests on a fact's name: say what it means."""
        text = url.toString()
        if text.startswith("term:"):
            QToolTip.showText(QCursor.pos(), TERMS.get(text.removeprefix("term:"), ""), self)
        else:
            QToolTip.hideText()

    def _link(self, url: QUrl) -> None:
        """A finding's code was clicked: open its page in the browser."""
        if url.scheme() in ("http", "https"):
            links.open_link(url.toString())

    def show_findings(self) -> None:
        """Scroll to the findings."""
        self.text.scrollToAnchor("findings")

    def clear(self) -> None:
        """Show nothing."""
        self.banner.hide()
        self.text.clear()
        self.add_button.setEnabled(False)
