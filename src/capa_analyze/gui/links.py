"""Web pages the app links to: the user guide, the findings, the issue tracker.

The addresses come from the package's own metadata (``[project.urls]`` in
``pyproject.toml``), so they are kept in one place.
"""

from __future__ import annotations

from importlib import metadata

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices

_DOCS = "https://analyze.graysonbellamy.dev/"
_ISSUES = "https://github.com/GraysonBellamy/capa-analyze/issues"


def _project_url(name: str, default: str) -> str:
    try:
        entries = metadata.metadata("capa-analyze").get_all("Project-URL") or []
    except metadata.PackageNotFoundError:
        return default
    for entry in entries:
        label, _, url = str(entry).partition(",")
        if label.strip().lower() == name.lower() and url.strip():
            return url.strip()
    return default


def docs(page: str = "") -> str:
    """A page of the documentation site (``page`` relative to its root)."""
    root = _project_url("Documentation", _DOCS)
    return root.rstrip("/") + "/" + page.lstrip("/")


def user_guide() -> str:
    """The guide to using CAPA Analyzer."""
    return docs("using/")


def first_run() -> str:
    """The page that walks through a first run, from opening it to exporting."""
    return docs("using/first-run/")


def finding(code: str | None = None) -> str:
    """What the findings mean; ``code`` jumps to one finding."""
    page = docs("reference/qa-codes/")
    return page if code is None else f"{page}#{code.lower()}"


def nomenclature() -> str:
    """Standardized names and drawings for the physical rig parts and cavity surfaces."""
    return docs("reference/instrument-nomenclature/")


def issues() -> str:
    """Where to report a problem."""
    return _project_url("Issues", _ISSUES)


def open_link(url: str) -> bool:
    """Open a web page in the browser; False when none could be opened."""
    return QDesktopServices.openUrl(QUrl(url))


__all__ = ["docs", "finding", "first_run", "issues", "nomenclature", "open_link", "user_guide"]
