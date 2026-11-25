"""What a problem report needs: the version, Python, the platform and the optional
features installed. ``capa-analyze doctor`` prints it; the desktop app copies it
from Help.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

from capa_analyze import __version__
from capa_analyze.app import capabilities


def report(log_file: Path | None = None) -> dict[str, Any]:
    """The environment and the optional features, as plain data.

    Args:
        log_file: The desktop app's log file, when there is one.
    """
    out: dict[str, Any] = {
        "capa_analyze": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "capabilities": [
            {
                "name": c.name,
                "purpose": c.purpose,
                "available": c.available,
                "remedy": None if c.available else c.remedy,
            }
            for c in capabilities.detect()
        ],
    }
    if log_file is not None:
        out["log_file"] = str(log_file)
    return out


def report_text(found: dict[str, Any]) -> str:
    """The report as lines for people."""
    lines = [
        f"capa-analyze {found['capa_analyze']}",
        f"Python       {found['python']} ({found['executable']})",
        f"Platform     {found['platform']}",
    ]
    if found.get("log_file"):
        lines.append(f"Log file     {found['log_file']}")
    lines.append("Optional features:")
    for c in found["capabilities"]:
        state = "installed" if c["available"] else "not installed"
        lines.append(f"  {c['name']:<8} {state:<14} {c['purpose']}")
        if not c["available"]:
            lines.append(f"           {c['remedy']}")
    return "\n".join(lines)


__all__ = ["report", "report_text"]
