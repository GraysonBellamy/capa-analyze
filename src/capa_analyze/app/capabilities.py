"""What this install can do.

Optional features come from optional dependencies. The GUI and the command
line ask this module before offering a feature, and a missing one stops with a
message that names the remedy. Nothing is silently swapped for a lesser method.

Each row matches one extra in ``pyproject.toml``. Add a row with each new extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec

from capa_analyze.core.errors import MissingCapabilityError
from capa_analyze.core.install import extra_remedy


@dataclass(frozen=True)
class Capability:
    """One optional feature and whether this install has it.

    Attributes:
        name: Short identifier, also the name of the extra that provides it.
        purpose: What the feature is for, in plain words.
        modules: Import names that must all be present.
        available: True when every module in ``modules`` can be found.
        remedy: What to run to make the feature available.
    """

    name: str
    purpose: str
    modules: tuple[str, ...]
    available: bool
    remedy: str


_KNOWN: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("gui", "desktop application and the visible video", ("PySide6", "pyqtgraph", "av")),
    ("excel", "Excel export and the lab workbook importer", ("fastexcel", "openpyxl")),
    ("plots", "publication figures and reports", ("matplotlib",)),
    ("jpegls", "reading Atlas-compressed IR files (counts only until qualified)", ("imagecodecs",)),
)


def _has_module(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def detect() -> tuple[Capability, ...]:
    """Return every known capability with its current availability."""
    return tuple(
        Capability(
            name=name,
            purpose=purpose,
            modules=modules,
            available=all(_has_module(m) for m in modules),
            remedy=extra_remedy(name),
        )
        for name, purpose, modules in _KNOWN
    )


def has(name: str) -> bool:
    """True when this install has the named capability.

    Raises:
        KeyError: The name is not a known capability.
    """
    for capability in detect():
        if capability.name == name:
            return capability.available
    raise KeyError(name)


def remedy(name: str) -> str:
    """How to add the named capability to this install, in one sentence."""
    return extra_remedy(name)


def require(name: str) -> Capability:
    """Return the named capability, or raise if this install lacks it.

    Args:
        name: Capability name as listed by :func:`detect`.

    Raises:
        KeyError: The name is not a known capability.
        MissingCapabilityError: The capability is known but not installed.
    """
    for capability in detect():
        if capability.name == name:
            if not capability.available:
                raise MissingCapabilityError(capability.name, capability.remedy)
            return capability
    raise KeyError(name)
