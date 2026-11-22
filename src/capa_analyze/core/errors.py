"""Errors raised on purpose by capa-analyze.

Every message is written for the person at the keyboard: it says what is wrong
and what to do about it.
"""

from __future__ import annotations


class CapaAnalyzeError(Exception):
    """Base class for every error this package raises deliberately."""


class MissingCapabilityError(CapaAnalyzeError):
    """An optional feature was requested but is not available in this install.

    Attributes:
        capability: Name of the capability, as listed by ``capa-analyze doctor``.
        remedy: What the user can do to make it available.
    """

    def __init__(self, capability: str, remedy: str) -> None:
        super().__init__(f"{capability} is not available. {remedy}")
        self.capability = capability
        self.remedy = remedy


class UnitMismatchError(CapaAnalyzeError, ValueError):
    """Two quantities with different units were combined."""


class BundleError(CapaAnalyzeError):
    """A bundle cannot be read as asked."""


class BundleSchemaError(BundleError):
    """The bundle's schema version is not one this package reads."""


class BundleFileMissingError(BundleError):
    """A file the bundle should hold is not on disk."""


class IrFormatError(CapaAnalyzeError):
    """An IR file does not have the layout the reader checks for."""


class InstrumentError(CapaAnalyzeError):
    """An instrument registry entry is missing, unreadable or inconsistent."""


class ProjectError(CapaAnalyzeError):
    """A project folder or a file in it cannot be used as asked."""


class ConflictError(ProjectError):
    """Someone else changed a file between reading it and saving over it."""


class JobCancelledError(CapaAnalyzeError):
    """A job stopped because the user cancelled it."""


class SpecimenError(CapaAnalyzeError):
    """The specimen database, or an entry in it, cannot be used as asked."""
