"""QA items: what a step noticed that a person should know.

Codes are stable and documented in ``docs/reference/qa-codes.md``. A code is
never reused for a different meaning.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum, StrEnum


class Severity(IntEnum):
    """How much a QA item matters. Larger is worse."""

    INFO = 0
    WARNING = 1
    ERROR = 2

    @property
    def label(self) -> str:
        """Lower-case name for files and screens."""
        return self.name.lower()


RETIRED_CODES = ("SEGMENTATION_CAL_DIFFERS", "OXYGEN_UNKNOWN", "ATTACHED_FRACTION_LOW")
"""Codes of earlier versions, never used again (the masks they spoke of were
removed). Results made before still carry them as text."""


class QaCode(StrEnum):
    """QA codes used by this version."""

    BUNDLE_NOT_SEALED = "BUNDLE_NOT_SEALED"
    BUNDLE_HASH_MISMATCH = "BUNDLE_HASH_MISMATCH"
    BUNDLE_FILE_MISSING = "BUNDLE_FILE_MISSING"
    BUNDLE_EXTRA_FILES = "BUNDLE_EXTRA_FILES"
    BUNDLE_IR_PACKED = "BUNDLE_IR_PACKED"
    BUNDLE_SQLITE_SIDE_FILES = "BUNDLE_SQLITE_SIDE_FILES"
    BUNDLE_ADDENDUM_INVALID = "BUNDLE_ADDENDUM_INVALID"
    RUN_ABORTED = "RUN_ABORTED"
    EVENT_CLOCK_MISMATCH = "EVENT_CLOCK_MISMATCH"
    WINDOW_UNMATCHED = "WINDOW_UNMATCHED"
    CAMERA_NOT_RECORDED = "CAMERA_NOT_RECORDED"
    IR_FRAMES_WITHOUT_CLOCK = "IR_FRAMES_WITHOUT_CLOCK"
    IR_CLOCK_ROWS_WITHOUT_FRAME = "IR_CLOCK_ROWS_WITHOUT_FRAME"
    IR_CLOCK_GAPS = "IR_CLOCK_GAPS"
    IR_COUNTER_MISMATCH = "IR_COUNTER_MISMATCH"
    IR_TRUNCATED_RECORD = "IR_TRUNCATED_RECORD"
    IR_PROFILE_UNQUALIFIED = "IR_PROFILE_UNQUALIFIED"
    ROI_MANUAL = "ROI_MANUAL"
    CONTACT_SWITCH_DEAD = "CONTACT_SWITCH_DEAD"
    EXPOSURE_SOURCES_DISAGREE = "EXPOSURE_SOURCES_DISAGREE"
    EXPOSURE_MANUAL = "EXPOSURE_MANUAL"
    OPERATOR_ACK_DELAY = "OPERATOR_ACK_DELAY"
    MASS_GLITCHES_DROPPED = "MASS_GLITCHES_DROPPED"
    TARE_FALLBACK_USED = "TARE_FALLBACK_USED"
    HEATER_STEP_FORCE = "HEATER_STEP_FORCE"
    DRY_MASS_SOURCE = "DRY_MASS_SOURCE"
    DIAMETER_SOURCE = "DIAMETER_SOURCE"
    SPECIMEN_BUNDLE_DIFFERS = "SPECIMEN_BUNDLE_DIFFERS"
    MASS_FIT_DIAGNOSTICS = "MASS_FIT_DIAGNOSTICS"
    MASS_CLOSURE = "MASS_CLOSURE"
    MLR_NEGATIVE_AT_EDGE = "MLR_NEGATIVE_AT_EDGE"
    TC_TIMING_MODE_UNKNOWN = "TC_TIMING_MODE_UNKNOWN"
    IR_CAL_RANGE_MISMATCH = "IR_CAL_RANGE_MISMATCH"
    IR_TEMPERATURE_SKIPPED = "IR_TEMPERATURE_SKIPPED"
    IR_SATURATED_PIXELS = "IR_SATURATED_PIXELS"
    ROI_DETECTED = "ROI_DETECTED"
    ROI_DEGENERATE = "ROI_DEGENERATE"
    REGION_EMPTY = "REGION_EMPTY"
    FILTER_STEP_SKIPPED = "FILTER_STEP_SKIPPED"
    ATMOSPHERE_FALLBACK = "ATMOSPHERE_FALLBACK"
    EPS_OUTSIDE_LOOKUP = "EPS_OUTSIDE_LOOKUP"
    BACKGROUND_UNMEASURED = "BACKGROUND_UNMEASURED"
    BACKGROUND_FALLBACK_FRAMES = "BACKGROUND_FALLBACK_FRAMES"
    BACKGROUND_RECEIVER_DIFFERS = "BACKGROUND_RECEIVER_DIFFERS"
    CAMERA_BANDS_REFUSED = "CAMERA_BANDS_REFUSED"
    CAVITY_SKIPPED = "CAVITY_SKIPPED"
    CAVITY_THICKNESS_MISSING = "CAVITY_THICKNESS_MISSING"
    CAVITY_HOLDER_EDGE = "CAVITY_HOLDER_EDGE"
    CAVITY_EMISSIVITY_RANGE = "CAVITY_EMISSIVITY_RANGE"
    CAVITY_UNDERSIDE_GAP = "CAVITY_UNDERSIDE_GAP"
    CAVITY_FIT_UNFINISHED = "CAVITY_FIT_UNFINISHED"
    CAVITY_OPENING_LOOSE = "CAVITY_OPENING_LOOSE"
    CAVITY_WALL_STEEP = "CAVITY_WALL_STEEP"
    CAVITY_SLANT = "CAVITY_SLANT"
    CAVITY_RESIDUAL = "CAVITY_RESIDUAL"
    CAVITY_CHECK_NOT_JUDGED = "CAVITY_CHECK_NOT_JUDGED"
    GROUP_ONE_RUN = "GROUP_ONE_RUN"
    GROUP_TRUNCATED = "GROUP_TRUNCATED"
    GROUP_MEMBER_QA = "GROUP_MEMBER_QA"
    GROUP_RUN_EXCLUDED = "GROUP_RUN_EXCLUDED"


@dataclass(frozen=True, slots=True)
class QaItem:
    """One finding.

    Attributes:
        code: Stable code, usually a :class:`QaCode`.
        severity: How much it matters.
        message: Plain words for people, naming the remedy where there is one.
        value: The measured value, when there is one.
        limit: The limit it was checked against, when there is one.
        stage: The step that raised it, such as ``"bundle"`` or ``"ir"``.
    """

    code: str
    severity: Severity
    message: str
    value: float | int | str | None = None
    limit: float | int | str | None = None
    stage: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Plain form for JSON files."""
        return {
            "code": str(self.code),
            "severity": self.severity.label,
            "message": self.message,
            "value": self.value,
            "limit": self.limit,
            "stage": self.stage,
        }


def worst(items: Iterable[QaItem]) -> Severity | None:
    """The highest severity among ``items``, or None when there are none."""
    severities = [i.severity for i in items]
    return max(severities) if severities else None
