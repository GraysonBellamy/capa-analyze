"""The recording profile the direct reader is qualified for.

The direct read was checked against the FLIR SDK for one profile:
the UMD CAPA's FLIR E40 s/n 49033158 with the FOL18 lens, 320×240, the 0 to
650 °C range block, Atlas 2.19.0, compression off. A file outside it still
opens, as raw counts only, with ``IR_PROFILE_UNQUALIFIED`` naming each
difference. It gets factory constants and temperatures only after its own
check against the SDK.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.ir.fff import CameraHeader

STAGE = "ir"
_RANGE_TOLERANCE_K = 0.01


@dataclass(frozen=True, slots=True)
class RecordingProfile:
    """One qualified combination of camera, lens, range and recorder."""

    model: str
    serial: str
    lens: str
    width: int
    height: int
    range_min_k: float
    range_max_k: float
    creator: str
    record_version: int
    raw_subtype: int
    atlas_version: str
    compression: bool


QUALIFIED = RecordingProfile(
    model="FLIR E40",
    serial="49033158",
    lens="FOL18",
    width=320,
    height=240,
    range_min_k=273.15,
    range_max_k=923.15,
    creator="UVC_ATLAS",
    record_version=101,
    raw_subtype=2,
    atlas_version="2.19.0",
    compression=False,
)


@dataclass(frozen=True, slots=True)
class Observed:
    """What a file and its sidecar say about how it was recorded."""

    header: CameraHeader | None
    width: int
    height: int
    creator: str
    record_version: int
    raw_subtype: int
    sidecar: Mapping[str, Any] | None


def _celsius(kelvin: float) -> int:
    return round(kelvin - 273.15)


def differences(observed: Observed, profile: RecordingProfile = QUALIFIED) -> list[str]:
    """Each way the recording differs from the profile, in plain words."""
    out = []
    h = observed.header
    if h is None:
        out.append("the file has no camera-info block")
    else:
        for label, got, want in (
            ("camera model", h.model, profile.model),
            ("camera serial", h.serial, profile.serial),
            ("lens", h.lens, profile.lens),
        ):
            if got != want:
                out.append(f"{label} is {got!r}, qualified is {want!r}")
        if (
            abs(h.range_min_k - profile.range_min_k) > _RANGE_TOLERANCE_K
            or abs(h.range_max_k - profile.range_max_k) > _RANGE_TOLERANCE_K
        ):
            out.append(
                f"range block is {_celsius(h.range_min_k)} to {_celsius(h.range_max_k)} °C, "
                f"qualified is {_celsius(profile.range_min_k)} to "
                f"{_celsius(profile.range_max_k)} °C"
            )
    if (observed.width, observed.height) != (profile.width, profile.height):
        out.append(
            f"frame size is {observed.width}×{observed.height}, "
            f"qualified is {profile.width}×{profile.height}"
        )
    for label, got_v, want_v in (
        ("recorder", observed.creator, profile.creator),
        ("record format version", observed.record_version, profile.record_version),
        ("raw-frame subtype", observed.raw_subtype, profile.raw_subtype),
    ):
        if got_v != want_v:
            out.append(f"{label} is {got_v!r}, qualified is {want_v!r}")
    sidecar = observed.sidecar
    if sidecar is None:
        out.append(
            "the camera sidecar is missing, so the Atlas version and compression are unknown"
        )
    else:
        atlas = sidecar.get("atlas_version")
        if atlas != profile.atlas_version:
            out.append(f"Atlas version is {atlas!r}, qualified is {profile.atlas_version!r}")
        compression = sidecar.get("compression")
        if compression is not profile.compression:
            out.append(f"compression is {compression!r}, qualified is {profile.compression!r}")
    return out


def probe(observed: Observed, camera: str = "camera") -> tuple[frozenset[str], tuple[QaItem, ...]]:
    """Capabilities of a file and the QA item when it is outside the profile.

    Returns:
        ``{"counts", "factory_constants"}`` for a qualified file, ``{"counts"}``
        otherwise, and the QA items.
    """
    diffs = differences(observed)
    if not diffs:
        return frozenset({"counts", "factory_constants"}), ()
    item = QaItem(
        QaCode.IR_PROFILE_UNQUALIFIED,
        Severity.WARNING,
        f"{camera}: this recording is outside the qualified profile ({'; '.join(diffs)}). It "
        "opens as raw counts only until it has been checked against the FLIR SDK.",
        value=len(diffs),
        stage=STAGE,
    )
    return frozenset({"counts"}), (item,)
