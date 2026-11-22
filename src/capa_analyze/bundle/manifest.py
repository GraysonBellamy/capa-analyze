"""Typed view of ``manifest.json``.

Every model allows fields it does not name (``extra="allow"``), so a manifest
written by a newer capa still reads. Fields that capa added over time have
defaults. The models are read-only; this package never writes a manifest.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class OperatorBlock(_Open):
    """Who ran the test."""

    id: str
    display_name: str | None = None


class SampleBlock(_Open):
    """The specimen as typed at the rig. Registry values come later."""

    id: str
    material: str | None = None
    thickness_mm: float | None = None
    mass_g: float | None = None
    notes: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class DomainProfileBlock(_Open):
    """Which domain profile the run used; its file is ``profiles/<last part of id>.toml``."""

    id: str


class ProcedureBlock(_Open):
    """Which procedure ran."""

    id: str
    version: str | None = None


class DataShapeEntry(_Open):
    """One tabular file named by the manifest."""

    path: str
    layout: str | None = None
    adapter: str | None = None


class DataShape(_Open):
    """The tabular files of the bundle."""

    channel_samples: DataShapeEntry | None = None
    device_records: tuple[DataShapeEntry, ...] = ()


class IntegrityBlock(_Open):
    """The verdict capa wrote when it sealed the bundle."""

    status: str = "unknown"
    manifest_sha256_path: str = "manifest.sha256"
    algorithm: str = "sha256"


class CameraEntry(_Open):
    """One camera: its files and whether it recorded."""

    name: str
    adapter: str | None = None
    kind: str
    model: str | None = None
    serial: str | None = None
    output_path: str
    output_path_external: str | None = None
    frames_path: str | None = None
    meta_path: str | None = None
    frame_count: int = 0
    started_mono_ns_offset: int = 0
    healthy: bool = True
    error: str | None = None
    recorded: bool = True
    suppressed_reason: str | None = None


class RecordingBlock(_Open):
    """What the recording plan said to record."""

    recorded_channels: tuple[str, ...] = ()
    recorded_cameras: tuple[str, ...] = ()


class Manifest(_Open):
    """``manifest.json`` of a schema version 2 bundle.

    ``run_status`` and ``bundle_status`` are kept as text so that a value added
    by a later capa is reported rather than rejected.
    """

    run_id: str
    bundle_schema_version: int
    started_utc: datetime
    ended_utc: datetime | None = None
    started_mono_ns_anchor: int | None = None
    run_status: str = "running"
    bundle_status: str = "open"
    exit_reason: str | None = None
    operator: OperatorBlock | None = None
    sample: SampleBlock | None = None
    procedure: ProcedureBlock | None = None
    domain_profile: DomainProfileBlock | None = None
    tags: tuple[str, ...] = ()
    data_shape: DataShape = Field(default_factory=DataShape)
    integrity: IntegrityBlock = Field(default_factory=IntegrityBlock)
    cameras: tuple[CameraEntry, ...] = ()
    recording: RecordingBlock | None = None
