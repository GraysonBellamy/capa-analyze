"""A run bundle, opened read-only.

``Run.open(path)`` reads ``manifest.json`` and nothing else. Channels, events,
windows and the seal are read when first asked for. Reading writes nothing
inside the bundle folder. Additions after the run go into ``addenda/`` through
``bundle.addenda``.

What each bundle state allows:

| State | What happens |
|---|---|
| sealed, completed | everything available |
| sealed, aborted or crashed | opens with a banner and ``RUN_ABORTED`` |
| not sealed | diagnosis only; processing is refused with a pointer to ``capa finalize`` |
| a listed file missing | the other streams stay usable; ``BUNDLE_FILE_MISSING`` |
| IR replaced by a packed copy | reported (``BUNDLE_IR_PACKED``); reading packed files comes later |
| additions after the run | checked against their own seals; files they cover are not extra |
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from capa_analyze.bundle import integrity
from capa_analyze.bundle.adapters import adapter_for
from capa_analyze.bundle.addenda import AddendumRecord, read_addenda
from capa_analyze.bundle.events import method_windows, read_events
from capa_analyze.bundle.layout import CONFIG, EVENTS, MANIFEST, resolve
from capa_analyze.bundle.manifest import Manifest
from capa_analyze.bundle.profile import SpecimenProfile, read_profile, specimen_block
from capa_analyze.bundle.roles import UMD_CAPA, RigProfile
from capa_analyze.bundle.scalars import ChannelInfo, list_channels, read_channel
from capa_analyze.bundle.video import CameraInfo
from capa_analyze.core.errors import BundleError, BundleFileMissingError
from capa_analyze.core.events import EventLog
from capa_analyze.core.identity import RunIdentity
from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.core.series import Series
from capa_analyze.core.time import NS_PER_S, RunClock
from capa_analyze.core.windows import WindowSet

STAGE = "bundle"
_SHOWN = 5

RunKind = Literal[
    "pyrolysis_test",
    "blackbody_calibration",
    "emissivity_slug",
    "heat_flux_tune",
    "heat_flux",
    "free_run",
    "ir_scale_target",
]
"""What a run was."""


def _listing(paths: tuple[str, ...]) -> str:
    shown = ", ".join(paths[:_SHOWN])
    return shown + (f" and {len(paths) - _SHOWN} more" if len(paths) > _SHOWN else "")


@dataclass(frozen=True, slots=True)
class RunHealth:
    """What state the bundle is in and what follows from it.

    Attributes:
        run_status: How the run ended, as recorded.
        bundle_status: How far capa got with finalising, as recorded.
        seal: Missing and extra files (no hashes computed).
        qa: Findings, most severe first.
    """

    run_status: str
    bundle_status: str
    seal: integrity.SealReport
    qa: tuple[QaItem, ...]

    @property
    def sealed(self) -> bool:
        """True when the bundle has its seal file and says it is sealed."""
        return self.seal.sealed and self.bundle_status == "sealed"

    @property
    def can_process(self) -> bool:
        """True when results may be computed from this bundle."""
        return self.sealed

    @property
    def state(self) -> str:
        """Short description, such as ``"sealed, completed"``."""
        seal = "sealed" if self.sealed else f"not sealed ({self.bundle_status})"
        return f"{seal}, {self.run_status}"

    @property
    def banner(self) -> str | None:
        """A line to show above the run when it is not a normal sealed, completed run."""
        if not self.sealed:
            return "This bundle is not sealed. It can be inspected but not processed."
        if self.run_status != "completed":
            return f"This run ended early ({self.run_status}). Check the record before using it."
        return None


class Run:
    """A run bundle, opened read-only.

    Use :meth:`open`; the constructor takes an already-parsed manifest.
    """

    def __init__(
        self, path: Path, manifest: Manifest, raw: dict[str, Any], rig: RigProfile = UMD_CAPA
    ) -> None:
        self.path = path
        self.manifest = manifest
        self.raw_manifest = raw
        self.rig = rig

    @classmethod
    def open(cls, path: str | Path, rig: RigProfile = UMD_CAPA) -> Run:
        """Open a bundle folder. Reads ``manifest.json`` only.

        Raises:
            BundleError: The folder is not a bundle or its manifest cannot be read.
            BundleSchemaError: The schema version is not one this package reads.
        """
        root = Path(path).expanduser().absolute()
        manifest_path = root / MANIFEST
        if not root.exists():
            raise BundleError(f"{root} is not a CAPA run bundle: there is no such folder.")
        if not manifest_path.is_file():
            raise BundleError(f"{root} is not a CAPA run bundle: it has no {MANIFEST}")
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleError(f"{manifest_path} cannot be read: {exc}") from exc
        if not isinstance(raw, dict):
            raise BundleError(f"{manifest_path} does not hold a JSON object")
        return cls(root, adapter_for(raw).manifest(raw), raw, rig)

    def __repr__(self) -> str:
        return f"Run({str(self.path)!r})"

    # Identity and time

    @property
    def run_id(self) -> str:
        """The ``run_id`` from the manifest."""
        return self.manifest.run_id

    @cached_property
    def identity(self) -> RunIdentity:
        """Run identity: ``run_id`` and the digest of the seal file."""
        return RunIdentity(self.run_id, integrity.seal_digest(self.path))

    @cached_property
    def clock(self) -> RunClock:
        """The run clock (origin ``started_utc``)."""
        return RunClock(self.manifest.started_utc)

    @property
    def kind(self) -> RunKind:
        """What the run was, from its tags and procedure.

        ``blackbody_calibration`` (tagged ``blackbody``), ``emissivity_slug``
        (tagged ``emissivity`` or ``slug``), ``ir_scale_target`` (an IR scale
        target, tagged ``ir-scale`` or ``target-<name>``), ``heat_flux_tune``
        (tagged ``tune``, or the ``heat_flux_tune`` procedure), ``heat_flux``
        (tagged ``heat-flux``), ``free_run`` (the ``free_run`` procedure),
        otherwise ``pyrolysis_test``.
        """
        tags = {t.lower() for t in self.manifest.tags}
        procedure = self.manifest.procedure.id if self.manifest.procedure else ""
        if "blackbody" in tags:
            return "blackbody_calibration"
        if tags & {"emissivity", "slug"}:
            return "emissivity_slug"
        if "ir-scale" in tags or any(t.startswith("target-") for t in tags):
            return "ir_scale_target"
        if "tune" in tags or procedure.endswith("heat_flux_tune"):
            return "heat_flux_tune"
        if "heat-flux" in tags:
            return "heat_flux"
        if procedure.endswith("free_run"):
            return "free_run"
        return "pyrolysis_test"

    @property
    def duration_ns(self) -> int | None:
        """``ended_utc - started_utc``, or None when the run has no end time."""
        if self.manifest.ended_utc is None:
            return None
        return self.clock.from_utc(self.manifest.ended_utc)

    # Channels

    @property
    def scalars_path(self) -> Path:
        """The channel samples file named by the manifest.

        Raises:
            BundleError: The manifest names none.
        """
        entry = self.manifest.data_shape.channel_samples
        if entry is None:
            raise BundleError("the manifest names no channel samples file")
        return resolve(self.path, entry.path)

    @cached_property
    def channels(self) -> tuple[ChannelInfo, ...]:
        """Every recorded channel, sorted by name."""
        path = self.scalars_path
        if not path.is_file():
            raise BundleFileMissingError(f"the channel samples file {path.name} is missing")
        return list_channels(path)

    def channel(self, name: str) -> Series:
        """One recorded channel.

        Raises:
            KeyError: The run has no such channel.
        """
        if name not in {c.name for c in self.channels}:
            raise KeyError(f"this run has no channel {name!r}")
        return read_channel(self.scalars_path, name)

    def role_channel(self, role: str) -> str:
        """The channel that fills a role in this run's rig profile."""
        return self.rig.resolve(role, (c.name for c in self.channels))

    def role(self, role: str) -> Series:
        """The channel that fills a role, such as ``"mass"`` or ``"contact"``."""
        return self.channel(self.role_channel(role))

    # Domain profile

    @cached_property
    def domain_profile(self) -> dict[str, Any] | None:
        """The domain profile the run used, as plain data, or None when there is none."""
        block = self.manifest.domain_profile
        if block is None:
            return None
        return read_profile(self.path, block.id)

    @property
    def specimen_profile(self) -> SpecimenProfile | None:
        """The ``[specimen]`` block of the domain profile, or None."""
        return specimen_block(self.domain_profile)

    @cached_property
    def config(self) -> dict[str, Any]:
        """The run's ``config.toml`` as plain data, or an empty dict when there is none.

        Raises:
            BundleError: The file exists but is not valid TOML.
        """
        path = self.path / CONFIG
        if not path.is_file():
            return {}
        try:
            return tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise BundleError(f"{CONFIG} cannot be read: {exc}") from exc

    @property
    def thermocouple_timing_mode(self) -> str | None:
        """Timing mode of the NI thermocouple channels: ``high-resolution``,
        ``high-speed``, or None when the configuration does not say or mixes them."""
        modes = set()
        for device in self.config.get("hardware", {}).get("devices", []):
            for ch in device.get("params", {}).get("channels", []):
                if ch.get("kind") == "thermocouple":
                    modes.add(ch.get("adc_timing_mode"))
        if modes == {"HIGH_RESOLUTION"}:
            return "high-resolution"
        if modes == {"HIGH_SPEED"}:
            return "high-speed"
        return None

    @property
    def oxygen_fraction(self) -> float | None:
        """Nominal oxygen mole fraction of the purge, or None when not recorded."""
        sample = self.manifest.sample
        value = None if sample is None else sample.extra.get("o2_mole_fraction_nominal")
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    # Events and windows

    @property
    def events_path(self) -> Path:
        """The event log file."""
        return self.path / EVENTS

    @cached_property
    def events(self) -> EventLog:
        """The event log, opened immutable."""
        if not self.events_path.is_file():
            raise BundleFileMissingError(f"the event log {EVENTS} is missing")
        return read_events(self.events_path, self.clock)

    @cached_property
    def windows(self) -> WindowSet:
        """Method windows from the step events."""
        return method_windows(self.events)

    # Cameras

    @cached_property
    def cameras(self) -> tuple[CameraInfo, ...]:
        """Every camera in the manifest."""
        return tuple(CameraInfo.from_entry(self.path, c) for c in self.manifest.cameras)

    def camera(self, name: str) -> CameraInfo:
        """One camera by name.

        Raises:
            KeyError: The manifest has no such camera.
        """
        for cam in self.cameras:
            if cam.name == name:
                return cam
        raise KeyError(f"this run has no camera {name!r}")

    # Seal and health

    def _expected_files(self) -> list[str]:
        shape = self.manifest.data_shape
        paths = [EVENTS]
        if shape.channel_samples is not None:
            paths.append(shape.channel_samples.path)
        paths += [d.path for d in shape.device_records]
        for cam in self.manifest.cameras:
            if not cam.recorded:
                continue
            if not cam.output_path_external:
                paths.append(cam.output_path)
            paths += [p for p in (cam.frames_path, cam.meta_path) if p]
        return paths

    def _camera_containers(self) -> list[str]:
        return [c.output_path for c in self.manifest.cameras if not c.output_path_external]

    @cached_property
    def addenda(self) -> tuple[AddendumRecord, ...]:
        """Additions made after the run, oldest first, each checked for consistency."""
        return read_addenda(
            self.path, self.identity.seal_digest, integrity.read_seal(self.path) or {}
        )

    def _addenda_seal(self) -> tuple[dict[str, str], list[str]]:
        """Entries of the valid addenda seals, and their seal files."""
        entries: dict[str, str] = {}
        bookkeeping = []
        for record in self.addenda:
            if record.valid:
                entries.update(record.seal)
                bookkeeping.append(record.seal_path)
        return entries, bookkeeping

    def health(self) -> RunHealth:
        """Status, seal and file findings. Lists files; hashes nothing."""
        m = self.manifest
        addenda_seal, bookkeeping = self._addenda_seal()
        seal = integrity.compare(
            self.path,
            integrity.read_seal(self.path),
            self._expected_files(),
            addenda_seal,
            bookkeeping,
        )
        qa: list[QaItem] = []
        if not seal.sealed or m.bundle_status != "sealed":
            qa.append(
                QaItem(
                    QaCode.BUNDLE_NOT_SEALED,
                    Severity.ERROR,
                    f"The bundle is not sealed (bundle status: {m.bundle_status}). It may still "
                    "be recording, or the recording stopped before capa finished it. Run "
                    f'"capa finalize {self.path}" on the acquisition PC, then open it again.',
                    value=m.bundle_status,
                    stage=STAGE,
                )
            )
        if m.run_status in ("aborted", "crashed"):
            reason = f" ({m.exit_reason})" if m.exit_reason else ""
            qa.append(
                QaItem(
                    QaCode.RUN_ABORTED,
                    Severity.WARNING,
                    f"The run ended early: {m.run_status}{reason}. It can be inspected; check "
                    "the record covers what you need before using it.",
                    value=m.run_status,
                    stage=STAGE,
                )
            )
        if seal.missing:
            qa.append(
                QaItem(
                    QaCode.BUNDLE_FILE_MISSING,
                    Severity.WARNING,
                    f"{len(seal.missing)} file(s) the bundle should hold are not on disk: "
                    f"{_listing(seal.missing)}. The other streams stay usable.",
                    value=len(seal.missing),
                    stage=STAGE,
                )
            )
        for cam in self.cameras:
            if cam.recorded and cam.external and not cam.container_exists:
                qa.append(
                    QaItem(
                        QaCode.BUNDLE_FILE_MISSING,
                        Severity.WARNING,
                        f"Camera {cam.name} recorded to an external folder and its file is not "
                        f"there: {cam.container}.",
                        stage=STAGE,
                    )
                )
            if not cam.recorded:
                qa.append(
                    QaItem(
                        QaCode.CAMERA_NOT_RECORDED,
                        Severity.INFO,
                        f"Camera {cam.name} was not recorded ({cam.suppressed_reason or 'no reason given'}).",
                        stage=STAGE,
                    )
                )
        if seal.replaced:
            qa.append(
                QaItem(
                    QaCode.BUNDLE_IR_PACKED,
                    Severity.INFO,
                    "The IR file was replaced by a verified packed copy: "
                    + ", ".join(f"{k} -> {v}" for k, v in seal.replaced.items()),
                    stage=STAGE,
                )
            )
        if seal.extra:
            qa.append(
                QaItem(
                    QaCode.BUNDLE_EXTRA_FILES,
                    Severity.INFO,
                    f"{len(seal.extra)} file(s) are present that no seal covers: "
                    f"{_listing(seal.extra)}. To keep them with the run, add them as an "
                    "addition after the run (they are adopted where they are).",
                    value=len(seal.extra),
                    stage=STAGE,
                )
            )
        if seal.side_files:
            sizes = [(self.path / p).stat().st_size for p in seal.side_files if p.endswith("-wal")]
            qa.append(
                QaItem(
                    QaCode.BUNDLE_SQLITE_SIDE_FILES,
                    Severity.WARNING if any(sizes) else Severity.INFO,
                    f"SQLite side files sit beside a sealed database: {_listing(seal.side_files)}. "
                    "A program opened the database without the immutable flag. "
                    + (
                        "A write-ahead log holds data: the database may have been changed."
                        if any(sizes)
                        else "They hold no run data."
                    ),
                    value=len(seal.side_files),
                    stage=STAGE,
                )
            )
        for record in self.addenda:
            if not record.valid:
                qa.append(
                    QaItem(
                        QaCode.BUNDLE_ADDENDUM_INVALID,
                        Severity.ERROR,
                        f"The addition addenda/{record.id} is not valid: {record.error}. Its "
                        "files are reported as extra.",
                        value=record.id,
                        stage=STAGE,
                    )
                )
        if m.integrity.status not in ("ok", "unknown"):
            qa.append(
                QaItem(
                    QaCode.BUNDLE_HASH_MISMATCH,
                    Severity.ERROR,
                    f"capa's own check when sealing found a problem ({m.integrity.status}). "
                    "Run a full verify to see which files.",
                    value=m.integrity.status,
                    stage=STAGE,
                )
            )
        qa += self._event_findings()
        qa.sort(key=lambda q: -q.severity)
        return RunHealth(m.run_status, m.bundle_status, seal, tuple(qa))

    def _event_findings(self) -> list[QaItem]:
        if not self.events_path.is_file():
            return []
        out = []
        log = self.events
        # Events logged while capa connects to the devices, before the run
        # starts, carry run times on another origin. Nothing uses them; their
        # wall times are right. Only a mismatch during the run is reported.
        in_run = [e for e in log.mismatched if log.clock.from_utc(e.t_utc) >= 0]
        if in_run:
            worst = max(abs(log.clock_offset_ns(e)) for e in in_run) / NS_PER_S
            out.append(
                QaItem(
                    QaCode.EVENT_CLOCK_MISMATCH,
                    Severity.WARNING,
                    f"{len(in_run)} event(s) during the run have run and wall times that "
                    f"disagree by up to {worst:.1f} s (first: {in_run[0].kind}).",
                    value=round(worst, 3),
                    limit=log.tolerance_ns / NS_PER_S,
                    stage=STAGE,
                )
            )
        for w in self.windows.incomplete:
            missing = "start" if w.start_ns is None else "end"
            out.append(
                QaItem(
                    QaCode.WINDOW_UNMATCHED,
                    Severity.WARNING,
                    f"Method window {w.name!r} has no recorded {missing}.",
                    value=w.name,
                    stage=STAGE,
                )
            )
        return out

    def verify(
        self,
        full: bool = False,
        progress: integrity.ProgressCallback | None = None,
        cancelled: integrity.CancelCheck | None = None,
    ) -> integrity.SealReport:
        """Check the files against the seal.

        Args:
            full: Hash every file. Quick mode (the default) hashes everything but
                the camera containers, which hold nearly all the bytes.
            progress: Called with bytes done, bytes total and the current file.
            cancelled: Polled while hashing; True stops the check.
        """
        addenda_seal, bookkeeping = self._addenda_seal()
        return integrity.verify(
            self.path,
            integrity.read_seal(self.path),
            skip=() if full else self._camera_containers(),
            expected=self._expected_files(),
            addenda_seal=addenda_seal,
            bookkeeping=bookkeeping,
            progress=progress,
            cancelled=cancelled,
        )
