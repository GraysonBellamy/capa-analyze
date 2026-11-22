"""Reports shared by the command line, the GUI and the API.

``inspect_run`` gathers run facts, channels, windows, cameras, health and
capabilities into plain data. ``verify_run`` checks the seal. Both return
dictionaries ready for JSON.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.app import capabilities
from capa_analyze.app.settings import Settings, user_name
from capa_analyze.bundle import Run, RunHealth
from capa_analyze.bundle.addenda import (
    AddendumRecord,
    Measurement,
    NewFile,
    Observation,
    write_addendum,
)
from capa_analyze.bundle.integrity import read_seal
from capa_analyze.core.errors import CapaAnalyzeError, IrFormatError
from capa_analyze.core.time import NS_PER_S
from capa_analyze.core.windows import Window, WindowSet
from capa_analyze.ir.pack import PackedFile
from capa_analyze.methods.mass.despike import spike_mask
from capa_analyze.methods.stats.intervals import intervals_above
from capa_analyze.pipeline.provenance import install_facts
from capa_analyze.pipeline.sources import open_ir, packed_copy


def _s(t_ns: int | None) -> float | None:
    return None if t_ns is None else round(t_ns / NS_PER_S, 3)


def run_facts(run: Run) -> dict[str, Any]:
    """Who, what and when of a run."""
    m = run.manifest
    sample = m.sample
    return {
        "run_id": run.run_id,
        "bundle": str(run.path),
        "schema_version": m.bundle_schema_version,
        "seal_digest": run.identity.seal_digest,
        "sample": sample.id if sample else None,
        "material": sample.material if sample else None,
        "operator": (m.operator.display_name or m.operator.id) if m.operator else None,
        "procedure": m.procedure.id if m.procedure else None,
        "started_utc": m.started_utc.isoformat(),
        "ended_utc": m.ended_utc.isoformat() if m.ended_utc else None,
        "duration_s": _s(run.duration_ns),
        "run_status": m.run_status,
        "bundle_status": m.bundle_status,
        "exit_reason": m.exit_reason,
        "tags": list(m.tags),
        "addenda": addenda_report(run),
    }


_MEASURE = re.compile(
    r"^\s*(?P<name>[^=]+?)\s*=\s*(?P<value>[-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)"
    r"\s*(?:(?:±|\+/-|\+-)\s*(?P<unc>[0-9.]+(?:[eE][-+]?[0-9]+)?))?\s+(?P<unit>\S.*?)\s*$"
)
_OBSERVE = re.compile(r"^\s*(?P<t>[-+]?[0-9.]+)\s*s\s*:\s*(?P<text>.+)$")


def parse_measurement(text: str, note: str | None = None) -> Measurement:
    """A measurement from ``"name=value unit"`` or ``"name=value±sigma unit"``.

    Raises:
        ValueError: The text does not have that form.
    """
    match = _MEASURE.match(text)
    if match is None:
        raise ValueError(
            f"{text!r} is not a measurement; write it as NAME=VALUE UNIT, "
            'for example "residue mass=4.1234 g"'
        )
    unc = match["unc"]
    return Measurement(
        name=match["name"].strip(),
        value=float(match["value"]),
        unit=match["unit"],
        uncertainty=float(unc) if unc else None,
        note=note,
    )


def parse_observation(text: str) -> Observation:
    """An observation from ``"text"`` or ``"312 s: text"`` (with a run time)."""
    match = _OBSERVE.match(text)
    if match is None:
        return Observation(text=text.strip())
    return Observation(text=match["text"].strip(), run_time_s=float(match["t"]))


def addenda_report(run: Run) -> list[dict[str, Any]]:
    """Additions made after the run, as plain data."""
    out = []
    for record in run.addenda:
        a = record.addendum
        out.append(
            {
                "id": record.id,
                "valid": record.valid,
                "error": record.error,
                "created_utc": a.created_utc.isoformat() if a else None,
                "author": a.author if a else None,
                "reason": a.reason if a else None,
                "files": [
                    {"path": f.path, "kind": f.kind, "note": f.note, "origin": f.origin}
                    for f in (a.files if a else ())
                ],
                "measurements": [
                    m.model_dump() | {"text": m.describe()} for m in (a.measurements if a else ())
                ],
                "observations": [o.model_dump() for o in (a.observations if a else ())],
            }
        )
    return out


def adoptable_files(run: Run) -> list[str]:
    """Files in the bundle that no seal covers and that an addition can adopt."""
    return list(run.health().seal.extra)


def add_to_bundle(
    run: Run,
    *,
    reason: str = "",
    author: str | None = None,
    files: Sequence[NewFile] = (),
    adopt: Sequence[str] = (),
    measurements: Sequence[Measurement] = (),
    observations: Sequence[Observation] = (),
) -> AddendumRecord:
    """Add files, measurements and observations to a sealed bundle after the run.

    The recording's seal and files are not touched; the addition gets its own
    sealed folder under ``addenda/``.

    Raises:
        BundleError: The bundle is not sealed, nothing is given, or a file
            cannot be added.
    """
    covered = {p for r in run.addenda if r.valid for p in r.seal}
    return write_addendum(
        run.path,
        run_id=run.run_id,
        seal_digest=run.identity.seal_digest,
        recording_seal=read_seal(run.path),
        covered=covered,
        author=author or user_name(),
        reason=reason,
        add=files,
        adopt=adopt,
        measurements=measurements,
        observations=observations,
        tool=install_facts(),
    )


def health_report(health: RunHealth) -> dict[str, Any]:
    """A bundle's health as plain data."""
    return {
        "state": health.state,
        "sealed": health.sealed,
        "can_process": health.can_process,
        "banner": health.banner,
        "missing": list(health.seal.missing),
        "extra": list(health.seal.extra),
        "side_files": list(health.seal.side_files),
        "replaced": health.seal.replaced,
        "qa": [q.to_dict() for q in health.qa],
    }


def _camera(run: Run, name: str, cache_dir: Path | None, frames: bool) -> dict[str, Any]:
    cam = run.camera(name)
    packed = None
    if cam.kind == "ir" and cam.recorded and not cam.container_exists:
        packed = packed_copy(run, name)
    out: dict[str, Any] = {
        "name": cam.name,
        "kind": cam.kind,
        "recorded": cam.recorded,
        "file": cam.container_rel,
        "file_present": cam.container_exists,
        "packed_file": None if packed is None else _in_bundle(run, packed),
        "clock_rows": cam.frame_count,
    }
    if cam.kind != "ir" or not frames or not (cam.container_exists or packed):
        return out
    try:
        with open_ir(run, name, cache_dir) as src:
            idx = src.index
            header = src.header
            out["ir"] = {
                "physical_frames": idx.n_physical,
                "timed_frames": idx.n_timed,
                "frames_without_clock": idx.untimed.tolist()[:20],
                "shape": list(src.shape),
                "clock_gaps": [
                    {
                        "after_frame": g.before_frame,
                        "start_s": _s(g.start_ns),
                        "duration_s": _s(g.duration_ns),
                        "label": g.label,
                    }
                    for g in idx.gaps()
                ],
                "capabilities": sorted(src.capabilities),
                "profile_qualified": "factory_constants" in src.capabilities,
                "camera": None
                if header is None
                else {
                    "model": header.model,
                    "serial": header.serial,
                    "lens": header.lens,
                    "range_c": [
                        round(header.range_min_k - 273.15),
                        round(header.range_max_k - 273.15),
                    ],
                },
                "qa": [q.to_dict() for q in src.qa],
            }
    except (CapaAnalyzeError, OSError) as exc:
        out["ir_error"] = str(exc)
    return out


def _in_bundle(run: Run, path: Path) -> str:
    """``path`` relative to the bundle (as ``/``-separated text) when it is inside it."""
    try:
        return path.relative_to(run.path).as_posix()
    except ValueError:
        return str(path)


def inspect_run(
    path: str | Path, *, frames: bool = True, cache_dir: Path | None = None
) -> dict[str, Any]:
    """Everything ``capa-analyze inspect`` shows, as plain data.

    Args:
        path: Bundle folder.
        frames: Also index the IR frames (header walk, cached).
        cache_dir: Frame-index cache; by default the user's cache folder.
    """
    run = Run.open(path)
    cache = cache_dir or Settings().cache_dir / "ir-index"
    health = run.health()
    report: dict[str, Any] = {"facts": run_facts(run)}
    try:
        report["channels"] = [
            {
                "name": c.name,
                "unit": c.unit,
                "rows": c.rows,
                "rate_hz": None if c.rate_hz is None else round(c.rate_hz, 3),
                "first_s": _s(c.first_ns),
                "last_s": _s(c.last_ns),
                "statuses": list(c.statuses),
            }
            for c in run.channels
        ]
    except CapaAnalyzeError as exc:
        report["channels_error"] = str(exc)
    try:
        report["windows"] = [
            {
                "name": w.name,
                "instance": w.instance,
                "start_s": _s(w.start_ns),
                "end_s": _s(w.end_ns),
                "duration_s": _s(w.duration_ns),
            }
            for w in run.windows
        ]
    except CapaAnalyzeError as exc:
        report["windows_error"] = str(exc)
    report["cameras"] = [_camera(run, c.name, cache, frames) for c in run.cameras]
    report["health"] = health_report(health)
    report["capabilities"] = {
        "install": [{"name": c.name, "available": c.available} for c in capabilities.detect()],
        "run": {c["name"]: c["ir"]["capabilities"] for c in report["cameras"] if "ir" in c},
    }
    return report


CONTACT_THRESHOLD_V = 0.01
"""Contact switch level taken as closed; the production value (capa-tools
``TestBoundaryConfig.contact_threshold``)."""


def contact_closures(run: Run) -> WindowSet:
    """Periods the contact switch was closed, for display.

    The exposure window (the longest closure with its buffers) is found by the
    exposure stage; this only shows where the switch read closed.
    """
    contact = run.role("contact")
    spans = intervals_above(contact.t_ns, contact.values, CONTACT_THRESHOLD_V)
    return WindowSet(
        Window("contact closed", a, b, "contact_switch", k) for k, (a, b) in enumerate(spans)
    )


def mass_record(run: Run) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]]:
    """The raw mass record and which samples are balance spikes.

    Spikes follow the production despike rule (``methods.mass.despike``). They
    are hidden on screen by default; the values themselves are not changed.

    Returns:
        ``(t_ns, grams, spike)``.
    """
    series = run.role("mass")
    return series.t_ns, series.values, spike_mask(series.values)


def verify_run(
    path: str | Path,
    *,
    full: bool = False,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Check a bundle against its seal, as plain data.

    ``ok`` is True when the bundle is sealed, every checked file matches and
    nothing is missing. Extra files are reported but do not make it fail.
    """
    run = Run.open(path)
    report = run.verify(full=full, progress=progress)
    failed = list(report.failed)
    through_packed: dict[str, bool] = {}
    if full and report.replaced:
        seal = read_seal(run.path) or {}
        for original, packed in report.replaced.items():
            file = Path(packed) if Path(packed).is_absolute() else run.path / packed

            def advance(done: int, total: int, name: str = original) -> None:
                if progress is not None:
                    progress(done, total, f"{name} (through its packed copy)")

            try:
                with PackedFile(file) as pf:
                    digest, _ = pf.restore(None, advance)
                good = digest == seal.get(original)
            except (IrFormatError, OSError):
                good = False
            through_packed[original] = good
            if not good:
                failed.append(original)
    return {
        "run_id": run.run_id,
        "bundle": str(run.path),
        "mode": "full" if full else "quick",
        "sealed": report.sealed,
        "ok": report.ok and all(through_packed.values()),
        "listed": report.listed,
        "checked": len(report.checked) + len(through_packed),
        "failed": failed,
        "replaced_checked": through_packed,
        "missing": list(report.missing),
        "extra": list(report.extra),
        "side_files": list(report.side_files),
        "addenda_files": report.addenda_listed,
        "replaced": report.replaced,
        "not_checked": list(report.not_checked),
    }
