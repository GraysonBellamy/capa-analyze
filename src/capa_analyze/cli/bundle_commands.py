"""``inspect`` and ``verify``: look at a bundle from the command line."""

from __future__ import annotations

import json
import sys
import textwrap
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from capa_analyze.app.services import (
    add_to_bundle,
    adoptable_files,
    inspect_run,
    parse_measurement,
    parse_observation,
    verify_run,
)
from capa_analyze.bundle import Run
from capa_analyze.bundle.addenda import NewFile
from capa_analyze.cli import common
from capa_analyze.core.errors import CapaAnalyzeError

BundleArg = Annotated[
    Path, typer.Argument(help="The run bundle folder.", exists=False, show_default=False)
]
JsonOpt = Annotated[
    bool, typer.Option("--json", help="Print the report as JSON for scripts.", metavar="")
]


_fail = common.fail


STATUS_NOTES = {
    "settling": "the reading was not yet stable. Usual on the balance, whose mass keeps "
    "changing for most of a test; not an error, and processing does not use it.",
    "overload": "above the instrument's range.",
    "underrange": "below the instrument's range.",
    "hold": "the instrument held its output (during a calibration at the instrument).",
    "calibrating": "the instrument was calibrating.",
}
"""What a channel status means, for the statuses the recorder writes (``ok`` needs none)."""
UNKNOWN_STATUS = "recorded by the instrument; capa-analyze does not interpret it."


def _fmt(value: float | None, unit: str = "s") -> str:
    return "—" if value is None else f"{value:.3f} {unit}"


def inspect(
    bundle: BundleArg,
    as_json: JsonOpt = False,
    frames: Annotated[
        bool,
        typer.Option(
            "--frames/--no-frames",
            help="Index the IR frames (reads every frame header once, then cached).",
            metavar="",
        ),
    ] = True,
) -> None:
    """Show run facts, channels, windows, health and capabilities of a bundle.

    Example:

        capa-analyze inspect D:/runs/2026-10-27_141500_RO-70
    """
    try:
        report = inspect_run(bundle, frames=frames)
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    _print_inspect(report)


def _print_inspect(r: dict[str, Any]) -> None:
    f = r["facts"]
    echo = typer.echo
    echo(f"Run        {f['run_id']}")
    echo(f"Bundle     {f['bundle']}")
    echo(f"Sample     {f['sample']} ({f['material']})")
    echo(f"Operator   {f['operator']}")
    echo(f"Started    {f['started_utc']}  duration {_fmt(f['duration_s'])}")
    echo(f"Status     {r['health']['state']}  (exit: {f['exit_reason']})")
    if r["health"]["banner"]:
        echo(f"           {r['health']['banner']}")
    echo("")
    echo("Channels")
    for c in r.get("channels", []):
        rate = "—" if c["rate_hz"] is None else f"{c['rate_hz']:.2f} Hz"
        echo(
            f"  {c['name']:<26} {c['unit']:<8} {c['rows']:>8} rows  {rate:>9}  "
            f"{', '.join(c['statuses'])}"
        )
    if "channels_error" in r:
        echo("  cannot be read; see Health below")
    seen = sorted({s for c in r.get("channels", []) for s in c["statuses"]} - {"ok"})
    if seen:
        echo("  The last column is the status each instrument put on its readings:")
        for status in seen:
            note = STATUS_NOTES.get(status, UNKNOWN_STATUS)
            echo(
                textwrap.fill(
                    note, 88, initial_indent=f"  {status:<12} ", subsequent_indent=" " * 15
                )
            )
    echo("")
    echo("Method windows (run seconds)")
    for w in r.get("windows", []):
        echo(
            f"  {w['name']:<14} {_fmt(w['start_s']):>12} to {_fmt(w['end_s']):>12}   "
            f"{_fmt(w['duration_s'])}"
        )
    if "windows_error" in r:
        echo("  cannot be read; see Health below")
    echo("")
    echo("Cameras")
    for cam in r["cameras"]:
        if cam["file_present"]:
            state = "present"
        elif cam.get("packed_file"):
            state = f"packed into {cam['packed_file']}"
        else:
            state = "MISSING"
        echo(
            f"  {cam['name']:<14} {cam['kind']:<8} {cam['file']} ({state}), {cam['clock_rows']} clock rows"
        )
        ir = cam.get("ir")
        if ir:
            echo(
                f"    {ir['physical_frames']} frames in the file, {ir['timed_frames']} with a clock "
                f"row; {len(ir['clock_gaps'])} clock gaps"
            )
            for gap in ir["clock_gaps"]:
                echo(
                    f"      after frame {gap['after_frame']} at {gap['start_s']} s: {gap['duration_s']} s, {gap['label']}"
                )
            if ir["camera"]:
                c = ir["camera"]
                echo(
                    f"    {c['model']} s/n {c['serial']}, lens {c['lens']}, range {c['range_c'][0]} to {c['range_c'][1]} °C"
                )
            qualified = "yes" if ir["profile_qualified"] else "no (raw counts only)"
            echo(f"    Qualified recording profile: {qualified}")
        if "ir_error" in cam:
            echo("    the IR file cannot be read; see Health below")
    if f.get("addenda"):
        echo("")
        echo("Added after the run")
        for a in f["addenda"]:
            echo(f"  {a['id']}  by {a['author']}" + (f": {a['reason']}" if a["reason"] else ""))
            if a["error"]:
                echo(f"    NOT VALID: {a['error']}")
            for m in a["measurements"]:
                echo(f"    measurement  {m['text']}")
            for o in a["observations"]:
                at = "" if o["run_time_s"] is None else f"at {o['run_time_s']:g} s: "
                echo(f"    observation  {at}{o['text']}")
            for file in a["files"]:
                echo(f"    {file['kind']:<12} {file['path']} ({file['origin']})")
    echo("")
    echo("Health")
    for line in _findings(r) or ["no findings"]:
        echo(textwrap.fill(line, 88, initial_indent="  ", subsequent_indent="    "))
    echo("")
    echo("Capabilities")
    for c in r["capabilities"]["install"]:
        echo(f"  {c['name']:<10} {'installed' if c['available'] else 'not installed'}")
    for name, caps in r["capabilities"]["run"].items():
        echo(f"  {name:<10} {', '.join(caps)}")


def _findings(r: dict[str, Any]) -> list[str]:
    """Every finding of an inspect report: files that cannot be read, then the checks'."""
    errors = [r[key] for key in ("channels_error", "windows_error") if key in r]
    errors += [f"{cam['name']}: {cam['ir_error']}" for cam in r["cameras"] if "ir_error" in cam]
    lines = [f"[error] {e}" for e in errors]
    qa = list(r["health"]["qa"])
    for cam in r["cameras"]:
        qa += cam.get("ir", {}).get("qa", [])
    lines += [f"[{q['severity']}] {q['code']}: {q['message']}" for q in qa]
    return lines


def verify(
    bundle: BundleArg,
    full: Annotated[
        bool,
        typer.Option(
            "--full", help="Also hash the camera files (all the bytes; slow).", metavar=""
        ),
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Check a bundle against its seal (manifest.sha256).

    Exit code 0 when sealed and every checked file matches with none missing,
    1 otherwise, 2 when the bundle cannot be read.

    Example:

        capa-analyze verify D:/runs/2026-10-27_141500_RO-70 --full
    """
    # Progress only on a terminal, and only once the check has run 5 s: a quick
    # verify (about a second) prints none, and a piped report stays clean.
    show = not as_json and sys.stderr.isatty()
    last = [time.monotonic()]
    shown = [""]

    def progress(done: int, total: int, name: str) -> None:
        now = time.monotonic()
        if show and (now - last[0] > 5 or (done == total and shown[0])):
            pct = 100 * done / total if total else 100
            line = f"  {pct:5.1f} %  {name}"
            if line != shown[0]:
                last[0], shown[0] = now, line
                typer.echo(line, err=True)

    try:
        report = verify_run(bundle, full=full, progress=progress)
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        echo = typer.echo
        echo(f"Run      {report['run_id']}")
        echo(f"Mode     {report['mode']}")
        if not report["sealed"]:
            echo("Not sealed: there is no manifest.sha256 to check against.")
        echo(
            f"Checked  {report['checked']} files ({report['listed']} in the recording's seal, "
            f"{report['addenda_files']} in additions after the run)"
        )
        for label, key in (
            ("Failed (bytes differ from the seal)", "failed"),
            ("Missing (listed in the seal, not on disk)", "missing"),
            ("Extra (on disk, no seal covers them)", "extra"),
            ("SQLite side files (no run data)", "side_files"),
            *(
                [("Not checked in quick mode (use --full)", "not_checked")]
                if report["mode"] == "quick"
                else []
            ),
        ):
            items = report[key]
            echo(f"{label}: {len(items)}")
            for item in items:
                echo(f"  {item}")
        for original, packed in report["replaced"].items():
            echo(f"Replaced by a packed copy: {original} -> {packed}")
            checked = report["replaced_checked"].get(original)
            if checked is not None:
                state = "matches the seal" if checked else "DOES NOT match the seal"
                echo(f"  rebuilt from the packed copy: {state}")
        echo("Result   " + ("OK" if report["ok"] else "PROBLEMS FOUND"))
    raise typer.Exit(code=0 if report["ok"] else 1)


def _check_run_times(observations: list[Any], duration_ns: int | None) -> None:
    """Refuse a note whose run time falls outside the recording: it is likely a typo,
    and an addition cannot be taken back."""
    if duration_ns is None:
        return
    end = duration_ns / 1e9
    for o in observations:
        t = o.run_time_s
        if t is not None and not 0 <= t <= end:
            raise CapaAnalyzeError(
                f"The note at {t:g} s is outside the recording, which runs from 0 to "
                f"{end:.0f} s. Check the time; for a note tied to no run time, leave the time out."
            )


def _say_dry_run(
    run_id: str,
    files: list[Path],
    adopted: list[str],
    measurements: list[Any],
    observations: list[Any],
) -> None:
    typer.echo(f"Would add to {run_id}:")
    for path in files:
        typer.echo(f"  file         {path}")
    for rel in adopted:
        typer.echo(f"  adopt        {rel}")
    for m in measurements:
        typer.echo(f"  measurement  {m.describe()}")
    for o in observations:
        at = "" if o.run_time_s is None else f"at {o.run_time_s:g} s: "
        typer.echo(f"  observation  {at}{o.text}")
    typer.echo("Nothing was written (--dry-run).")


def add(
    bundle: BundleArg,
    files: Annotated[
        list[Path] | None,
        typer.Option("--file", help="A file to copy in, such as a photo. Repeat for more."),
    ] = None,
    adopt: Annotated[
        list[str] | None,
        typer.Option(
            "--adopt",
            help="A file already in the bundle that no seal covers, by its path in the bundle.",
        ),
    ] = None,
    adopt_extra: Annotated[
        bool,
        typer.Option(
            "--adopt-extra", help="Adopt every such file (photos copied in by hand).", metavar=""
        ),
    ] = False,
    measure: Annotated[
        list[str] | None,
        typer.Option(
            "--measure",
            help='A measurement, "NAME=VALUE UNIT", for example "residue mass=4.1234 g".',
        ),
    ] = None,
    observe: Annotated[
        list[str] | None,
        typer.Option("--observe", help='A note; "312 s: text" ties it to a run time.'),
    ] = None,
    reason: Annotated[str, typer.Option("--reason", help="Why, in one line (optional).")] = "",
    author: Annotated[
        str | None, typer.Option("--author", help="Who adds it; default the login name.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show what would be added; write nothing.", metavar="")
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Add photos, measurements or notes to a sealed bundle after the run.

    The recording's files and seal are not touched. The addition goes into its
    own sealed folder, addenda/<id>/, which verify checks. It stays in the bundle
    for good: nothing removes it, so check it first with --dry-run. A note's run
    time must fall within the recording.

    Example:

        capa-analyze add D:/runs/2026-10-27_141500_RO-70 --file residue.jpg --measure "residue mass=4.1234 g" --reason "weighed after cooling"
    """
    try:
        run = Run.open(bundle)
        adopted = list(adopt or [])
        if adopt_extra:
            adopted += [p for p in adoptable_files(run) if p not in adopted]
        measurements = [parse_measurement(m) for m in measure or []]
        observations = [parse_observation(o) for o in observe or []]
        _check_run_times(observations, run.duration_ns)
        if dry_run:
            _say_dry_run(run.run_id, files or [], adopted, measurements, observations)
            return
        record = add_to_bundle(
            run,
            reason=reason,
            author=author,
            files=[NewFile(p) for p in files or []],
            adopt=adopted,
            measurements=measurements,
            observations=observations,
        )
    except (CapaAnalyzeError, OSError, ValueError) as exc:
        raise _fail(exc) from exc
    assert record.addendum is not None
    if as_json:
        typer.echo(json.dumps(record.addendum.model_dump(mode="json"), indent=2))
        return
    a = record.addendum
    typer.echo(f"Added addenda/{a.id} to {run.run_id}")
    for file in a.files:
        typer.echo(f"  {file.kind:<12} {file.path} ({file.origin})")
    for m in a.measurements:
        typer.echo(f"  measurement  {m.describe()}")
    for o in a.observations:
        typer.echo(f"  observation  {o.text}")
    typer.echo("The recording's seal is unchanged; the addition has its own.")
