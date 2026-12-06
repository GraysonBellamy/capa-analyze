"""``capa-analyze ir``: the IR file's pack state, packing, restoring and checking, and
a processed run's cavity bands."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from capa_analyze.app import storage
from capa_analyze.app.cavity import cavity_report
from capa_analyze.cli import common
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.project import Project

ir_app = typer.Typer(
    rich_markup_mode="markdown",
    help="A run's IR file: pack it losslessly, restore it, check it against the seal; "
    "a processed run's cavity bands.",
    no_args_is_help=True,
)

BundleArg = Annotated[Path, typer.Argument(help="The run bundle folder.", show_default=False)]
CameraOpt = Annotated[str, typer.Option("--camera", help="The IR camera.")]
JsonOpt = Annotated[
    bool, typer.Option("--json", help="Print the result as JSON for scripts.", metavar="")
]


_fail = common.fail


def _progress(quiet: bool) -> storage.StepProgress:
    last_time = [0.0]
    last_step = [""]
    finished: set[str] = set()
    names = {"pack": "packing", "check": "checking", "restore": "restoring"}

    def report(step: str, done: int, total: int) -> None:
        now = time.monotonic()
        final = done >= total
        if quiet or step in finished:
            return
        if not final and now - last_time[0] < 5 and step == last_step[0]:
            return
        if final:
            finished.add(step)
        last_time[0], last_step[0] = now, step
        pct = 100 * done / total if total else 100.0
        typer.echo(f"  {names.get(step, step):<9} {pct:5.1f} %", err=True)

    return report


def _size(n: int | None) -> str:
    return "—" if n is None else f"{n / 1e9:.2f} GB"


@ir_app.command("info")
def info(
    path: Annotated[
        Path,
        typer.Argument(help="A run bundle, or a packed file (.irpack.h5).", show_default=False),
    ],
    camera: CameraOpt = "ir_cam0",
    as_json: JsonOpt = False,
) -> None:
    """Show a camera's IR file and whether it is packed, or a packed file's facts.

    Example:

        capa-analyze ir info D:/runs/2026-10-27_141500_RO-70
    """
    try:
        report = storage.ir_info(path, camera)
    except (CapaAnalyzeError, OSError, KeyError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    echo = typer.echo
    if "run_id" not in report:
        echo(f"Packed file  {report['packed']} (format {report['format_version']})")
        echo(f"Original     {report['source_name']}, {_size(report['source_size'])}")
        echo(f"             SHA-256 {report['source_sha256']}")
        echo(
            f"Frames       {report['frames']} of {report['frame_size'][1]}×{report['frame_size'][0]}"
        )
        echo(f"Size         {_size(report['packed_size'])}, {report['ratio']:.2f}× smaller")
        echo(f"Written      {report['created_utc']} by {report['tool']}")
        return
    echo(f"Run       {report['run_id']}  ({camera})")
    present = "present" if report["original_present"] else "not in the bundle"
    echo(f"Original  {report['original']}, {_size(report['original_size'])}, {present}")
    packed: dict[str, Any] | None = report["packed"]
    if packed is None:
        echo("Packed    no")
    else:
        state = "replaces the original" if packed["replaced"] else "beside the original"
        if not packed["present"]:
            state = "MISSING"
        echo(f"Packed    {packed['path']}, {_size(packed['size'])} ({state})")
        if packed["ratio"]:
            echo(
                f"          {packed['ratio']:.2f}× smaller; packed {packed['packed_utc']} by "
                f"{packed['operator']}"
            )
    if report["stale_partial"]:
        echo("A partial file from an interrupted pack is in the bundle; the next pack removes it.")


@ir_app.command("pack")
def pack(
    bundle: BundleArg,
    camera: CameraOpt = "ir_cam0",
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Write the packed copy to OUT/<run_id>/ instead of into the bundle.",
        ),
    ] = None,
    replace: Annotated[
        bool,
        typer.Option(
            "--replace",
            help="Delete the original once the packed copy has been rebuilt and matched the seal.",
            metavar="",
        ),
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Pack the IR file losslessly and check the copy against the seal.

    The original is hashed while it is packed (a file that fails its seal is
    never packed), the original bytes are rebuilt from the packed copy and
    compared with the seal, and the pack is recorded in repack.json. Only with
    --replace is the original deleted. Exit code 0 on success, 2 otherwise.

    Example:

        capa-analyze ir pack D:/runs/2026-10-27_141500_RO-70 --replace
    """
    try:
        outcome = storage.pack_ir(
            bundle, camera, out_dir=out, replace=replace, progress=_progress(as_json)
        )
    except (CapaAnalyzeError, OSError, KeyError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(outcome.to_dict(), indent=2))
        return
    rec = outcome.record
    if outcome.already_packed:
        typer.echo(f"{outcome.packed.name} checked again against the seal: it matches.")
    else:
        ratio = rec["original"]["size"] / rec["packed"]["size"]
        typer.echo(
            f"Packed {rec['original']['path']} ({_size(rec['original']['size'])}) to "
            f"{outcome.packed} ({_size(rec['packed']['size'])}, {ratio:.2f}× smaller) in "
            f"{outcome.seconds:.0f} s."
        )
        typer.echo("The original bytes rebuilt from the packed copy match the seal.")
    if outcome.stale_partial:
        typer.echo("A partial file from an interrupted pack was removed first.")
    typer.echo(f"Recorded in {outcome.record_path}.")
    if outcome.replaced:
        typer.echo(f"The original {outcome.original.name} was deleted; ir unpack restores it.")


@ir_app.command("unpack")
def unpack(
    bundle: BundleArg,
    camera: CameraOpt = "ir_cam0",
    remove_packed: Annotated[
        bool,
        typer.Option(
            "--remove-packed",
            help="Also delete the packed copy and its record, once the original matches the seal.",
            metavar="",
        ),
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Restore the original IR file from its packed copy, checked against the seal.

    Example:

        capa-analyze ir unpack D:/runs/2026-10-27_141500_RO-70
    """
    try:
        report = storage.unpack_ir(
            bundle, camera, remove_packed=remove_packed, progress=_progress(as_json)
        )
    except (CapaAnalyzeError, OSError, KeyError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    if report["restored"]:
        typer.echo(f"Restored {report['original']}; it matches the seal.")
    if report["packed_removed"]:
        typer.echo(f"Removed the packed copy {report['packed']}.")


@ir_app.command("verify")
def verify(
    bundle: BundleArg,
    camera: CameraOpt = "ir_cam0",
    packed: Annotated[
        Path | None,
        typer.Option("--packed", help="A packed copy made with --out (default: repack.json's)."),
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Rebuild the original from its packed copy and compare it with the seal.

    Exit code 0 when it matches, 1 when it does not, 2 when it cannot be checked.

    Example:

        capa-analyze ir verify D:/runs/2026-10-27_141500_RO-70
    """
    try:
        report = storage.verify_packed(bundle, camera, packed=packed, progress=_progress(as_json))
    except (CapaAnalyzeError, OSError, KeyError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        verdict = "matches the seal" if report["ok"] else "DOES NOT match the seal"
        typer.echo(f"{report['original']} rebuilt from {report['packed']}: {verdict}")
        typer.echo(
            f"  {_size(report['size'])} from {_size(report['packed_size'])} "
            f"({report['ratio']:.2f}×) in {report['seconds']:.0f} s"
        )
    raise typer.Exit(code=0 if report["ok"] else 1)


@ir_app.command("clip")
def clip(
    bundle: BundleArg,
    start: Annotated[float, typer.Option("--start", help="Start, run seconds.")],
    end: Annotated[float, typer.Option("--end", help="End, run seconds.")],
    out: Annotated[Path, typer.Option("--out", help="Folder to write the clip into.")] = Path("."),
    to: Annotated[
        str, typer.Option("--to", help="h5 (counts, times, constants) or csq (the records).")
    ] = "h5",
    camera: CameraOpt = "ir_cam0",
) -> None:
    """Write the IR frames of a time window as HDF5 or as a .csq clip.

    The frames with a clock row in [START, END] (run seconds) are taken, from
    the original or its packed copy. A .csq clip holds the original records
    byte for byte; whether FLIR's software opens it is not verified.

    Example:

        capa-analyze ir clip D:/runs/2026-10-27_141500_RO-70 --start 300 --end 320 --out clips
    """
    from capa_analyze.bundle import Run
    from capa_analyze.export.ir_clip import write_clip

    try:
        path = write_clip(Run.open(bundle), out, start, end, fmt=to, camera=camera)
    except (CapaAnalyzeError, OSError, KeyError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"Wrote {path}")


@ir_app.command("cavity")
def cavity(
    run: Annotated[str, typer.Argument(help="The run: its id or its bundle folder.")],
    project: common.ProjectOpt,
    as_json: JsonOpt = False,
) -> None:
    """Show a processed run's cavity bands: the fitted geometry, the checks and each
    surface's run median. It reads the run's current result; processing fits.

    Example:

        capa-analyze ir cavity DF-72 -p ~/capa-analysis
    """
    try:
        proj = Project.open(project)
        run_id = common.known_run_id(proj, run)
        store = proj.revisions(run_id)
        rev_id = store.current()
        if rev_id is None:
            raise CapaAnalyzeError(f"{run_id} has no accepted result. Process it first.")
        report = cavity_report(store.load(rev_id))
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, default=str))
        return
    for line in report.lines():
        typer.echo(line)


__all__ = ["ir_app"]
