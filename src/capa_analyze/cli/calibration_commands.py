"""``capa-analyze calibrate``: blackbody and emissivity workflows that write registry entries."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from capa_analyze.app import calibration as app_cal
from capa_analyze.cli import common
from capa_analyze.core.errors import CapaAnalyzeError

calibrate_app = typer.Typer(
    rich_markup_mode="markdown",
    help="Calibration workflows: the camera from a blackbody session, the mirror, the paint.",
    no_args_is_help=True,
)

JsonOpt = Annotated[
    bool, typer.Option("--json", help="Print the result as JSON for scripts.", metavar="")
]
RegistryOpt = Annotated[
    Path | None,
    typer.Option(
        "--registry",
        help="Write the new entries into this registry folder (never the package's own copy).",
    ),
]
AppliesOpt = Annotated[
    str | None,
    typer.Option(
        "--applies-from",
        help="First run date (YYYY-MM-DD) the new entries apply to; default tomorrow, so no "
        "result already made moves.",
    ),
]


_fail = common.fail


def _date(text: str | None, option: str = "--on") -> date | None:
    return None if text is None else common.read_date(text, option)


@calibrate_app.command("blackbody")
def blackbody(
    session: Annotated[
        Path | None,
        typer.Argument(
            help="The session file (TOML) naming the blackbody bundles.", show_default=False
        ),
    ] = None,
    production: Annotated[
        Path | None,
        typer.Option(
            "--from-extraction",
            help="Refit an earlier extraction instead (a folder with runs.csv and "
            "mirror_reflectance.csv).",
        ),
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", help="Folder for runs.csv, summary.md and the JSON.")
    ] = Path("blackbody_calibration"),
    registry: RegistryOpt = None,
    applies_from: AppliesOpt = None,
    camera_id: Annotated[
        str | None, typer.Option("--camera-id", help="Id of the new camera entry.")
    ] = None,
    mirror_id: Annotated[
        str | None, typer.Option("--mirror-id", help="Id of the new mirror entry.")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Fit the camera's response and measure the mirror from a blackbody session.

    Reads each recording (the aperture, the ROI signal, the reference and wall
    thermocouples), fits (R1, O) and (R1, O, B) and chooses one by the F-test,
    measures the mirror from its pairs, and writes runs.csv, summary.md and the
    calibration JSON. With
    --registry it adds a camera entry and a mirror entry, dated so that no
    existing run moves unless --applies-from says otherwise.

    Example:

        capa-analyze calibrate blackbody session.toml --out blackbody-2026-10
    """
    last = [0.0]

    def progress(done: int, total: int, message: str) -> None:
        now = time.monotonic()
        if not as_json and now - last[0] > 5:
            last[0] = now
            typer.echo(f"  {message} {done}/{total}", err=True)

    try:
        outcome = app_cal.blackbody(
            session_file=session,
            production=production,
            out_dir=out,
            registry=registry,
            applies_from=_date(applies_from),
            camera_id=camera_id,
            mirror_id=mirror_id,
            progress=progress,
        )
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(outcome.to_dict(), indent=2))
        return
    d = outcome.to_dict()
    best = outcome.calibration.fit.best
    typer.echo(
        f"Recommended {d['recommended']} (F-test p = {d['f_p_value']:.3g}): rms {best.rms_kelvin:.3f} K "
        f"over {d['fit_points']} points"
    )
    for k, v in d["response"].items():
        sigma = d["sigma"].get(k)
        typer.echo(f"  {k:<3} {v:.4f}" + ("" if sigma is None else f" ± {sigma:.4f}"))
    if d["mirror"]:
        typer.echo(
            f"Mirror reflectance rho = {d['mirror']['rho']:.4f} ± {d['mirror']['sigma_rho']:.4f}"
        )
    for f in outcome.files:
        typer.echo(f"Wrote {f}")
    for e in outcome.entries:
        typer.echo(f"Added registry entry {e.id} ({e.path})")
    for note in outcome.notes:
        typer.echo(note)


@calibrate_app.command("emissivity")
def emissivity(
    production: Annotated[
        Path | None,
        typer.Option(
            "--from-extraction",
            help="Extracted rows (extract_emissivity.csv); the MDH runs are TDMS and .seq "
            "recordings.",
        ),
    ] = None,
    entry: Annotated[
        str | None,
        typer.Option("--from-entry", help="Re-extract this emissivity entry's rows instead."),
    ] = None,
    registry: Annotated[
        Path | None,
        typer.Option(
            "--registry",
            help="Registry to read the camera and mirror from and, with --write, to add to.",
        ),
    ] = None,
    camera: Annotated[
        str | None, typer.Option("--camera", help="Camera entry (default the latest).")
    ] = None,
    mirror: Annotated[
        str | None, typer.Option("--mirror", help="Mirror entry (default the latest).")
    ] = None,
    rh: Annotated[float | None, typer.Option("--rh", help="Humidity of the slug run, %.")] = None,
    distance: Annotated[
        float | None, typer.Option("--distance", help="Total path of the slug run, m.")
    ] = None,
    measured_on: Annotated[
        str | None, typer.Option("--measured-on", help="Date of the slug run (YYYY-MM-DD).")
    ] = None,
    applies_from: AppliesOpt = None,
    entry_id: Annotated[str | None, typer.Option("--id", help="Id of the new entry.")] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Write every row's emissivity here.")
    ] = None,
    write: Annotated[
        bool,
        typer.Option("--write", help="Add the curve to --registry as a new entry.", metavar=""),
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Extract the paint emissivity from a slug run's rows with a camera and mirror entry.

    Every row's emissivity solves the mirror path with its own air and mirror
    temperatures; its 1 sigma is propagated (signal, thermocouples, mirror,
    path, the calibration's covariance) and combined with the cavity surfaces'
    term. With --write the valid rows become a new entry that names the
    camera entry and reflectance, so the consistency rule holds.
    """
    try:
        outcome = app_cal.emissivity(
            production=production,
            entry=entry,
            registry=registry,
            camera_id=camera,
            mirror_id=mirror,
            rh_percent=rh,
            distance_m=distance,
            measured_on=_date(measured_on),
            applies_from=_date(applies_from),
            entry_id=entry_id,
            out_dir=out,
            write=write,
        )
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    d = outcome.to_dict()
    if as_json:
        typer.echo(json.dumps(d, indent=2))
        return
    typer.echo(
        f"{d['valid']} of {d['rows']} rows valid with {d['camera']} and {d['mirror']} "
        f"(rho {d['rho']:.6g})"
    )
    if d["eps_median_valid"] is not None:
        typer.echo(
            f"Median emissivity {d['eps_median_valid']:.4f}, 1 sigma {d['sigma_median_valid']:.4f}"
        )
    for f in outcome.files:
        typer.echo(f"Wrote {f}")
    if outcome.entry is not None:
        typer.echo(f"Added registry entry {outcome.entry.id} ({outcome.entry.path})")
    for note in outcome.notes:
        typer.echo(note)


__all__ = ["calibrate_app"]
