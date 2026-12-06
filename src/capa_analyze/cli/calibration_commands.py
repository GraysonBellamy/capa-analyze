"""``capa-analyze calibrate``: blackbody and emissivity workflows that write registry entries."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import typer

from capa_analyze.app import calibration as app_cal
from capa_analyze.app.settings import Settings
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


def _windows(text: str | None) -> tuple[str, ...] | None:
    if text is None:
        return None
    names = tuple(w.strip() for w in text.split(",") if w.strip())
    if not names:
        raise _fail(CapaAnalyzeError("--windows names no window"))
    return names


def _tip(text: str | None) -> tuple[float, float] | None:
    if text is None:
        return None
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError as exc:
        raise _fail(CapaAnalyzeError(f"--tip takes X,Y in pixels, not {text!r}")) from exc
    return x, y


def _spans(text: str | None) -> tuple[tuple[float, float], ...] | None:
    if text is None:
        return None
    spans = []
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        try:
            a, b = (float(v) for v in part.split("-"))
        except ValueError as exc:
            raise _fail(
                CapaAnalyzeError(f"--exclude takes START-END in seconds, not {part!r}")
            ) from exc
        spans.append((a, b))
    if not spans:
        raise _fail(CapaAnalyzeError("--exclude names no span"))
    return tuple(spans)


def _background(value: str) -> Literal["fraction_table", "camera_bands"]:
    if value == "fraction_table":
        return "fraction_table"
    if value == "camera_bands":
        return "camera_bands"
    raise _fail(CapaAnalyzeError(f"--background is fraction_table or camera_bands, not {value!r}"))


@calibrate_app.command("emissivity")
def emissivity(
    bundle: Annotated[
        Path | None,
        typer.Option(
            "--from-bundle",
            help="A slug run's bundle (capa's slug_holds experiment): the rows come from its "
            "IR frames and thermocouples.",
        ),
    ] = None,
    production: Annotated[
        Path | None,
        typer.Option(
            "--from-extraction",
            help="Extracted rows instead (extract_emissivity.csv): production's MDH runs, or "
            "the file --from-bundle wrote with --out.",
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
        Path | None,
        typer.Option(
            "--out",
            help="Write every row's emissivity here (and, from a bundle, its rows, frames, "
            "windows and the region and emissivity figures).",
        ),
    ] = None,
    windows: Annotated[
        str | None,
        typer.Option(
            "--windows",
            help="Method windows whose rows go in the table, comma-separated: a name (hold) or "
            "a name and its number (hold#3). Default: hold, the steady holds.",
        ),
    ] = None,
    tip: Annotated[
        str | None,
        typer.Option(
            "--tip",
            help="The slug thermocouple's tip in the IR image, X,Y pixels (default: the "
            "centre of the slug's face).",
        ),
    ] = None,
    radius_mm: Annotated[
        float | None,
        typer.Option("--radius-mm", help="Radius of the region around the tip, mm (default 5)."),
    ] = None,
    tc_lag: Annotated[
        float | None,
        typer.Option(
            "--tc-lag",
            help="Take this lag of the slug thermocouple off its readings, s: each reading "
            "becomes T + lag · dT/dt (default 0).",
        ),
    ] = None,
    exclude: Annotated[
        str | None,
        typer.Option(
            "--exclude",
            help="Leave the rows in these spans out of the table, START-END in seconds of the "
            "run's clock (the rows' t_s), comma-separated.",
        ),
    ] = None,
    background: Annotated[
        str,
        typer.Option(
            "--background",
            help="A bundle's reflected background: fraction_table (the default), or "
            "camera_bands (the run's own cavity bands, seen from the region; minutes more).",
        ),
    ] = "fraction_table",
    write: Annotated[
        bool,
        typer.Option("--write", help="Add the curve to --registry as a new entry.", metavar=""),
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Extract the paint emissivity from a slug run with a camera and mirror entry.

    From a bundle, the signal is the mean over a region 5 mm around the
    thermocouple tip, less the pixels that heat unlike the paint (the plates
    that hold the thermocouple in); one row per thermocouple sample, labelled
    with its method window. Every row's emissivity solves the mirror path
    with its own air and mirror temperatures; its 1 sigma is propagated
    (signal, thermocouples, mirror, path, the calibration's covariance) and
    combined with the cavity surfaces' term where the rows have it. The
    table takes the usable rows of --windows. With --write the valid rows
    become a new entry that names the camera entry and reflectance, so the
    consistency rule holds.

    Example:

        capa-analyze calibrate emissivity --from-bundle runs/slug_holds/2026-11-27_213632_SLUG_r1 --out slug_r1
    """
    last = [0.0]

    def progress(done: int, total: int, message: str) -> None:
        now = time.monotonic()
        if not as_json and (now - last[0] > 5 or done == total):
            last[0] = now
            typer.echo(f"  {message} {done}/{total}", err=True)

    settings = Settings()
    try:
        outcome = app_cal.emissivity(
            production=production,
            entry=entry,
            bundle=bundle,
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
            windows=_windows(windows),
            tip_px=_tip(tip),
            radius_mm=radius_mm,
            tc_lag_s=tc_lag,
            exclude_s=_spans(exclude),
            background=_background(background),
            cache_dir=settings.cache_dir / "ir-index",
            threads=settings.ir_threads(),
            progress=progress,
        )
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    d = outcome.to_dict()
    if as_json:
        typer.echo(json.dumps(d, indent=2))
        return
    region = (d["bundle"] or {}).get("region")
    if region:
        typer.echo(
            f"Region: {region['radius_mm']:.1f} mm around the tip at ({region['tip_px'][0]}, "
            f"{region['tip_px'][1]}) px, {region['pixels']} px ({region['excluded_pixels']} "
            "left out for heating unlike the paint)"
        )
    if d["windows"]:
        typer.echo(f"{'Window':<20} {'Rows':>6} {'Usable':>6} {'T (C)':>7} {'eps':>7} {'IQR':>7}")
        for w in d["windows"]:
            if w["usable"] < 3:  # a setpoint step catches a sample or two
                continue
            mark = " *" if w["used"] else ""
            typer.echo(
                f"{w['window'] + ' ' + str(w['n']):<20} {w['rows']:>6} {w['usable']:>6} "
                f"{w['t_tc_k'] - 273.15:>7.1f} {w['eps']:>7.4f} {w['eps_iqr']:>7.4f}{mark}"
            )
        typer.echo("  * in the table")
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
