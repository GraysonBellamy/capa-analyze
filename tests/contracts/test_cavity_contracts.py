"""Cavity contracts against the research repo and the image model's validation.

The stage: the fit on SLUG_r1 (hold 5) and DF-72 (the last 300 s), from the
validation's start and from the region processing finds, must agree with the
image model's validated fits redone with the registry's constants, within
0.03 px and 2 K (SLUG_r1) or 0.1 px and 5 K (DF-72, whose opening the image places
only loosely); the differences are printed. The holder: on SLUG_r1, TARGETA_r1 and every
bundle run of November 2026, the run's image scale from its outer edge within
half a percent of the rig entry's, and the holder bore's corner within 0.2 px of
where that scale puts it; the two gypsum runs set up
otherwise show no edge, and the stage must say so. Bundles are searched under ``CAPA_ANALYZE_DATA`` and the folders of
``CAPA_ANALYZE_EXTRA_DATA``. Several minutes.

The view factors: the cavity's bands traced with the research's own dimensions
(the parameter ledger's stack, the punched 65.0 mm ring, the face at the case's
mean sample thickness and two foil layers, no adhesive) and its receiver (the
run's production region, its pixels placed with production's centre and scale)
must give the research's receiver rows
(``charts/capa/ir_uncertainty/cavity_reflection/rows_<case>.npz``) and the run's
band-table weights (``<run>.npz``). Seconds.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pytest
from threadpoolctl import threadpool_limits

from capa_analyze.bundle import Run
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.methods.cavity.geometry import CavityDims
from capa_analyze.methods.cavity.viewfactors import (
    ReceiverRows,
    cavity_bands,
    receiver_rows,
    region_weights,
)
from capa_analyze.pipeline.cavity import Plan

MM = 1e-3
DF72 = "2026-11-13_162336_OX30_DF-72"
CASE = ("douglas_fir", "30kW_21O2")
FOIL_LAYERS_MM = 2 * 0.0127
"""The research's face: the sample's bottom and two 12.7 µm foils, no adhesive."""
RESEARCH_DIMS = CavityDims(
    cup_depth=25.0 * MM,
    cup_floor_thickness=0.889 * MM,
    cup_floor_bore=71.9 * MM,
    holder_bore=71.8 * MM,
    holder_bore_depth=14.75 * MM,
    holder_od=87.2 * MM,
    holder_outer_chamfer=0.5 * MM,
    holder_corner_visible=36.2 * MM,
    ring_bore_nominal=65.0 * MM,
    tube_bore=90.0 * MM,
    tube_length=44.0 * MM,
    anchor_bore=64.6 * MM,
    anchor_thickness=0.66 * MM,
)
GROUP_TOL = 0.005


def _env(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


@pytest.fixture(scope="module")
def data() -> Path:
    path = _env("CAPA_ANALYZE_DATA")
    if path is None:
        pytest.skip("CAPA_ANALYZE_DATA is not set")
    return path


@pytest.fixture(scope="module")
def production(data: Path) -> Path:
    path = _env("CAPA_ANALYZE_PRODUCTION") or data.parents[1] / "charts" / "capa"
    if not (path / "ir_uncertainty" / "cavity_reflection").is_dir():
        pytest.skip(f"no research band tables under {path}")
    return path


def _case_thickness_mm(data: Path) -> float:
    """The case's mean sample thickness as the research reads it: the samples
    workbook's thickness of each run's sample."""
    species, flux = CASE
    numbers = []
    for manifest in sorted((data / species / flux).glob("*/manifest.json")):
        sample_id = json.loads(manifest.read_text(encoding="utf-8"))["sample"]["id"]
        found = re.search(r"(\d+)$", sample_id)
        assert found is not None
        numbers.append(int(found.group(1)))
    book = openpyxl.load_workbook(data / species / "samples.xlsx", read_only=True, data_only=True)
    rows = list(book.active.iter_rows(values_only=True))  # type: ignore[union-attr]
    col = rows[0].index("Thickness (mm)")
    thick = {}
    for row in rows[1:]:
        if row[0] not in numbers:
            continue
        value = row[col]
        if not isinstance(value, (int, float, Decimal, str)):
            raise ValueError(f"invalid sample thickness: {value!r}")
        thick[row[0]] = float(value)
    assert set(thick) == set(numbers)
    return float(np.mean(list(thick.values())))


@pytest.fixture(scope="module")
def research_rows(data: Path) -> ReceiverRows:
    face = (_case_thickness_mm(data) + FOIL_LAYERS_MM) * MM
    bands = cavity_bands(RESEARCH_DIMS, face, RESEARCH_DIMS.ring_bore_nominal, anchor=True)
    return receiver_rows(bands, RESEARCH_DIMS.ring_bore_nominal / 2)


def test_the_traced_rows_are_the_research_s(research_rows: ReceiverRows, production: Path) -> None:
    species, flux = CASE
    ref = np.load(production / "ir_uncertainty/cavity_reflection" / f"rows_{species}_{flux}.npz")
    assert np.array_equal(ref["edges"], research_rows.edges)
    assert np.abs(ref["rows"] - research_rows.rows).max() < 1e-12


def test_df72_s_region_weights_are_its_band_table_s(
    research_rows: ReceiverRows, data: Path, production: Path
) -> None:
    species, flux = CASE
    geo = json.loads(
        (production / f"insulation_model/ir_v2/enclosure_ir_geom_{species}_{flux}.json").read_text(
            encoding="utf-8"
        )
    )[DF72]
    packed = np.load(production / f"video_sync/_ir_cache/{DF72}_ellipse.npz")
    shape = tuple(int(v) for v in packed["shape"])
    region = np.unpackbits(packed["mask"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    yy, xx = np.indices(shape)
    radius = np.hypot(xx - geo["cx_px"], yy - geo["cy_px"]) * geo["mm_per_px"] * MM
    weights, beyond = region_weights(research_rows, radius[region])
    assert beyond == 0
    table = np.load(production / "ir_uncertainty/cavity_reflection" / f"{DF72}.npz")
    names = [str(n) for n in table["band_names"]]
    assert names == list(research_rows.names)

    def by_group(w: np.ndarray) -> dict[str, float]:
        def total(*prefixes: str) -> float:
            return float(sum(v for n, v in zip(names, w, strict=True) if n.startswith(prefixes)))

        return {
            "bore": total("bore_"),
            "holder bore": total("holderbore_", "cupfloor"),
            "tube": total("cooledwall", "gap_mouth"),
            "open end": total("aperture"),
        }

    got, want = by_group(weights), by_group(np.asarray(table["w"], float))
    assert want == pytest.approx(
        {"bore": 0.382, "holder bore": 0.173, "tube": 0.213, "open end": 0.232}, abs=5e-4
    )
    for group, value in want.items():
        assert got[group] == pytest.approx(value, abs=GROUP_TOL), group

    # The pipeline's region_view and camera_band_table must reproduce the same weights
    # on DF-72's matched receiver and cavity geometry.
    import polars as pl

    from capa_analyze.methods.cavity.geometry import CameraGeometry, CavitySetup
    from capa_analyze.methods.cavity.image_model import Geometry
    from capa_analyze.pipeline.cavity import CavityResult, camera_band_table, region_view

    face = (_case_thickness_mm(data) + FOIL_LAYERS_MM) * MM
    cam = CameraGeometry(
        distance=0.4054,
        ifov=(geo["mm_per_px"] * MM) / (0.4054 - face),
        blur_sigma_px=1.05,
        slant_px_per_m=(0.0, 45.6),
        side_sectors_deg=((145.0, 210.0), (335.0, 20.0)),
    )
    setup_c5 = CavitySetup(RESEARCH_DIMS, cam)
    z_bore_top = face + RESEARCH_DIMS.anchor_thickness
    r0_punched = (0.5 * RESEARCH_DIMS.ring_bore_nominal) / cam.scale_at(z_bore_top)
    c5_geo = Geometry(
        setup_c5,
        r0_punched,
        (float(geo["cx_px"]), float(geo["cy_px"])),
        (float(geo["cx_px"]), float(geo["cy_px"])),
        face,
        1.05,
        r_anchor=setup_c5.anchor_px(face),
    )
    c5_weights, c5_names, _ = region_view(
        CavityResult(True, setup=setup_c5, geometry=c5_geo, holder={"scale": 1.0}),
        region,
        float(geo["mm_per_px"]),
    )
    assert list(c5_names) == names
    np.testing.assert_allclose(c5_weights, weights, atol=1e-12)
    temps = pl.DataFrame(
        {
            "time_s": [0.0],
            "covered": [True],
            **{
                f"{col}_k": [400.0]
                for col in (
                    "wall_one_level",
                    "wall_top",
                    "wall_bottom",
                    "ring_underside_inner",
                    "ring_underside_outer",
                    "holder_bore_top",
                    "holder_bore_bottom",
                    "holder_underside_inner",
                    "holder_underside_outer",
                    "face_centre",
                )
            },
        }
    )
    cam_table = camera_band_table(
        temps, c5_names, c5_weights, "one_level", np.array([300.0]), 296.0, {"run": DF72}
    )
    np.testing.assert_allclose(cam_table.weights, weights, atol=1e-12)
    for group, value in want.items():
        assert by_group(cam_table.weights)[group] == pytest.approx(value, abs=GROUP_TOL), group


# --- the stage on the bundles ----------------------------------------------------------------

EXTRA = "CAPA_ANALYZE_EXTRA_DATA"
"""Further folders of bundles (separated as in PATH): the slug and target runs, which live
outside the research repo's data."""
SLUG_R1 = "2026-11-27_213632_SLUG_r1"
TARGET_A = "2026-12-05_125300_TARGETA_r1"
RO63 = "2026-11-11_153106_OX35_RO-63"
VALIDATED = {
    # run: the opening (px) and each band's level (°C, 22 % humidity)
    SLUG_R1: {
        "r0": 66.843,
        "bore:a": 354.93,
        "bore:b": 368.48,
        "ringunder:a": 270.38,
        "ringunder:b": 203.88,
        "holderbore:a": 208.67,
        "holderbore:b": 205.73,
        "holderunder:a": 196.93,
        "holderunder:b": 160.16,
        "beyond:c": 92.49,
    },
    DF72: {
        "r0": 66.564,
        "bore:a": 255.39,
        "bore:b": 194.33,
        "ringunder:a": 184.35,
        "ringunder:b": 152.32,
        "holderbore:a": 156.98,
        "holderbore:b": 149.11,
        "anchor:c": 313.21,
    },
}
"""The image model's validated fits (SLUG_r1's hold 5, DF-72's last 300 s, wall top
and bottom) redone on their own images and from their own starts the stage's way:
the registry's constants (including the +0.0456 px/mm slant over the calipered
holder-to-face depth), each run's image scale from its holder edge, the fit's
ties, fitted and then fitted again on the pixels drawn about that result, as the
series draws them, the holder's underside and beyond over the clean sectors.

Against the validation (the scripts' constants, pixels and rule for a term) the
calipered stack moves the wall's top and bottom +2.4 / −2.6 K on SLUG_r1 and
+1.4 / −0.6 K on DF-72. Updating the slant from +0.0449 to +0.0456 px/mm moves
SLUG_r1's validated refit by +0.006 px and −2.24 / −0.28 K on the wall's top and
bottom, and DF-72's by −0.062 px and +3.83 / +0.79 K. The ties move DF-72's
opening about 0.6 px outward against the scripts' rule and its wall's top and
bottom about 13 to 17 K down: the scripts' rule left the face's centre term out
there and stopped its fits on the steps that made, and on made-up wood images it
put the opening 0.2 px (flat wall) to 0.5 px (steep) inside the drawn one, where
the ties come within 0.06 px."""
STAGE_TOL = {SLUG_R1: (0.03, 2.0), DF72: (0.10, 5.0)}
"""How near the stage comes to the reference, by run: the opening (px) and each band
(K). On SLUG_r1 the two starts land 0.005 px apart, which moves the wall's top
1.6 K. On DF-72 the residual changes by a few counts over half a pixel of the
opening, so the small difference between the stage's own mean image and the one
saved with the validation moves it 0.08 px and the wall's top 4 K; from the
region's centre and from the validated start the stage lands 0.003 px apart."""
STARTS: dict[tuple[str, str], tuple[float, float] | None] = {
    (SLUG_R1, "validated"): None,
    (SLUG_R1, "region"): (149.85864990841975, 129.7543409835688),
    (DF72, "validated"): (155.4, 124.0),
}
"""Where each fit starts: the validated fit's start (None: the holder's measured
centre plus (0.5, −1.8) px, as SLUG_r1's; DF-72: a hand-set centre), and on
SLUG_r1 the centre of the region processing detects."""
HOLDER_RUNS = (SLUG_R1, TARGET_A)
"""Besides every bundle run of 2026-11 under the data folder."""


def _bundle(name: str) -> Path | None:
    roots = [p for p in [_env("CAPA_ANALYZE_DATA")] if p is not None]
    roots += [Path(p) for p in os.environ.get(EXTRA, "").split(os.pathsep) if p]
    for root in roots:
        found = [p for p in root.rglob(name) if (p / "manifest.json").is_file()]
        if found:
            return found[0]
    return None


@dataclass
class Opened:
    run: Run
    source: Any
    frames: np.ndarray
    ts: np.ndarray
    span_us: tuple[int, int]
    anchor_us: int


def _open(path: Path, cache: Path) -> Opened:
    from capa_analyze.pipeline.mass import exposure_stage
    from capa_analyze.pipeline.recipe import resolve
    from capa_analyze.pipeline.sources import open_ir

    run = Run.open(path)
    anchor = run.clock.started_utc_ns // 1000
    if run.kind == "emissivity_slug":
        assert run.duration_ns is not None
        span = (anchor, anchor + run.duration_ns // 1000)
    else:
        window = exposure_stage(run, resolve()).window
        span = (window.on_us, window.off_us)
    source = open_ir(run, "ir_cam0", cache)
    frames = np.asarray(source.index.timed, dtype=np.int64)
    t_ns = np.asarray(source.index.t_ns[frames], dtype=np.int64)
    ts = ((anchor + t_ns // 1000) - span[0]).astype(float) / 1e6
    return Opened(run, source, frames, ts, span, anchor)


def _centre_guess(o: Opened, plan: Plan) -> tuple[float, float]:
    """The face's centre, from the brightest part of the fit stretch's last frames."""
    stack = np.stack([o.source.counts(int(f)) for f in plan.fit_frames[-10:]]).mean(axis=0)
    cold = np.stack([o.source.counts(int(f)) for f in plan.cold_frames[:10]]).mean(axis=0)
    rise = stack - cold
    hot = rise > 0.5 * np.percentile(rise, 99.5)
    yy, xx = np.nonzero(hot)
    return float(xx.mean()), float(yy.mean())


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = _env("CAPA_ANALYZE_CONTRACT_CACHE") or tmp_path_factory.mktemp("cavity_contracts")
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.mark.parametrize(("name", "start"), sorted(STARTS))
def test_the_stage_fits_the_runs_as_the_validated_model(name: str, start: str, cache: Path) -> None:
    from capa_analyze.instrument import Registry
    from capa_analyze.methods.cavity.fit import Ties
    from capa_analyze.pipeline.cavity import FaceFacts, counts_per_k, fit_cavity, measure_holder
    from capa_analyze.pipeline.ir import face_scale
    from capa_analyze.pipeline.products import ProductStore
    from capa_analyze.pipeline.recipe import resolve
    from tests.recovery.cases import Converter

    path = _bundle(name)
    if path is None:
        pytest.skip(f"{name} is not under CAPA_ANALYZE_DATA or {EXTRA}")
    o = _open(path, cache / "frames")
    ins = Registry.builtin().resolve(o.run.clock.started_utc.date())
    _, facts = face_scale(o.run, ins.rig.image_scale, back_layer=o.run.kind != "emissivity_slug")
    face = FaceFacts(facts["face_depth_mm"] * 1e-3, facts)
    cav = resolve().ir.cavity
    from capa_analyze.pipeline.cavity import plan_cavity

    plan = plan_cavity(
        o.run, cav, ins.rig, o.source, o.frames, o.ts, o.span_us, o.anchor_us, (160.0, 120.0), face
    )
    assert isinstance(plan, Plan), plan
    edge = measure_holder(
        o.source, plan.fit_frames, plan.cold_frames, _centre_guess(o, plan), plan.setup
    )
    assert edge is not None and edge.found
    centre = STARTS[(name, start)]
    cx, cy = (edge.circle.cx + 0.5, edge.circle.cy - 1.8) if centre is None else centre
    roi = EllipseRoi(cx=cx, cy=cy, a=60.0, b=60.0)
    with threadpool_limits(1, "blas"):
        result = fit_cavity(
            o.run,
            cav,
            ins.rig,
            ins.loaded("rig").digest,
            o.source,
            o.frames,
            o.ts,
            o.span_us,
            o.anchor_us,
            roi,
            face,
            {"run": name, "frames_sha256": "contract"},
            ProductStore(cache / "cavity" / name),
            threads=int(os.environ.get("CAPA_ANALYZE_IR_THREADS", "4")),
            say=lambda *_: None,
            cancelled=None,
            ties=Ties(counts_per_k=counts_per_k(dict(ins.camera.response), ins.mirror.rho)),
        )
    o.source.close()
    assert result.ran and result.geometry is not None, result.why_not
    want = VALIDATED[name]
    room = float(np.median(np.asarray(o.run.channel("ambient.temperature").values, float))) + 273.15
    conv = Converter(o.run.clock.started_utc.date(), room)
    levels = result.fits["top_bottom"]["levels"]
    got = {k: conv(levels[k]) for k in want if k != "r0"}
    got["r0"] = result.geometry.r0
    diffs = {k: got[k] - v for k, v in want.items()}
    print(
        f"\n{name} from the {start} start: stage minus validated model: "
        + ", ".join(f"{k} {d:+.3f}" for k, d in diffs.items())
    )
    print(
        f"  holder {result.holder['radius_px']:.3f} px; checks "
        + ", ".join(
            f"{c.name} {c.value:.4f}/{c.limit:g} {'ok' if c.passed else 'FAIL'}"
            for c in result.checks
        )
    )
    r0_px, band_k = STAGE_TOL[name]
    assert abs(diffs["r0"]) <= r0_px
    for k, d in diffs.items():
        if k != "r0":
            assert abs(d) <= band_k, (k, d)


def _holder_runs() -> list[str]:
    data = _env("CAPA_ANALYZE_DATA")
    names = list(HOLDER_RUNS)
    if data is not None:
        names += sorted(
            p.name for p in data.glob("*/*/2026-11-*") if (p / "manifest.json").is_file()
        )
    return names


NO_HOLDER_EDGE = {
    # Set up otherwise than the day's other gypsum runs: the whole view sits about
    # 52 px further left, so the holder's left edge falls at the image's border.
    "2026-11-30_173329_USG-UL-1",
    # The holder's right side barely warmed: no step at its edge in the clean right
    # sector, so the edge points scatter about 1 px.
    "2026-11-30_225446_USG-UL-5",
}
SCALE_RANGE = 0.005
"""The runs' image scales sit within 0.3 % of the rig entry's; more is another setup."""
CORNER_PX = 0.2
"""On these runs the holder bore's corner sits 0.16 px inside to 0.01 px outside where
the edge's scale puts it (its steepest fall depends on the holder's temperatures)."""


@pytest.mark.parametrize("name", _holder_runs())
def test_the_holder_corner_sits_where_the_edge_puts_it(name: str, cache: Path) -> None:
    from capa_analyze.instrument import Registry
    from capa_analyze.pipeline.cavity import FaceFacts, measure_holder, plan_cavity
    from capa_analyze.pipeline.recipe import resolve

    path = _bundle(name)
    if path is None:
        pytest.skip(f"{name} is not under CAPA_ANALYZE_DATA or {EXTRA}")
    o = _open(path, cache / "frames")
    ins = Registry.builtin().resolve(o.run.clock.started_utc.date())
    cav = resolve().ir.cavity
    if name == TARGET_A:  # the bars at their first position, hot, and the cold window;
        # an IR scale target, which the stage skips unless forced
        cav = cav.model_copy(
            update={"fit_window": "pos1#1", "cold_window": "cold#1", "force": True}
        )
    plan = plan_cavity(
        o.run,
        cav,
        ins.rig,
        o.source,
        o.frames,
        o.ts,
        o.span_us,
        o.anchor_us,
        (160.0, 120.0),
        FaceFacts(0.012, {}),
    )
    assert isinstance(plan, Plan), plan
    centre = _centre_guess(o, plan)
    edge = measure_holder(o.source, plan.fit_frames, plan.cold_frames, centre, plan.setup)
    o.source.close()
    assert edge is not None
    if name in NO_HOLDER_EDGE:
        print(f"\n{name}: no holder edge (points scatter {edge.circle.rms:.2f} px), as expected")
        assert not edge.found
        return
    assert edge.found and edge.corner is not None and edge.corner_found
    corner = edge.corner
    at = plan.setup.scaled(edge.scale).corner_px
    print(
        f"\n{name}: holder edge {edge.circle.radius:.3f} px (the rig entry's "
        f"{plan.setup.holder_edge_px:.2f}), image scale {edge.scale:.5f}; corner "
        f"{corner.radius:.3f} px against {at:.3f} ± {CORNER_PX}; centre "
        f"({edge.circle.cx:.2f}, {edge.circle.cy:.2f}), rms {edge.circle.rms:.3f} / {corner.rms:.3f} px"
    )
    assert abs(edge.scale - 1.0) <= SCALE_RANGE
    assert abs(corner.radius - at) <= CORNER_PX
