"""The blackbody workflow on synthetic recordings rendered from known constants."""

from __future__ import annotations

import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import tomli_w
from typer.testing import CliRunner

from capa_analyze.app import calibration as app_cal
from capa_analyze.bundle import Run
from capa_analyze.cli.main import app
from capa_analyze.core.errors import CapaAnalyzeError, InstrumentError
from capa_analyze.instrument import BUILTIN, CameraEntry, MirrorEntry, Registry
from capa_analyze.methods.calibration import blackbody as bb
from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.pipeline import calibration as cal
from capa_analyze.pipeline.blackbody_runs import extract_point, factory_constants
from capa_analyze.pipeline.sources import open_ir
from capa_analyze.testing import BlackbodyScene, make_bundle

EPS = 0.996
RHO = 0.978
WALLS_C = 20.6
RH = 38.0
GEOMETRY = {"direct21": 0.515, "direct22": 0.538, "mirror51": 0.516}
SETTINGS = cal.BlackbodySettings()


def _factory(tmp: Path) -> dict[str, float]:
    probe = make_bundle(tmp / "probe", blackbody=BlackbodyScene(), ir_frames=3)
    with open_ir(Run.open(probe)) as src:
        assert src.header is not None
        return factory_constants(src.header)


def _true_t_k(reading_c: float) -> float:
    corr = float(bb.reference_correction_c(reading_c, 0.45, 22.0))
    return reading_c - corr + 273.15


def _scene(
    factory: dict[str, float], truth: dict[str, float], label: str, geometry: str, t_c: float
) -> BlackbodyScene:
    path = GEOMETRY[geometry]
    t_atm = WALLS_C + 273.15
    h = atmosphere.absolute_humidity(RH, t_atm)
    s_atm = float(planck.signal(t_atm, factory))
    t_k = _true_t_k(t_c)
    if label.startswith("M"):
        tau_h = atmosphere.transmission(path / 2, h, factory)
        s_bb = float(planck.signal(t_k, truth))
        signal = s_atm + tau_h**2 * RHO * EPS * (s_bb - s_atm)
        view, aoi = "mirror", 51.0
    else:
        tau = atmosphere.transmission(path, h, factory)
        signal = float(bb.predicted_signal(t_k, truth, tau, s_atm, EPS))
        if geometry == "direct22":
            signal -= 0.0006 * (signal - s_atm)  # a smaller image of the aperture
        view, aoi = "direct", None
    return BlackbodyScene(
        view=view,
        setpoint_c=round(t_c),
        reference_c=t_c,
        walls_c=WALLS_C,
        rh_percent=RH,
        path_m=path,
        signal=signal,
        background=s_atm,
        noise=0.0,
        aoi_deg=aoi,
    )


RUNS = [
    # label, geometry, reference reading °C, in fit, pair
    ("D_045C", "direct21", 44.0, True, None),
    ("D_100C", "direct21", 98.7, True, None),
    ("D_200C", "direct21", 198.9, True, None),
    ("D_300C", "direct21", 299.0, True, None),
    ("D_400C", "direct21", 398.9, True, None),
    ("D_600C", "direct21", 598.8, True, None),
    ("D_600C_22in", "direct22", 598.7, False, None),
    ("D_640C_22in", "direct22", 638.7, True, None),
    ("D_100C_a", "direct21", 98.8, False, None),
    ("M_300C", "mirror51", 298.9, False, "D_300C"),
    ("M_600C", "mirror51", 598.7, False, "D_600C"),
]


@pytest.fixture(scope="module")
def session_file(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, float]]:
    root = tmp_path_factory.mktemp("bb")
    factory = _factory(root)
    truth = {**factory, "R1": 15300.0, "B": 1370.0, "O": -7700.0}
    start = datetime(2026, 10, 11, 16, 0, tzinfo=UTC)
    runs = []
    for i, (label, geometry, t_c, in_fit, pair) in enumerate(RUNS):
        when = start + timedelta(minutes=20 * i)
        run_id = f"{when:%Y-%m-%d_%H%M%S}_{label}"
        bundle = make_bundle(
            root / "bundles",
            run_id=run_id,
            started_utc=when,
            sample_id=label,
            material="IR-564 cavity blackbody",
            ir_frames=40,
            blackbody=_scene(factory, truth, label, geometry, t_c),
        )
        entry: dict[str, object] = {
            "label": label,
            "bundle": f"bundles/{bundle.name}",
            "view": "mirror" if label.startswith("M") else "direct",
            "setpoint_c": float(round(t_c)),
            "geometry": geometry,
            "in_fit": in_fit,
        }
        if pair:
            entry |= {"pair": pair, "aoi_deg": 51.0}
        runs.append(entry)
    path = root / "session.toml"
    path.write_text(
        tomli_w.dumps(
            {
                "name": "2026-10",
                "geometry": GEOMETRY,
                "reference_geometry": "direct21",
                "image_size_pair": ["D_600C", "D_600C_22in"],
                "runs": runs,
            }
        )
    )
    return path, truth


def test_one_recording_point(session_file: tuple[Path, dict[str, float]]) -> None:
    path, _ = session_file
    bundle = next((path.parent / "bundles").glob("*_D_300C"))
    run = Run.open(bundle)
    assert run.kind == "blackbody_calibration"
    point, factory = extract_point(run, "D_300C")
    assert point.reference_c == pytest.approx(299.0, abs=0.02)
    assert point.walls_c == pytest.approx(WALLS_C) and point.rh_percent == RH
    assert point.roi_temporal_sigma == 0.0  # no noise, every frame alike
    assert point.details["aperture_px"] == pytest.approx(34.0, abs=1.0)
    assert set(point.roi_other) == {0.2, 0.6}
    assert factory["R1"] == pytest.approx(16318.311, rel=1e-6)


def test_the_session_recovers_the_constants_and_the_mirror(
    session_file: tuple[Path, dict[str, float]], tmp_path: Path
) -> None:
    path, truth = session_file
    registry = tmp_path / "registry"
    shutil.copytree(BUILTIN, registry)
    before = {e.id: e.digest for e in Registry(registry).entries()}
    out = app_cal.blackbody(session_file=path, out_dir=tmp_path / "out", registry=registry)
    c = out.calibration
    assert c.fit.recommended == "3p"
    for key in ("R1", "B", "O"):
        assert c.response[key] == pytest.approx(truth[key], rel=5e-4), key
    assert c.fit.best.rms_kelvin < 0.05
    # The planted 0.06 % image-size loss plus the longer path's lower transmission.
    assert c.image_size_factor is not None and 0.0006 < c.image_size_factor < 0.0008
    corrected = next(s for s in c.fit.setpoints if s.label == "D_640C_22in")
    assert abs(c.fit.residual_kelvin(corrected)) < 0.05
    assert c.mirror is not None and c.mirror.rho == pytest.approx(RHO, rel=1e-3)
    assert [s.label for s in c.checks] == ["D_600C_22in", "D_100C_a"]
    names = sorted(f.name for f in out.files)
    assert names == [
        "blackbody_calibration_2026-10.json",
        "mirror_reflectance.csv",
        "runs.csv",
        "summary.md",
    ]
    # runs.csv reads back to the same calibration.
    again_session, again_points = cal.points_from_production(tmp_path / "out")
    again = cal.calibrate(again_session, again_points, c.factory)
    assert again.response == c.response

    # Two new entries; the old ones untouched; no existing run date moves.
    reg = Registry(registry)
    after = {e.id: e.digest for e in reg.entries()}
    assert {k: v for k, v in after.items() if k in before} == before
    new = sorted(set(after) - set(before))
    assert new == ["E40_49033158/2026-10-11_blackbody", "mirror/2026-10-11"]
    tomorrow = date.today() + timedelta(days=1)
    for entry_id in new:
        e = reg.get(entry_id).entry
        assert e.applies_from == tomorrow and e.measured_on == date(2026, 10, 11)
    cam = next(reg.get(i).entry for i in new if reg.get(i).entry.kind == "camera")
    assert isinstance(cam, CameraEntry) and cam.fitted == ("R1", "O", "B")
    mirror = next(reg.get(i).entry for i in new if reg.get(i).entry.kind == "mirror")
    assert isinstance(mirror, MirrorEntry) and mirror.rho == pytest.approx(RHO, rel=1e-3)
    assert reg.resolve(date.today()).camera.id == "E40_49033158/2026-10_blackbody"
    resolved = reg.resolve(tomorrow)
    assert resolved.camera.id == cam.id and resolved.problems()  # needs a new emissivity curve
    assert "calibrate emissivity" in out.notes[0]


def test_entries_are_never_overwritten(
    session_file: tuple[Path, dict[str, float]], tmp_path: Path
) -> None:
    path, _ = session_file
    registry = tmp_path / "registry"
    shutil.copytree(BUILTIN, registry)
    with pytest.raises(InstrumentError, match="never overwritten"):
        app_cal.blackbody(
            session_file=path,
            out_dir=tmp_path / "out",
            registry=registry,
            camera_id="E40_49033158/2026-10_blackbody",
        )
    with pytest.raises(CapaAnalyzeError, match="not written"):
        app_cal.blackbody(session_file=path, out_dir=tmp_path / "o2", registry=BUILTIN)
    with pytest.raises(CapaAnalyzeError, match="not a registry"):
        app_cal.blackbody(session_file=path, out_dir=tmp_path / "o3", registry=tmp_path / "x")


def test_a_run_that_is_not_a_blackbody_recording(tmp_path: Path) -> None:
    other = make_bundle(tmp_path / "b", ir_frames=5)
    bad = tmp_path / "bad.toml"
    run = {"label": "D_1", "bundle": str(other), "view": "direct", "setpoint_c": 100.0}
    bad.write_text(
        tomli_w.dumps(
            {
                "name": "x",
                "geometry": GEOMETRY,
                "reference_geometry": "direct21",
                "runs": [run | {"geometry": "direct21", "in_fit": True}],
            }
        )
    )
    with pytest.raises(CapaAnalyzeError, match="not a blackbody calibration"):
        app_cal.blackbody(session_file=bad, out_dir=tmp_path / "out")


def test_the_command(session_file: tuple[Path, dict[str, float]], tmp_path: Path) -> None:
    path, _ = session_file
    r = CliRunner().invoke(
        app, ["calibrate", "blackbody", str(path), "--out", str(tmp_path / "out"), "--json"]
    )
    assert r.exit_code == 0, r.output
    assert '"recommended": "3p"' in r.output
    r = CliRunner().invoke(app, ["calibrate", "blackbody", "--out", str(tmp_path / "o")])
    assert r.exit_code == 2 and "session file" in r.output
