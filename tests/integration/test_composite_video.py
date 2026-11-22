"""The composite video: streams placed by their clock rows, the IR cube, the exporter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export import export_run
from capa_analyze.export.video import VideoSettings, render_video
from capa_analyze.pipeline.ir_cube import (
    OFFSET_K,
    SCALE_K,
    IrCube,
    choose_frames,
    encode,
    load_or_build,
)
from capa_analyze.pipeline.process import PRODUCT, process_run
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project import Project
from capa_analyze.testing import make_bundle, video_colour

av = pytest.importorskip("av")

INTERVAL = 0.1037
"""Clock spacing of the synthetic visible video: not a nominal rate on purpose."""


def test_choose_frames_and_encoding() -> None:
    t = np.array([0.0, 0.1, 0.35, 0.4, 0.9, 1.6])
    f = np.arange(6, dtype=np.int64) + 100
    frames, times = choose_frames(f, t, 2.0)
    # Steps at 0, 0.5, 1.0, 1.5: the frame at or before each, no repeats.
    assert frames.tolist() == [100, 103, 104]
    assert times.tolist() == [0.0, 0.4, 0.9]
    steps = encode(np.array([[300.0, np.nan], [OFFSET_K - 1, 1500.0]]))
    assert steps[0, 1] == 0 and steps[1, 0] == 1  # NaN to "no value"; below range clipped
    cube = IrCube(np.array([0.0]), np.array([1]), steps[None], 2)
    k = cube.kelvin(0)
    assert abs(k[0, 0] - 300.0) <= SCALE_K / 2 and np.isnan(k[0, 1])
    assert cube.at(-1.0) is None and cube.at(0.2) == 0


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Project, Run, Revision]:
    root = tmp_path_factory.mktemp("video")
    run = Run.open(
        make_bundle(
            root / "bundles",
            ir_frames=320,
            real_video=True,
            video_frames=500,
            video_start_s=5.0,
            video_interval_s=INTERVAL,
        )
    )
    project = Project.create(root / "project")
    project.add(run)
    revision = process_run(
        run,
        resolve(
            run_settings={
                "ir.uncertainty.method": "gum",
                "ir.radiometry.background.provider": "fraction_table",
            }
        ),
        project.revisions(run.run_id),
        project.products(run.run_id),
        cache_dir=project.cache_dir,
        threads=2,
    )
    return project, run, revision


def test_cube_agrees_with_the_retrieval(processed: tuple[Project, Run, Revision]) -> None:
    project, run, revision = processed
    cube = load_or_build(run, revision, project.cache_dir)
    assert list((project.cache_dir / "ir_cube").glob("*.npz"))  # kept for the next render
    again = load_or_build(run, revision, project.cache_dir)
    assert np.array_equal(again.steps, cube.steps)
    frames = revision.table(PRODUCT)
    t = frames["time_s"].to_numpy()
    assert len(cube) == pytest.approx((t.max() - t.min()) * 2, abs=2)
    # The disc is uniform: the cube's image at its centre is the curve's temperature.
    region = revision.json("summary.json")["region"]["roi"]
    i = len(cube) // 2
    row = frames.filter(frames["frame"] == int(cube.frame[i])).row(0, named=True)
    centre = cube.kelvin(i)[round(region["cy"] / 2), round(region["cx"] / 2)]
    assert abs(float(centre) - row["t_back_k"]) < 1.0


def test_frames_follow_their_clock_rows(
    processed: tuple[Project, Run, Revision], tmp_path: Path
) -> None:
    project, run, revision = processed
    origin = revision.manifest["exposure_origin_ns"] / 1e9
    settings = VideoSettings(start_s=-14.0, end_s=6.0, fps=5.0)
    out = tmp_path / "composite.mp4"
    sync = render_video(run, revision, out, settings, cache_dir=project.cache_dir)
    assert sync["frames"] == 101 and sync["ir_images"] > 0
    clock_t = 5.0 + INTERVAL * np.arange(500) - origin  # the clock rows, in test time
    with av.open(str(out)) as container:
        decoded = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert len(decoded) == 101
    assert decoded[0].shape == (1080, 1920, 3)
    checked = 0
    for j, image in enumerate(decoded):
        tau = -14.0 + j * 0.2
        k = int(np.searchsorted(clock_t, tau + 1e-9, side="right")) - 1
        pixel = image[300, 600].astype(int)
        if k < 0:
            assert pixel.max() < 30  # before the first visible frame: black
            continue
        expected = np.array(video_colour(k))
        assert np.abs(pixel - expected).max() <= 30, (j, k, pixel, expected)
        checked += 1
    assert checked >= 85  # the window opens about 2.4 s before the first visible frame


def test_exporter(processed: tuple[Project, Run, Revision], tmp_path: Path) -> None:
    _, run, revision = processed
    with pytest.raises(CapaAnalyzeError, match="open the run"):
        export_run(None, revision, tmp_path, [], [], ["video"])
    files = export_run(run, revision, tmp_path, [], [], ["video"])
    assert [f.name for f in files] == [
        f"{run.run_id}_video.mp4",
        f"{run.run_id}_video.mp4.provenance.json",
    ]
    prov = json.loads(files[1].read_text())
    assert prov["revision"] == revision.rev_id and prov["sync"]["start_s"] == -10.0
    assert not list(tmp_path.glob("*.partial*"))


def test_ir_maps_and_radial_profile(
    processed: tuple[Project, Run, Revision], tmp_path: Path
) -> None:
    from capa_analyze.export.ir_maps import radial_profile

    _, run, revision = processed
    with pytest.raises(CapaAnalyzeError, match="open the run"):
        export_run(None, revision, tmp_path, [], [], ["ir_maps"])
    files = export_run(run, revision, tmp_path, [], [], ["ir_maps"])
    names = {f.name for f in files}
    assert f"{run.run_id}_ir_map_start_0s.csv" in names
    assert any(
        n.startswith(f"{run.run_id}_ir_map_peak_temperature_") and n.endswith(".png") for n in names
    )
    assert f"{run.run_id}_ir_radial.csv" in names
    image = np.loadtxt(tmp_path / f"{run.run_id}_ir_map_start_0s.csv", delimiter=",")
    assert image.shape == (240, 320)
    # The map's centre is the curve's temperature at that frame (a uniform disc).
    prov = json.loads((tmp_path / f"{run.run_id}_ir_map_start_0s.csv.provenance.json").read_text())
    frames = revision.table(PRODUCT)
    row = frames.filter(frames["frame"] == prov["frame"]).row(0, named=True)
    roi = revision.json("summary.json")["region"]["roi"]
    assert abs(image[round(roi["cy"]), round(roi["cx"])] - row["t_back_k"]) < 1.0
    profile = __import__("polars").read_csv(tmp_path / f"{run.run_id}_ir_radial.csv")
    assert profile.columns[:2] == ["Radius (px)", "Pixels"] and profile.width == 2 + 4

    rings, means, counts = radial_profile(np.full((5, 5), 7.0), 2.0, 2.0, 3.0)
    assert rings.tolist() == [0.5, 1.5, 2.5] and counts.tolist() == [1, 8, 16]
    assert np.allclose(means, 7.0)


def test_export_command_window(processed: tuple[Project, Run, Revision], tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from capa_analyze.cli.main import app

    project, run, revision = processed
    store = project.revisions(run.run_id)
    if store.current() != revision.rev_id:
        store.accept(revision.rev_id, store.current())
    result = CliRunner().invoke(
        app,
        [
            "export",
            run.run_id,
            "-p",
            str(project.root),
            "--also",
            "video",
            "--video-start",
            "-2",
            "--video-end",
            "2",
            "--video-speed",
            "2",
            "--out",
            str(tmp_path),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    prov = json.loads((tmp_path / f"{run.run_id}_video.mp4.provenance.json").read_text())
    sync = prov["sync"]
    assert (sync["start_s"], sync["end_s"], sync["settings"]["speed"]) == (-2.0, 2.0, 2.0)
    assert sync["frames"] == 61  # 4 s of test time at 2× speed and 30 frames/s, both ends
