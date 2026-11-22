"""The reader against RO-70. Expected values were measured on RO-70, and the counts and
frame times against the FLIR SDK (``tools/bench/sdk_vs_direct.py``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from capa_analyze.bundle import Run
from capa_analyze.ir.sources import FrameSource
from capa_analyze.methods.mass.despike import spike_mask
from capa_analyze.pipeline.sources import open_ir

WINDOWS = (
    "checklist",
    "purge_on",
    "purge_reach",
    "flush",
    "baseline",
    "move_on",
    "active",
    "move_off",
    "post",
    "purge_off",
)


@pytest.fixture(scope="module")
def run(ro70: Path) -> Run:
    return Run.open(ro70)


@pytest.fixture(scope="module")
def source(run: Run, tmp_path_factory: pytest.TempPathFactory) -> FrameSource:
    # The original, or its packed copy when the original was replaced.
    return open_ir(run, "ir_cam0", tmp_path_factory.mktemp("cache"))


def test_status(run: Run) -> None:
    health = run.health()
    assert health.state == "sealed, completed"
    assert health.can_process
    assert health.seal.missing == ()
    # Files the seal does not list: two photos, and the SQLite side files apart.
    assert health.seal.side_files == ("events.sqlite-shm", "events.sqlite-wal")
    assert sum(p.startswith("photos/") for p in health.seal.extra) == 2


def test_channels(run: Run) -> None:
    channels = {c.name: c for c in run.channels}
    assert len(channels) == 12
    assert sum(c.rows for c in channels.values()) == 226_507
    assert (channels["balance.mass"].rows, channels["balance.mass"].unit) == (159_534, "g")
    for name in ("contact_switch", "inner_wall_temperature", "outer_wall_temperature"):
        assert channels[name].rows == 9_572
    assert channels["contact_switch"].unit == "V"
    assert channels["balance.mass"].rate_hz == pytest.approx(50.0, rel=0.01)
    mass = run.role("mass")
    assert mass.status is not None
    assert float(np.mean(mass.status == "settling")) == pytest.approx(0.966, abs=0.0005)
    # The isolated +344 g balance glitches the production despike rule drops.
    spikes = spike_mask(mass.values)
    assert int(spikes.sum()) == 14
    assert bool(np.all(np.abs(mass.values[spikes] - 124) > 200))


def test_windows(run: Run) -> None:
    windows = run.windows
    assert windows.names == WINDOWS
    assert all(w.complete for w in windows)
    assert len(windows) == len(WINDOWS)
    active = windows["active"].duration_ns
    assert active is not None and active / 1e9 == pytest.approx(2700.0, abs=0.1)


def test_events_and_the_two_flagged(run: Run) -> None:
    log = run.events
    assert len(log) == 536
    assert len(log.of_kind("camera.stream_error")) == 502
    flagged = log.mismatched
    assert [e.kind for e in flagged] == ["camera.connected", "camera.preview_started"]
    for event in flagged:
        assert log.clock_offset_ns(event) / 1e9 == pytest.approx(-243.5, abs=0.05)
    assert all(abs(log.clock_offset_ns(e)) < 10_000_000 for e in log if e not in flagged)


def test_frames(source: FrameSource) -> None:
    idx = source.index
    assert idx.n_physical == 95_155
    assert idx.n_timed == 95_154
    assert idx.untimed.tolist() == [95_154]
    assert source.capabilities == {"counts", "factory_constants"}
    gaps = idx.gaps()
    assert len(gaps) == 11
    assert all(g.is_shutter for g in gaps)
    assert all(1.4e9 < g.duration_ns < 1.9e9 for g in gaps)
    codes = {q.code for q in source.qa}
    assert codes == set()  # one trailing frame and 11 shutter gaps are expected
    assert source.index.offsets[1] == 182_164
    assert set(np.diff(source.index.offsets[1:]).tolist()) == {157_164}


def test_stream_errors_sit_inside_the_gaps(run: Run, source: FrameSource) -> None:
    gaps = source.index.gaps()
    errors = run.events.of_kind("camera.stream_error")
    inside = [any(g.start_ns <= e.t_mono_ns <= g.end_ns for g in gaps) for e in errors]
    assert sum(inside) == len(errors)


def test_clock_matches_the_parquet(run: Run, source: FrameSource) -> None:
    cam = run.camera("ir_cam0")
    assert cam.frames_path is not None
    table = pl.read_parquet(cam.frames_path)
    timed = source.index.timed
    assert np.array_equal(source.index.t_ns[timed], table["t_mono_ns"].to_numpy())
    assert cam.frame_count == 95_154
