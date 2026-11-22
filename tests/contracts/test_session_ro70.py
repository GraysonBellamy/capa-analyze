"""A full session on RO-70 leaves the bundle as it was.

Files up to 1 GB are hashed before and after. The two camera files (15 GB and
7.6 GB) are compared by size, modification time and status-change time, which
any write would change; hashing them twice would read 45 GB.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from capa_analyze.app.jobs import JobState
from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.testing.snapshot import differences, snapshot

HASH_LIMIT = 1 << 30


class _Recorder:
    def __init__(self) -> None:
        self.result: dict[str, Any] | None = None
        self.failure: str | None = None
        self.done = threading.Event()

    def job_progress(self, done: int, total: int, message: str) -> None:
        pass

    def job_finished(self, result: dict[str, Any]) -> None:
        self.result = result
        self.done.set()

    def job_failed(self, message: str, detail: str) -> None:
        self.failure = f"{message}\n{detail}"
        self.done.set()

    def job_cancelled(self) -> None:
        self.done.set()


def test_full_session_leaves_ro70_unchanged(ro70: Path, tmp_path: Path) -> None:
    before = snapshot(ro70, hash_limit=HASH_LIMIT)
    session = Session(Settings(tmp_path / "user/data", tmp_path / "user/cache"))

    started = time.perf_counter()
    run = session.open_bundle(ro70)
    source = session.open_ir()
    first_frame = source.counts(int(source.index.timed[0]))
    opened_s = time.perf_counter() - started
    assert first_frame.shape == (240, 320)
    print(f"\nopen to first frame (index not cached): {opened_s:.2f} s")

    for frame in (5752, 5753, 65218, 95153, 95154):
        assert source.counts(frame).dtype == np.uint16
    session.set_roi(EllipseRoi(cx=159.5, cy=119.5, a=70.0, b=70.0))
    session.create_project(tmp_path / "project")
    recorder = _Recorder()
    started = time.perf_counter()
    handle = session.apply(recorder)
    assert handle.wait(1800) is JobState.FINISHED, recorder.failure
    print(f"region counts over every timed frame: {time.perf_counter() - started:.1f} s")
    assert recorder.result is not None and recorder.result["frames"] == 95_154

    assert len(run.role("mass")) == 159_534
    files = session.export_as(tmp_path / "exports", ["results", "ir_frames"], ["parquet"])
    frames = pl.read_parquet(next(p for p in files if p.name.endswith("_ir_frames.parquet")))
    assert frames.height == 95_154
    assert frames["Frame"][0] == 0 and frames["Frame"][-1] == 95153
    session.close()
    assert run.identity.seal_digest is not None

    assert differences(before, snapshot(ro70, hash_limit=HASH_LIMIT)) == []
