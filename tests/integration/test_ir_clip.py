"""IR clips as HDF5 and as .csq, from the original and from the packed copy."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from typer.testing import CliRunner

from capa_analyze.app import storage
from capa_analyze.bundle import Run
from capa_analyze.cli.main import app
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.ir_clip import clip_frames, write_clip
from capa_analyze.ir.index import walk
from capa_analyze.ir.sources import CsqRawSource
from capa_analyze.pipeline.sources import open_ir
from tests.conftest import BundleFactory


def test_clips_hold_the_windows_frames(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    bundle = bundle_factory(ir_frames=60, clock_gap=True)
    run = Run.open(bundle)
    with open_ir(run) as src:
        t = src.index.t_ns[src.index.timed] / 1e9
        start, end = float(t[10]), float(t[40])
        frames = clip_frames(src, start, end)
        assert frames.tolist() == src.index.timed[10:41].tolist()
        want = np.stack([src.counts(int(i)) for i in frames])

    h5 = write_clip(run, tmp_path / "a", start, end)
    with h5py.File(h5) as f:
        np.testing.assert_array_equal(f["counts"][...], want)
        np.testing.assert_array_equal(f["frame"][...], frames)
        assert f.attrs["run_id"] == run.run_id and f.attrs["source_file"] == "video/ir_cam0.csq"
        assert json.loads(f.attrs["constants"])["serial"] == "49033158"
        assert f["t_s"][0] == pytest.approx(start)

    csq = write_clip(run, tmp_path / "a", start, end, fmt="csq")
    layout = walk(csq)
    assert layout.n_records == frames.size and layout.tail_bytes == 0
    with CsqRawSource.open(csq) as clip:
        np.testing.assert_array_equal(np.stack([clip.counts(i) for i in range(frames.size)]), want)

    # From the packed copy: the same bytes.
    storage.pack_ir(bundle, replace=True)
    packed_csq = write_clip(Run.open(bundle), tmp_path / "b", start, end, fmt="csq")
    assert packed_csq.read_bytes() == csq.read_bytes()
    packed_h5 = write_clip(Run.open(bundle), tmp_path / "b", start, end)
    with h5py.File(packed_h5) as f:
        np.testing.assert_array_equal(f["counts"][...], want)


def test_clip_refusals_and_the_command(bundle: Path, tmp_path: Path) -> None:
    run = Run.open(bundle)
    with pytest.raises(CapaAnalyzeError, match="after its start"):
        write_clip(run, tmp_path, 20.0, 19.0)
    with pytest.raises(CapaAnalyzeError, match="no IR frame"):
        write_clip(run, tmp_path, 1000.0, 1001.0)
    with pytest.raises(CapaAnalyzeError, match="unknown clip format"):
        write_clip(run, tmp_path, 16.0, 18.0, fmt="mp4")
    r = CliRunner().invoke(
        app,
        [
            "ir",
            "clip",
            str(bundle),
            "--start",
            "16",
            "--end",
            "18",
            "--out",
            str(tmp_path),
            "--to",
            "csq",
        ],
    )
    assert r.exit_code == 0 and r.output.strip().endswith(".csq")
