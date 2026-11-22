"""Reading a run from its packed IR file gives what the original gives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from capa_analyze.app import storage
from capa_analyze.bundle import Run
from capa_analyze.core.errors import BundleFileMissingError
from capa_analyze.ir.sources import CsqRawSource, FrameSource, PackedSource
from capa_analyze.pipeline.process import process_run
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.sources import open_ir, packed_copy
from capa_analyze.project import Project
from capa_analyze.testing import make_bundle
from tests.conftest import BundleFactory


def assert_same_frames(a: FrameSource, b: FrameSource) -> None:
    """Index, header, profile verdict and every frame's counts are equal."""
    for name in ("offsets", "clock_row", "t_ns", "counter"):
        assert np.array_equal(getattr(a.index, name), getattr(b.index, name)), name
    assert a.shape == b.shape and a.header == b.header
    assert a.capabilities == b.capabilities
    assert [(q.code, q.message) for q in a.qa] == [(q.code, q.message) for q in b.qa]
    n = a.index.n_physical
    for got, want in zip(a.blocks(range(n), 32), b.blocks(range(n), 32), strict=True):
        assert np.array_equal(got, want)
    for frame in (n - 1, 0, n // 2, 1):  # out of order
        assert np.array_equal(a.counts(frame), b.counts(frame))
        assert a.camera_header(frame) == b.camera_header(frame)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"clock_gap": True, "trailing_frame_without_clock": True},
        {"truncated_tail": True},
        {"sidecar": {"compression": True}},
    ],
)
def test_packed_source_equals_the_raw_source(
    bundle_factory: BundleFactory, changes: dict[str, object]
) -> None:
    bundle = bundle_factory(ir_frames=70, **changes)
    storage.pack_ir(bundle)
    run = Run.open(bundle)
    with open_ir(run) as raw, open_ir(run, packed=packed_copy(run)) as packed:
        assert isinstance(raw, CsqRawSource) and isinstance(packed, PackedSource)
        assert_same_frames(packed, raw)


def test_open_ir_reads_the_packed_copy_once_the_original_is_replaced(bundle: Path) -> None:
    storage.pack_ir(bundle, replace=True)
    with open_ir(Run.open(bundle)) as src:
        assert isinstance(src, PackedSource)
    (bundle / "video/ir_cam0.irpack.h5").unlink()
    with pytest.raises(BundleFileMissingError, match="missing"):
        open_ir(Run.open(bundle))


def test_processing_from_the_packed_copy_gives_the_same_products(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path / "bundles", ir_frames=320)
    results = []
    for label in ("raw", "packed"):
        if label == "packed":
            storage.pack_ir(bundle, replace=True)
        run = Run.open(bundle)
        project = Project.create(tmp_path / label)
        project.add(run)
        rev = process_run(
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
        )
        results.append(rev)
    raw, packed = (pl.read_parquet(r.path / "product_1s.parquet") for r in results)
    assert raw.equals(packed, null_equal=True)
    assert raw["tc_back_1_k"].is_not_null().sum() > 0
    frames = [pl.read_parquet(r.path / "product_frames.parquet") for r in results]
    assert frames[0].equals(frames[1], null_equal=True)
