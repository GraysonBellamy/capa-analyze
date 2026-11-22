"""The packed IR file on real bundles.

- RO-70's packed copy (``ir pack`` in the bundle, named by ``repack.json``)
  reads exactly as the original: frame index, header, profile verdict and
  every one of its 95 155 frames. The IR contracts then pass unchanged,
  because the pipeline sees the same arrays.
- The packed copy rebuilds the original byte for byte (its SHA-256 equals
  the seal entry).
- Opt-in, about 2 min per file: every local IR file packed to
  ``CAPA_ANALYZE_PACK_DIR`` (outside the bundles; not a RAM disk), checked
  against its seal and deleted, one at a time (``CAPA_ANALYZE_PACK_ALL=1``).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from capa_analyze.app import storage
from capa_analyze.bundle import Run
from capa_analyze.ir.sources import CsqRawSource, PackedSource
from capa_analyze.pipeline.sources import open_ir, packed_copy
from tests.integration.test_packed_reads import assert_same_frames


@pytest.fixture(scope="module")
def ro70_packed(ro70: Path) -> Path:
    run = Run.open(ro70)
    packed = packed_copy(run)
    if packed is None:
        pytest.skip("RO-70 has no packed copy (run capa-analyze ir pack on it)")
    return packed


def test_ro70_packed_copy_reads_as_the_original(ro70: Path, ro70_packed: Path) -> None:
    run = Run.open(ro70)
    if not run.camera("ir_cam0").container.is_file():  # type: ignore[union-attr]
        pytest.skip("RO-70's original was replaced; nothing to compare the packed read with")
    with open_ir(run) as raw, open_ir(run, packed=ro70_packed) as packed:
        assert isinstance(raw, CsqRawSource) and isinstance(packed, PackedSource)
        assert packed.index.n_physical == 95_155 and packed.index.n_timed == 95_154
        assert "factory_constants" in packed.capabilities
        assert_same_frames(packed, raw)


def test_ro70_packed_copy_restores_to_the_seal(ro70: Path, ro70_packed: Path) -> None:
    report = storage.verify_packed(ro70, packed=ro70_packed)
    assert report["ok"], report
    assert report["size"] == 14_954_965_420


def _ir_bundles(data: Path) -> list[Path]:
    return sorted({p.parent.parent for p in data.rglob("video/ir_cam0.csq")})


@pytest.mark.skipif(
    not os.environ.get("CAPA_ANALYZE_PACK_ALL"),
    reason="set CAPA_ANALYZE_PACK_ALL=1 and CAPA_ANALYZE_PACK_DIR to pack every local IR file",
)
def test_every_local_ir_file_packs_and_restores_to_its_seal() -> None:
    data = Path(os.environ["CAPA_ANALYZE_DATA"])
    folder = Path(os.environ["CAPA_ANALYZE_PACK_DIR"])
    bundles = _ir_bundles(data)
    assert bundles
    for bundle in bundles:
        outcome = storage.pack_ir(bundle, out_dir=folder)
        try:
            assert outcome.record["verification"]["result"] == "passed"
            assert outcome.record["original"]["size"] > 3 * outcome.record["packed"]["size"]
        finally:
            shutil.rmtree(outcome.packed.parent)
