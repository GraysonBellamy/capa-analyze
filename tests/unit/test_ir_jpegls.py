"""The Atlas-compressed reader on synthetic JPEG-LS records."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from capa_analyze.app import capabilities, storage
from capa_analyze.bundle import Run
from capa_analyze.core.errors import IrFormatError, MissingCapabilityError
from capa_analyze.core.quality import QaCode
from capa_analyze.ir import index
from capa_analyze.ir.sources import CsqJpegLsSource, CsqRawSource
from capa_analyze.pipeline.sources import open_ir
from capa_analyze.testing import make_bundle
from tests.conftest import BundleFactory


@pytest.fixture
def pair(bundle_factory: BundleFactory, tmp_path: Path) -> tuple[Path, Path]:
    """The same synthetic run with plain and with JPEG-LS counts."""
    plain = bundle_factory(clock_gap=True, ir_frames=50)
    other = tmp_path / "compressed"
    other.mkdir()
    compressed = make_bundle(other, clock_gap=True, ir_frames=50, compressed_ir=True)
    return plain, compressed


def test_compressed_counts_equal_the_plain_ones(pair: tuple[Path, Path]) -> None:
    plain, compressed = pair
    assert (compressed / "video/ir_cam0.csq").stat().st_size < (
        plain / "video/ir_cam0.csq"
    ).stat().st_size
    with open_ir(Run.open(plain)) as a, open_ir(Run.open(compressed)) as b:
        assert isinstance(a, CsqRawSource) and isinstance(b, CsqJpegLsSource)
        for name in ("clock_row", "t_ns", "counter"):
            assert np.array_equal(getattr(a.index, name), getattr(b.index, name))
        n = a.index.n_physical
        for got, want in zip(b.blocks(range(n), 16), a.blocks(range(n), 16), strict=True):
            assert np.array_equal(got, want)
        assert b.camera_header(n - 1) == a.camera_header(n - 1)
        assert b.header == a.header


def test_a_compressed_recording_opens_as_counts_only(pair: tuple[Path, Path]) -> None:
    _, compressed = pair
    with open_ir(Run.open(compressed)) as src:
        assert src.capabilities == frozenset({"counts"})
        (item,) = [q for q in src.qa if q.code == QaCode.IR_PROFILE_UNQUALIFIED]
        assert "compression is True" in item.message


def test_the_raw_reader_and_the_packer_refuse_compressed_files(
    pair: tuple[Path, Path],
) -> None:
    _, compressed = pair
    csq = compressed / "video/ir_cam0.csq"
    assert index.first_record_compressed(csq)
    assert not index.first_record_compressed(pair[0] / "video/ir_cam0.csq")
    with pytest.raises(IrFormatError, match="compressed"):
        CsqRawSource.open(csq)
    with pytest.raises(IrFormatError, match="compressed"):
        storage.pack_ir(compressed)


def test_the_frame_index_cache_keeps_the_stream_lengths(
    pair: tuple[Path, Path], tmp_path: Path
) -> None:
    csq = pair[1] / "video/ir_cam0.csq"
    walked = index.walk_cached(csq, tmp_path / "cache", compressed=True)
    assert walked.payload_lengths is not None
    cached = index.load_layout(
        csq, tmp_path / "cache", index.default_cache_key(csq), compressed=True
    )
    assert cached is not None and cached.payload_lengths is not None
    assert np.array_equal(cached.payload_lengths, walked.payload_lengths)
    # A cache entry walked one way is not used for the other.
    assert index.load_layout(csq, tmp_path / "cache", index.default_cache_key(csq)) is None


def test_a_damaged_stream_is_reported(pair: tuple[Path, Path]) -> None:
    csq = pair[1] / "video/ir_cam0.csq"
    layout = index.walk(csq, compressed=True)
    with csq.open("r+b") as fh:
        fh.seek(int(layout.pixel_offsets[3]))
        fh.write(b"\x00\x00\x00\x00")
    with CsqJpegLsSource.open(csq) as src:
        with pytest.raises(IrFormatError, match="not a JPEG-LS stream"):
            src.counts(3)
        src.counts(4)


def test_without_imagecodecs_the_message_names_the_extra(
    pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__

    def no_codecs(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "imagecodecs":
            raise ImportError("no imagecodecs")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_codecs)
    with pytest.raises(MissingCapabilityError, match=r"capa-analyze\[jpegls\]"):
        open_ir(Run.open(pair[1]))


def test_the_capability_row() -> None:
    row = next(c for c in capabilities.detect() if c.name == "jpegls")
    assert row.modules == ("imagecodecs",) and row.available
