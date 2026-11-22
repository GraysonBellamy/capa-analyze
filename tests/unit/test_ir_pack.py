"""The packed IR file format: an exact round trip of every byte."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from capa_analyze.core.errors import IrFormatError, JobCancelledError
from capa_analyze.ir import pack
from capa_analyze.ir.index import walk
from capa_analyze.testing.csq import write_csq

H, W = 24, 32


def _write(path: Path, n: int, *, tail: bytes = b"", seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = rng.integers(9000, 20000, (H, W)).astype(np.uint16)

    def counts(i: int) -> np.ndarray:
        if i % 5 == 4:  # saturated frames and big jumps still round-trip
            return np.full((H, W), 65535, np.uint16)
        return (base.astype(np.int64) + rng.integers(-6, 7, (H, W))).astype(np.uint16)

    write_csq(path, n, counts, [65_530 + i for i in range(n)], [1.7e9 + i / 30 for i in range(n)])
    if tail:
        with path.open("ab") as fh:
            fh.write(tail)
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("n", "tail"), [(1, b""), (2, b""), (32, b""), (33, b"FFF\x00cut"), (70, b"")]
)
def test_round_trip_is_byte_exact(tmp_path: Path, n: int, tail: bytes) -> None:
    src = _write(tmp_path / "a.csq", n, tail=tail)
    layout = walk(src)
    out = tmp_path / "a.irpack.h5"
    assert pack.pack(src, out, layout) == _sha(src)
    with pack.PackedFile(out) as pf:
        assert pf.info.source_size == src.stat().st_size
        assert pf.info.source_sha256 == _sha(src)
        digest, size = pf.restore()
        assert (digest, size) == (_sha(src), src.stat().st_size)
        rebuilt = tmp_path / "b.csq"
        with rebuilt.open("wb") as sink:
            pf.restore(sink)
        assert rebuilt.read_bytes() == src.read_bytes()


def test_layout_counts_and_headers_match_the_original(tmp_path: Path) -> None:
    src = _write(tmp_path / "a.csq", 40, tail=b"xyz")
    layout = walk(src)
    out = tmp_path / "a.irpack.h5"
    pack.pack(src, out, layout)
    raw = src.read_bytes()
    with pack.PackedFile(out) as pf:
        got = pf.layout()
        for name in ("record_offsets", "pixel_offsets", "counters"):
            assert np.array_equal(getattr(got, name), getattr(layout, name))
        assert (got.file_size, got.width, got.height) == (layout.file_size, W, H)
        assert (got.tail_bytes, got.tail_error) == (layout.tail_bytes, layout.tail_error)
        assert (got.creator, got.version, got.raw_subtype) == (
            layout.creator,
            layout.version,
            layout.raw_subtype,
        )
        for i in (0, 1, 31, 32, 39):
            start = int(layout.pixel_offsets[i])
            want = np.frombuffer(raw[start : start + H * W * 2], dtype="<u2").reshape(H, W)
            assert np.array_equal(pf.counts(i), want)
            assert pf.raw_header(i).counter == (65_530 + i) % 65_536
            cam = pf.camera_header(i)
            assert cam is not None and cam.serial == "49033158"
            assert cam.frame_time_s == pytest.approx(1.7e9 + i / 30, abs=1e-3)


def test_the_files_attributes_and_compression(tmp_path: Path) -> None:
    src = _write(tmp_path / "a.csq", 64)
    out = tmp_path / "a.irpack.h5"
    pack.pack(src, out, walk(src), tool="capa-analyze test")
    with h5py.File(out, "r") as f:
        assert f.attrs["format"] == pack.FORMAT
        assert f.attrs["format_version"] == pack.FORMAT_VERSION
        assert f.attrs["tool"] == "capa-analyze test"
        assert f["counts"].chunks == (32, H, W)
        assert f["counts"].fletcher32 and f["record_bytes"].fletcher32
        # Everything but the counts: the frame time and counter change, the rest is the template.
        assert f["record_bytes"].id.get_storage_size() < 20_000
    info = pack.read_info(out)
    assert info.frames == 64 and info.ratio > 1.0


def test_a_file_that_is_not_packed_is_refused(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f.attrs["format"] = "something else"
    with pytest.raises(IrFormatError, match="not a packed IR file"):
        pack.PackedFile(tmp_path / "x.h5")
    (tmp_path / "y.h5").write_bytes(b"not hdf5")
    with pytest.raises(IrFormatError, match="HDF5"):
        pack.PackedFile(tmp_path / "y.h5")


def test_a_source_that_changed_is_refused(tmp_path: Path) -> None:
    src = _write(tmp_path / "a.csq", 4)
    layout = walk(src)
    with src.open("ab") as fh:
        fh.write(b"more")
    with pytest.raises(IrFormatError, match="changed size"):
        pack.pack(src, tmp_path / "a.irpack.h5", layout)


def test_cancel_and_progress(tmp_path: Path) -> None:
    src = _write(tmp_path / "a.csq", 70)
    seen: list[tuple[int, int]] = []
    with pytest.raises(JobCancelledError):
        pack.pack(
            src,
            tmp_path / "a.irpack.h5",
            walk(src),
            progress=lambda d, t: seen.append((d, t)),
            cancelled=lambda: len(seen) >= 2,
        )
    assert seen[0][1] == src.stat().st_size and seen[1][0] > seen[0][0]


def test_damaged_counts_do_not_restore_silently(tmp_path: Path) -> None:
    src = _write(tmp_path / "a.csq", 64, seed=3)
    out = tmp_path / "a.irpack.h5"
    pack.pack(src, out, walk(src))
    with h5py.File(out, "r") as f:
        offset = f["counts"].id.get_chunk_info(1).byte_offset
    data = bytearray(out.read_bytes())
    data[offset + 40] ^= 0xFF
    out.write_bytes(bytes(data))
    with pack.PackedFile(out) as pf, pytest.raises(OSError):
        pf.restore()


def test_names_and_space() -> None:
    assert pack.packed_name("ir_cam0.csq") == "ir_cam0.irpack.h5"
    assert pack.estimate_packed_size(15_000_000_000) > 7_500_000_000


def test_the_documented_restore_works_without_capa_analyze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = Path(__file__).parents[2] / "docs/reference/ir-pack.md"
    snippet = re.search(
        r"Rebuilding the original without capa-analyze:\n\n```python\n(.*?)```",
        doc.read_text(encoding="utf-8"),
        re.S,
    )
    assert snippet is not None
    src = _write(tmp_path / "src.csq", 33, tail=b"FFF\x00cut")
    pack.pack(src, tmp_path / "ir_cam0.irpack.h5", walk(src))
    monkeypatch.chdir(tmp_path)
    exec(snippet.group(1), {})
    assert (tmp_path / "ir_cam0.csq").read_bytes() == src.read_bytes()
