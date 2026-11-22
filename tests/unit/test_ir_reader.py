from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.core.errors import IrFormatError
from capa_analyze.core.quality import QaCode, Severity
from capa_analyze.ir import fff, index
from capa_analyze.ir.sources import CsqRawSource
from capa_analyze.testing import BundleSpec, field_counts, ir_clock_s
from capa_analyze.testing.csq import record, write_csq
from capa_analyze.testing.snapshot import differences, snapshot
from tests.conftest import BundleFactory


def _open(bundle: Path, cache: Path | None = None) -> CsqRawSource:
    cam = Run.open(bundle).camera("ir_cam0")
    clock = cam.clock()
    assert cam.container is not None
    return CsqRawSource.open(
        cam.container,
        (clock.frame_idx, clock.t_ns),
        sidecar=cam.meta(),
        camera=cam.name,
        cache_dir=cache,
    )


class TestRecords:
    def test_parse_one_record(self) -> None:
        counts = field_counts(BundleSpec(), 3)
        buf = record(counts, 517, 1_767_614_400.25, first=False, frame_count=0)
        header = fff.parse_header(buf[:64])
        assert (header.creator, header.version) == ("UVC_ATLAS", 101)
        assert (header.directory_offset, header.entries) == (64, 31)
        entries = fff.parse_directory(buf[64 : 64 + 31 * 32], 31)
        assert [(e.type, e.subtype) for e in entries] == [(0x20, 0), (1, 2)]
        raw = next(e for e in entries if e.type == 1)
        rh = fff.parse_raw_header(buf[raw.offset : raw.offset + 32])
        assert (rh.byte_order, rh.width, rh.height, rh.counter) == (2, 320, 240, 517)
        info = next(e for e in entries if e.type == 0x20)
        cam = fff.parse_camera_info(buf[info.offset : info.end])
        assert (cam.model, cam.serial, cam.lens) == ("FLIR E40", "49033158", "FOL18")
        assert cam.r1 == pytest.approx(16318.311) and cam.o == -7814
        assert cam.range_min_k == pytest.approx(273.15) and cam.frame_time_s == 1_767_614_400.25
        assert len(buf) == 157_164

    def test_bad_records_are_refused(self) -> None:
        with pytest.raises(IrFormatError, match="FFF"):
            fff.parse_header(b"XXXX" + bytes(60))
        with pytest.raises(IrFormatError, match="entries"):
            fff.parse_header(b"FFF\x00" + bytes(60))


class TestWalk:
    def test_first_record_is_longer_and_spacing_is_not_assumed(self, bundle: Path) -> None:
        layout = index.walk(bundle / "video/ir_cam0.csq")
        assert layout.n_records == 40
        assert layout.record_offsets[:3].tolist() == [0, 182_164, 182_164 + 157_164]
        assert layout.pixel_offsets[0] == 28_532 + 32
        assert layout.counters[:3].tolist() == [2, 3, 4]
        assert layout.tail_bytes == 0 and layout.tail_error is None

    def test_irregular_spacing(self, tmp_path: Path) -> None:
        # Frames of two sizes in one file: a reader that assumed the spacing
        # would read the wrong bytes.
        path = tmp_path / "mixed.csq"
        a = record(np.full((240, 320), 7, np.uint16), 1, 0.0, first=True, frame_count=3)
        b = record(np.full((240, 320), 8, np.uint16), 2, 0.0, first=False, frame_count=0)
        path.write_bytes(a + b + a)
        layout = index.walk(path)
        assert layout.record_offsets.tolist() == [0, len(a), len(a) + len(b)]

    def test_truncated_tail_keeps_the_frames_before(self, bundle_factory: BundleFactory) -> None:
        src = _open(bundle_factory(truncated_tail=True))
        assert src.index.n_physical == 39
        item = next(q for q in src.qa if q.code == QaCode.IR_TRUNCATED_RECORD)
        assert item.severity is Severity.WARNING
        src.close()

    def test_compressed_payload_is_refused(self, tmp_path: Path) -> None:
        buf = bytearray(record(np.zeros((240, 320), np.uint16), 1, 0.0, first=False, frame_count=0))
        # Shrink the raw entry's length, as a compressed frame would have.
        raw_entry = 64 + 32
        buf[raw_entry + 16 : raw_entry + 20] = (1000).to_bytes(4, "big")
        path = tmp_path / "compressed.csq"
        path.write_bytes(bytes(buf))
        with pytest.raises(IrFormatError, match="compressed"):
            index.walk(path)

    def test_not_an_ir_file(self, tmp_path: Path) -> None:
        path = tmp_path / "x.csq"
        path.write_bytes(b"\x00" * 5000)
        with pytest.raises(IrFormatError):
            index.walk(path)


class TestSource:
    def test_counts_are_the_written_field(self, bundle: Path) -> None:
        spec = BundleSpec()
        with _open(bundle) as src:
            assert src.shape == (240, 320)
            for frame in (0, 1, 17, 39):
                assert np.array_equal(src.counts(frame), field_counts(spec, frame))
            stacked = np.concatenate(list(src.blocks(range(40), size=16)))
            assert stacked.shape == (40, 240, 320)
            assert np.array_equal(stacked[25], field_counts(spec, 25))
            assert src.index.n_timed == 40
            t = src.index.t_ns[src.index.timed]
            assert np.array_equal(t, np.rint(ir_clock_s(spec) * 1e9).astype(np.int64))
            assert src.capabilities == {"counts", "factory_constants"}
            assert src.qa == ()
            header = src.camera_header(5)
            assert header is not None and header.model == "FLIR E40"
            with pytest.raises(IndexError):
                src.counts(40)

    def test_trailing_frame_without_clock(self, bundle_factory: BundleFactory) -> None:
        with _open(bundle_factory(trailing_frame_without_clock=True)) as src:
            assert (src.index.n_physical, src.index.n_timed) == (40, 39)
            assert src.index.untimed.tolist() == [39]
            assert src.qa == ()  # one frame after the last clock row is expected
            assert np.array_equal(src.counts(39), field_counts(BundleSpec(), 39))

    @pytest.mark.parametrize(
        ("rows", "expected"),
        [
            (list(range(35)), "the frame clock ends 5 frames before the file"),
            ([*range(10), *range(11, 40)], "inside the record"),
        ],
    )
    def test_unexpected_frames_without_clock(
        self, bundle: Path, rows: list[int], expected: str
    ) -> None:
        layout = index.walk(bundle / "video/ir_cam0.csq")
        frame_idx = np.array(rows, dtype=np.int64)
        _, qa = index.join_clock(layout, frame_idx, frame_idx * 33_000_000)
        item = next(q for q in qa if q.code == QaCode.IR_FRAMES_WITHOUT_CLOCK)
        assert item.severity is Severity.WARNING and expected in item.message

    @pytest.mark.parametrize("counter_start", [2, 65_530])
    def test_clock_gap_is_a_shutter_event(
        self, bundle_factory: BundleFactory, counter_start: int
    ) -> None:
        with _open(bundle_factory(clock_gap=True, counter_start=counter_start)) as src:
            (gap,) = src.index.gaps()
            assert (gap.before_frame, gap.after_frame) == (19, 20)
            assert gap.counter_jump == 45 and gap.is_shutter
            assert gap.duration_ns == pytest.approx(1.6e9, abs=1)
            assert src.qa == ()  # shutter recalibrations are expected, not reported

    def test_gap_without_counter_jump_is_a_warning(self, bundle: Path) -> None:
        layout = index.walk(bundle / "video/ir_cam0.csq")
        frame_idx = np.arange(40, dtype=np.int64)
        t = frame_idx * 33_000_000
        t[25:] += 900_000_000  # the clock stalls; the counter does not jump
        _, qa = index.join_clock(layout, frame_idx, t)
        item = next(q for q in qa if q.code == QaCode.IR_CLOCK_GAPS)
        assert item.severity is Severity.WARNING and "after frame 24" in item.message

    def test_counter_jump_without_clock_gap_is_flagged(self, tmp_path: Path) -> None:
        path = tmp_path / "x.csq"
        counters = [1, 2, 3, 50, 51]
        write_csq(path, 5, lambda i: np.zeros((24, 32), np.uint16), counters, [0.0] * 5)
        layout = index.walk(path)
        t = np.arange(5, dtype=np.int64) * 33_000_000
        _, qa = index.join_clock(layout, np.arange(5, dtype=np.int64), t)
        item = next(q for q in qa if q.code == QaCode.IR_COUNTER_MISMATCH)
        assert "after frame 2" in item.message

    def test_clock_rows_beyond_the_file(self, bundle: Path) -> None:
        layout = index.walk(bundle / "video/ir_cam0.csq")
        frame_idx = np.arange(42, dtype=np.int64)
        idx, qa = index.join_clock(layout, frame_idx, frame_idx * 100_000_000)
        assert idx.n_timed == 40
        assert any(q.code == QaCode.IR_CLOCK_ROWS_WITHOUT_FRAME for q in qa)

    def test_a_record_changed_after_indexing_is_refused(self, bundle: Path) -> None:
        with _open(bundle) as src:
            offset = int(src.layout.record_offsets[3])
        with (bundle / "video/ir_cam0.csq").open("r+b") as fh:
            fh.seek(offset)
            fh.write(b"XXXX")
        layout = index.walk(bundle / "video/ir_cam0.csq")
        assert layout.n_records == 3  # the walk stops at the damaged record


class TestProfile:
    def test_other_frame_size_opens_as_counts_only(self, bundle_factory: BundleFactory) -> None:
        with _open(bundle_factory(width=64, height=48)) as src:
            assert src.capabilities == {"counts"}
            item = next(q for q in src.qa if q.code == QaCode.IR_PROFILE_UNQUALIFIED)
            assert "frame size is 64×48" in item.message
            assert np.array_equal(src.counts(2), field_counts(BundleSpec(width=64, height=48), 2))

    @pytest.mark.parametrize(
        ("changes", "expected"),
        [
            ({"sidecar": {"compression": True}}, "compression is True"),
            ({"sidecar": {"atlas_version": "2.20.0"}}, "Atlas version is '2.20.0'"),
            ({"camera_values": {"range_max": 1773.15}}, "range block is 0 to 1500 °C"),
            ({"camera_values": {"serial": "12345"}}, "camera serial is '12345'"),
        ],
    )
    def test_differences_are_named(
        self, bundle_factory: BundleFactory, changes: dict[str, object], expected: str
    ) -> None:
        with _open(bundle_factory(**changes)) as src:
            assert src.capabilities == {"counts"}
            assert expected in src.qa[-1].message


class TestCache:
    def test_index_is_cached_outside_the_bundle(
        self, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache = tmp_path / "cache"
        before = snapshot(bundle)
        with _open(bundle, cache) as first:
            offsets = first.layout.record_offsets.copy()
        assert len(list(cache.glob("*.irindex.npz"))) == 1
        assert differences(before, snapshot(bundle)) == []

        def no_walk(*_: object, **__: object) -> None:
            raise AssertionError("the cached index should have been used")

        monkeypatch.setattr(index, "walk", no_walk)
        with _open(bundle, cache) as second:
            assert np.array_equal(second.layout.record_offsets, offsets)

    def test_stale_cache_is_ignored(self, bundle: Path, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        csq = bundle / "video/ir_cam0.csq"
        key = "fixed"
        index.walk_cached(csq, cache, key)
        with csq.open("ab") as fh:
            fh.write(record(np.zeros((240, 320), np.uint16), 99, 0.0, first=False, frame_count=0))
        assert index.load_layout(csq, cache, key) is None
        assert index.walk_cached(csq, cache, key).n_records == 41
