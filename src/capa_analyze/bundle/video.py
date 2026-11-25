"""Camera descriptions: files and frame clocks.

A camera is described from the manifest's ``cameras`` list. Its container file
may sit inside the bundle or under an external recording root. Frames are
placed in time by their clock rows (``<name>.frames.parquet``), never by the
nominal frame rate. Opening the frames themselves is the job of
``capa_analyze.ir`` (IR) and, later, a video reader (visible).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.bundle.layout import resolve, unreadable
from capa_analyze.bundle.manifest import CameraEntry
from capa_analyze.core.errors import BundleError, BundleFileMissingError, MissingCapabilityError


@dataclass(frozen=True, slots=True)
class FrameClock:
    """Clock rows of one camera.

    Attributes:
        frame_idx: Frame number of each row (the physical frame in the file).
        t_ns: Run time of each row.
    """

    frame_idx: NDArray[np.int64]
    t_ns: NDArray[np.int64]

    def __len__(self) -> int:
        return int(self.frame_idx.shape[0])


@dataclass(frozen=True, slots=True)
class CameraInfo:
    """One camera of a run.

    Attributes:
        name: Camera name, such as ``"ir_cam0"``.
        kind: ``"ir"`` or ``"visible"``.
        adapter: Adapter that recorded it.
        model: Model as reported by the adapter, if any.
        recorded: False when the recording plan left the camera out.
        suppressed_reason: Why it was left out.
        container_rel: Container path as written in the manifest.
        container: Where the container is expected on this computer, or None
            for a camera that did not record.
        external: True when the container sits under an external recording root.
        frames_path: The frame clock file, or None.
        meta_path: The adapter's sidecar, or None.
        frame_count: Clock rows according to the manifest.
        healthy: The adapter's own verdict at the end of the run.
        error: The adapter's error text, if any.
    """

    name: str
    kind: str
    adapter: str | None
    model: str | None
    recorded: bool
    suppressed_reason: str | None
    container_rel: str
    container: Path | None
    external: bool
    frames_path: Path | None
    meta_path: Path | None
    frame_count: int
    healthy: bool
    error: str | None

    @classmethod
    def from_entry(cls, root: Path, entry: CameraEntry) -> CameraInfo:
        """Describe a manifest camera entry against the bundle folder."""
        external = bool(entry.output_path_external)
        container: Path | None
        if not entry.recorded:
            container = None
        elif entry.output_path_external:
            container = Path(entry.output_path_external)
        else:
            container = resolve(root, entry.output_path)
        return cls(
            name=entry.name,
            kind=entry.kind,
            adapter=entry.adapter,
            model=entry.model,
            recorded=entry.recorded,
            suppressed_reason=entry.suppressed_reason,
            container_rel=entry.output_path,
            container=container,
            external=external,
            frames_path=resolve(root, entry.frames_path) if entry.frames_path else None,
            meta_path=resolve(root, entry.meta_path) if entry.meta_path else None,
            frame_count=entry.frame_count,
            healthy=entry.healthy,
            error=entry.error,
        )

    @property
    def container_exists(self) -> bool:
        """True when the container file is present."""
        return self.container is not None and self.container.is_file()

    def clock(self) -> FrameClock:
        """The camera's clock rows, sorted by frame number.

        Raises:
            BundleFileMissingError: The camera has no frame clock file.
            BundleError: A frame number appears twice, or the file cannot be read.
        """
        if self.frames_path is None or not self.frames_path.is_file():
            raise BundleFileMissingError(
                f"camera {self.name} has no frame clock file; its frames cannot be placed in time"
            )
        try:
            table = (
                pl.read_parquet(self.frames_path, columns=["frame_idx", "t_mono_ns"])
                .sort("frame_idx")
                .select(pl.col("frame_idx").cast(pl.Int64), pl.col("t_mono_ns").cast(pl.Int64))
            )
        except (pl.exceptions.PolarsError, OSError) as exc:
            raise unreadable(self.frames_path, exc) from exc
        idx = table["frame_idx"].to_numpy()
        if idx.size > 1 and bool(np.any(np.diff(idx) == 0)):
            raise BundleError(f"camera {self.name}: the frame clock lists a frame twice")
        return FrameClock(idx.astype(np.int64), table["t_mono_ns"].to_numpy().astype(np.int64))

    def meta(self) -> dict[str, Any] | None:
        """The adapter's sidecar as a dictionary, or None when there is none."""
        if self.meta_path is None or not self.meta_path.is_file():
            return None
        value = json.loads(self.meta_path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None


class VideoReader:
    """Frames of a visible-camera video, found by index.

    Frames are placed in time by the camera's clock rows, never by the nominal
    frame rate (the visible stream drifts from it). The first read indexes the
    packets' timestamps once (no decoding); each frame is then a seek and one
    decode. Needs PyAV (the ``gui`` extra).

    Args:
        path: The video file.

    Raises:
        MissingCapabilityError: PyAV is not installed.
        BundleError: The file cannot be opened as a video.
    """

    def __init__(self, path: Path) -> None:
        try:
            import av  # noqa: PLC0415 (the gui extra)
        except ImportError as exc:
            raise MissingCapabilityError(
                "Visible video", 'Install the gui extra: uv tool install "capa-analyze[app]".'
            ) from exc
        self.path = path
        try:
            self._container = av.open(str(path))
        except Exception as exc:  # av raises its own error types for every failure
            raise BundleError(f"{path.name} cannot be read as a video: {exc}") from exc
        if not self._container.streams.video:
            self._container.close()
            raise BundleError(f"{path.name} holds no video stream")
        self._stream = self._container.streams.video[0]
        self._pts: list[int] | None = None

    def _index(self) -> list[int]:
        if self._pts is None:
            pts = []
            self._container.seek(0)
            for packet in self._container.demux(self._stream):
                if packet.pts is not None and packet.size:
                    pts.append(int(packet.pts))
            self._pts = sorted(pts)
        return self._pts

    def __len__(self) -> int:
        return len(self._index())

    def frame(self, index: int) -> NDArray[np.uint8]:
        """RGB image ``(h, w, 3)`` of frame ``index``.

        Raises:
            IndexError: No such frame.
        """
        pts = self._index()
        if not 0 <= index < len(pts):
            raise IndexError(f"frame {index} of {len(pts)}")
        target = pts[index]
        self._container.seek(target, stream=self._stream, backward=True, any_frame=False)
        for decoded in self._container.decode(self._stream):
            if decoded.pts is not None and decoded.pts >= target:
                return np.asarray(decoded.to_ndarray(format="rgb24"), dtype=np.uint8)
        raise IndexError(f"frame {index} could not be decoded")

    def iterate(self, start: int = 0) -> Iterator[tuple[int, NDArray[np.uint8]]]:
        """Frames from ``start`` on, in order: ``(index, RGB image)``.

        One seek to the key frame before ``start``, then sequential decoding,
        for rendering a whole stretch of the video.
        """
        pts = self._index()
        if not pts or start >= len(pts):
            return
        position = {p: i for i, p in enumerate(pts)}
        start = max(0, start)
        self._container.seek(pts[start], stream=self._stream, backward=True, any_frame=False)
        for decoded in self._container.decode(self._stream):
            if decoded.pts is None:
                continue
            index = position.get(int(decoded.pts))
            if index is None or index < start:
                continue
            yield index, np.asarray(decoded.to_ndarray(format="rgb24"), dtype=np.uint8)

    def close(self) -> None:
        """Release the file."""
        self._container.close()
