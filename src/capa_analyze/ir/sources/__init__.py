"""Frame sources: one class per way IR frames are stored."""

from __future__ import annotations

from capa_analyze.ir.sources.base import FrameSource
from capa_analyze.ir.sources.csq_jpegls import CsqJpegLsSource
from capa_analyze.ir.sources.csq_raw import CsqRawSource
from capa_analyze.ir.sources.packed import PackedSource

__all__ = ["CsqJpegLsSource", "CsqRawSource", "FrameSource", "PackedSource"]
