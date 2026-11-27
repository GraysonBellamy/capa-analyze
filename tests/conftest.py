"""Shared test setup."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# GUI tests run without a display. Set before any Qt import.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Without a display, Qt on Windows reads fonts from one folder only, and PySide6
# ships none there, so text would be measured as boxes. Give it the Windows fonts.
if sys.platform == "win32":
    os.environ.setdefault(
        "QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")
    )

from capa_analyze.testing import make_bundle

BundleFactory = Callable[..., Path]


@pytest.fixture
def bundle_factory(tmp_path: Path) -> BundleFactory:
    """Write synthetic bundles under a ``bundles`` folder of the test's tmp_path."""
    parent = tmp_path / "bundles"
    parent.mkdir()

    def factory(**changes: Any) -> Path:
        return make_bundle(parent, **changes)

    return factory


@pytest.fixture
def bundle(bundle_factory: BundleFactory) -> Path:
    """One default synthetic bundle (sealed, completed)."""
    return bundle_factory()


def write_band_table(path: Path, run_id: str, t_end: float, wall_k: float = 295.0) -> Path:
    """A small band table (two bands, every row covered) for ``run_id``, as the cavity
    model writes them."""
    t = np.arange(0.0, t_end + 1.0)
    np.savez(
        path,
        t=t,
        TJ=np.column_stack([np.full(t.size, 320.0), np.full(t.size, wall_k)]).astype(np.float32),
        w=np.array([0.6, 0.4]),
        band_names=np.array(["bore_0", "cooledwall_0"]),
        camera_mask=np.array([True, False]),
        tube_mask=np.array([False, True]),
        aperture_mask=np.array([False, False]),
        T_wall_nominal=np.full(t.size, wall_k),
        T_open_nominal=np.full(t.size, 295.0),
        covered=np.ones(t.size, dtype=bool),
        meta=np.array(json.dumps({"run": run_id, "receiver": "test"})),
    )
    return path
