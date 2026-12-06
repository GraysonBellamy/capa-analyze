"""Keyed products: expensive results stored once and shared by revisions.

```
analysis/<run_id>/store/
├── mass_fit/<key>/          spline.npz (knots, coefficients, covariance or every draw), fit.json
├── region_counts/<key>/     table.parquet, product.json
├── ir_overview/<key>/       arrays.npz (variance, mean, maximum, ... images), product.json
├── frame_counts/<key>/      table.parquet (the region's raw statistics per frame), product.json
├── ir_solution/<key>/       table.parquet (per-frame temperature and budget), product.json
├── ir_pixels/<key>/         arrays.npz (2 Hz native pixel temperatures of the region), product.json
├── cavity_fit/<key>/        arrays.npz (the cavity fit's images), product.json (geometry, checks)
└── cavity_series/<key>/     table.parquet (each 1 s bin's cavity levels), product.json
```

A key is the SHA-256 of the canonical JSON of everything the product depends
on: for the mass fit, the run identity, the hash of the exact samples fitted
(which fixes the exposure window, despike, tare and reference shift), the
smoother and its settings, the sampler and seed, the spline axis and the
library versions. Any change gives a new key; a rerun with the same inputs
finds the product and reuses it.

A product is written into a hidden staging folder and renamed into place. If
two jobs make the same product at once, the first rename wins and the second
discards its copy: both are the same product by construction.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.core.errors import ProjectError
from capa_analyze.methods.mass.smooth import FittedSpline

PRODUCT_FORMAT = 1
MASS_FIT = "mass_fit"
REGION_COUNTS = "region_counts"
OVERVIEW = "ir_overview"
FRAME_COUNTS = "frame_counts"
IR_SOLUTION = "ir_solution"
IR_PIXELS = "ir_pixels"
CAVITY_FIT = "cavity_fit"
CAVITY_SERIES = "cavity_series"
WALL_MODEL = "wall_model"


def library_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    """Installed versions of the named distributions (None when absent)."""
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


MASS_FIT_LIBRARIES = ("psplines", "numpy", "scipy")


def array_digest(*arrays: NDArray[Any]) -> str:
    """SHA-256 of arrays' dtypes, shapes and bytes."""
    h = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(a)
        h.update(f"{arr.dtype.str}|{arr.shape}|".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def product_key(kind: str, inputs: dict[str, Any]) -> str:
    """The key of a product: SHA-256 of its kind, format and canonical inputs."""
    canonical = json.dumps(
        {"kind": kind, "format": PRODUCT_FORMAT, "inputs": inputs}, sort_keys=True, default=str
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


class ProductStore:
    """The keyed products of one run.

    Args:
        root: ``analysis/<run_id>/store`` of a project.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, kind: str, key: str) -> Path:
        """Folder of one product."""
        if not key or any(c in key for c in "/\\:."):
            raise ProjectError(f"{key!r} is not a product key")
        return self.root / kind / key

    def has(self, kind: str, key: str) -> bool:
        """True when the product exists."""
        return (self.path(kind, key) / "product.json").is_file()

    def keys(self, kind: str) -> list[str]:
        """Keys of the stored products of one kind."""
        folder = self.root / kind
        if not folder.is_dir():
            return []
        return sorted(p.name for p in folder.iterdir() if (p / "product.json").is_file())

    def _publish(self, kind: str, key: str, write: Any, facts: dict[str, Any]) -> Path:
        target = self.path(kind, key)
        if self.has(kind, key):
            return target
        staging = self.root / kind / f".staging-{key}-{secrets.token_hex(3)}"
        staging.mkdir(parents=True)
        try:
            write(staging)
            record = {
                "kind": kind,
                "key": key,
                "format": PRODUCT_FORMAT,
                "created_utc": datetime.now(UTC).isoformat(),
                **facts,
            }
            (staging / "product.json").write_text(
                json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8"
            )
            try:
                os.replace(staging, target)
            except OSError:
                if not self.has(kind, key):
                    raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return target

    def facts(self, kind: str, key: str) -> dict[str, Any]:
        """The ``product.json`` record of a product."""
        data = json.loads((self.path(kind, key) / "product.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ProjectError(f"product {kind}/{key} has an unreadable record")
        return data

    # Mass fit

    def put_mass_fit(self, key: str, spline: FittedSpline, inputs: dict[str, Any]) -> Path:
        """Store a fitted mass spline under its key (kept if it already exists)."""

        payload: dict[str, Any] = dict(spline.arrays())

        def write(folder: Path) -> None:
            np.savez_compressed(folder / "spline.npz", **payload)

        return self._publish(MASS_FIT, key, write, {"spline": spline.meta(), "inputs": inputs})

    def get_mass_fit(self, key: str) -> FittedSpline | None:
        """The stored mass spline with this key, or None."""
        if not self.has(MASS_FIT, key):
            return None
        folder = self.path(MASS_FIT, key)
        with np.load(folder / "spline.npz") as data:
            arrays = {name: data[name] for name in data.files}
        return FittedSpline.from_parts(self.facts(MASS_FIT, key)["spline"], arrays)

    # Region counts

    def put_region_counts(self, key: str, table: pl.DataFrame, inputs: dict[str, Any]) -> Path:
        """Store a region-counts table under its key."""

        def write(folder: Path) -> None:
            table.write_parquet(folder / "table.parquet")

        return self._publish(REGION_COUNTS, key, write, {"rows": table.height, "inputs": inputs})

    def get_region_counts(self, key: str) -> pl.DataFrame | None:
        """The stored region-counts table with this key, or None."""
        if not self.has(REGION_COUNTS, key):
            return None
        return pl.read_parquet(self.path(REGION_COUNTS, key) / "table.parquet")

    def put_table(self, kind: str, key: str, table: pl.DataFrame, facts: dict[str, Any]) -> Path:
        """Store a table product (``table.parquet``) under its key."""

        def write(folder: Path) -> None:
            table.write_parquet(folder / "table.parquet")

        return self._publish(kind, key, write, {"rows": table.height, **facts})

    def get_table(self, kind: str, key: str) -> pl.DataFrame | None:
        """A stored table product, or None."""
        if not self.has(kind, key):
            return None
        return pl.read_parquet(self.path(kind, key) / "table.parquet")

    def put_arrays(
        self, kind: str, key: str, arrays: dict[str, NDArray[Any]], facts: dict[str, Any]
    ) -> Path:
        """Store named arrays (``arrays.npz``) under a key."""

        def write(folder: Path) -> None:
            np.savez_compressed(folder / "arrays.npz", **arrays)  # type: ignore[arg-type]

        return self._publish(kind, key, write, facts)

    def get_arrays(self, kind: str, key: str) -> dict[str, NDArray[Any]] | None:
        """Stored named arrays, or None."""
        if not self.has(kind, key):
            return None
        with np.load(self.path(kind, key) / "arrays.npz") as data:
            return {name: data[name] for name in data.files}
