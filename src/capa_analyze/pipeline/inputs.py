"""Imported inputs of a run, stored by content hash.

```
inputs/<run_id>/band_table/<sha256>.npz    the table, byte for byte as imported
inputs/<run_id>/band_table/<sha256>.json   who imported it, when, from where
```

A **band table** is the reflected background a run's sample sees, written by
the research repo's cavity model (``capa_cavity_field.py reflection``):
radiosity temperatures of the cavity's bands against time and their view
factors to the receiver. The format is that model's ``.npz``
(``docs/reference/band-table.md``). A recipe names the table it uses by its
digest (``ir.radiometry.background.table = "sha256:..."``), so every revision
states exactly which generation of the table it used.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.methods.radiometry.background import BandTable

BAND_TABLE = "band_table"
REQUIRED = ("t", "TJ", "w", "band_names", "camera_mask", "tube_mask", "T_wall_nominal", "covered")


@dataclass(frozen=True, slots=True)
class StoredInput:
    """An imported input.

    Attributes:
        kind: ``band_table``.
        sha256: Digest of the file's bytes.
        path: Where it is stored.
        record: Its import record.
    """

    kind: str
    sha256: str
    path: Path
    record: dict[str, Any]

    @property
    def ref(self) -> str:
        """The recipe's reference to it: ``sha256:<digest>``."""
        return f"sha256:{self.sha256}"


def read_band_table(path: Path) -> BandTable:
    """Read and check a band table.

    Raises:
        CapaAnalyzeError: The file is not a band table, or its arrays disagree.
    """
    try:
        with np.load(path, allow_pickle=False) as c:
            missing = [k for k in REQUIRED if k not in c.files]
            if missing:
                raise CapaAnalyzeError(
                    f"{path.name} is not a band table: it lacks {', '.join(missing)}."
                )
            arrays = {k: c[k] for k in c.files}
    except (OSError, ValueError) as exc:
        raise CapaAnalyzeError(f"{path} cannot be read as a band table: {exc}") from exc
    t = np.asarray(arrays["t"], dtype=float)
    tj = np.asarray(arrays["TJ"]).astype(float)
    w = np.asarray(arrays["w"], dtype=float)
    names = tuple(str(n) for n in arrays["band_names"])
    rows, bands = tj.shape if tj.ndim == 2 else (0, 0)
    problems = []
    if tj.ndim != 2 or rows != t.size:
        problems.append(f"TJ has shape {tj.shape}, t has {t.size} rows")
    for key in ("w", "band_names", "camera_mask", "tube_mask"):
        if np.asarray(arrays[key]).shape != (bands,):
            problems.append(f"{key} has shape {np.asarray(arrays[key]).shape}, not ({bands},)")
    for key in ("T_wall_nominal", "covered"):
        if np.asarray(arrays[key]).shape != (t.size,):
            problems.append(f"{key} has shape {np.asarray(arrays[key]).shape}, not ({t.size},)")
    if t.size and np.any(np.diff(t) <= 0):
        problems.append("t is not increasing")
    if "per_row" in arrays and (arrays["per_row"].shape != () or arrays["per_row"].dtype != bool):
        problems.append("per_row must be a single boolean coverage flag")
    if not w.sum() > 0:
        problems.append("the view factors do not sum to a positive number")
    if problems:
        raise CapaAnalyzeError(f"{path.name} is not a usable band table: " + "; ".join(problems))
    meta: dict[str, Any] = {}
    if "meta" in arrays:
        try:
            meta = dict(json.loads(str(arrays["meta"])))
        except (ValueError, TypeError):
            meta = {"text": str(arrays["meta"])}
    shifts = None
    shift_names: tuple[str, ...] = ()
    shift_kinds: tuple[str, ...] = ()
    if "shifts" in arrays:
        shifts = np.asarray(arrays["shifts"]).astype(float)
        shift_names = tuple(str(n) for n in arrays.get("shift_names", ()))
        shift_kinds = tuple(str(n) for n in arrays.get("shift_kinds", ()))
        if shifts.shape != (len(shift_names), rows, bands) or len(shift_kinds) != len(shift_names):
            raise CapaAnalyzeError(
                f"{path.name} is not a usable band table: its shifts have shape {shifts.shape} "
                f"for {len(shift_names)} inputs over {rows} rows and {bands} bands"
            )
    return BandTable(
        t_s=t,
        t_band_k=tj,
        weights=w,
        band_names=names,
        camera=np.asarray(arrays["camera_mask"], dtype=bool),
        tube=np.asarray(arrays["tube_mask"], dtype=bool),
        t_wall_nominal_k=np.asarray(arrays["T_wall_nominal"], dtype=float),
        covered=np.asarray(arrays["covered"], dtype=bool),
        meta=meta,
        per_row=bool(arrays.get("per_row", meta.get("source") == "camera bands")),
        shifts=shifts,
        shift_names=shift_names,
        shift_kinds=shift_kinds,
    )


def band_table_arrays(table: BandTable) -> dict[str, np.ndarray[Any, Any]]:
    """A band table in its file format (the arrays :func:`read_band_table` reads);
    a camera-band table also holds its shifts (``shifts``, ``shift_names``,
    ``shift_kinds``)."""
    names = np.array(table.band_names)
    extra: dict[str, np.ndarray[Any, Any]] = {}
    if table.shifts is not None:
        extra = {
            "shifts": np.asarray(table.shifts, dtype=np.float32),
            "shift_names": np.array(table.shift_names),
            "shift_kinds": np.array(table.shift_kinds),
        }
    return {
        "t": np.asarray(table.t_s, dtype=float),
        "TJ": np.asarray(table.t_band_k, dtype=np.float32),
        "w": np.asarray(table.weights, dtype=float),
        "band_names": names,
        "camera_mask": np.asarray(table.camera, dtype=bool),
        "tube_mask": np.asarray(table.tube, dtype=bool),
        "aperture_mask": np.array([n == "aperture" for n in table.band_names]),
        "T_wall_nominal": np.asarray(table.t_wall_nominal_k, dtype=float),
        "covered": np.asarray(table.covered, dtype=bool),
        "per_row": np.array(table.per_row),
        "meta": np.array(json.dumps(dict(table.meta), default=str)),
        **extra,
    }


class InputStore:
    """The imported inputs of one run.

    Args:
        root: ``inputs/<run_id>`` of a project.
        run_id: The run.
    """

    def __init__(self, root: Path, run_id: str) -> None:
        self.root = root
        self.run_id = run_id

    def import_band_table(self, source: Path, *, by: str, reason: str = "") -> StoredInput:
        """Import a band table (kept if already imported).

        Raises:
            CapaAnalyzeError: Not a band table, or made for another run.
        """
        source = Path(source)
        table = read_band_table(source)
        named = table.meta.get("run")
        if named is not None and named != self.run_id:
            raise CapaAnalyzeError(
                f"{source.name} was made for run {named}, not {self.run_id}. Import the run's own "
                "table."
            )
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        folder = self.root / BAND_TABLE
        target = folder / f"{digest}.npz"
        record_path = folder / f"{digest}.json"
        if target.is_file() and record_path.is_file():
            return self.get(BAND_TABLE, digest)
        folder.mkdir(parents=True, exist_ok=True)
        record = {
            "kind": BAND_TABLE,
            "sha256": digest,
            "run_id": self.run_id,
            "source": str(source.resolve()),
            "imported_by": by,
            "imported_utc": datetime.now(UTC).isoformat(),
            "reason": reason,
            "time_origin": "exposure",
            "rows": int(table.t_s.size),
            "bands": len(table.band_names),
            "meta": dict(table.meta),
        }
        tmp = folder / f".{digest}.{secrets.token_hex(3)}"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()
        tmp_json = folder / f".{digest}.{secrets.token_hex(3)}.json"
        tmp_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_json, record_path)
        return self.get(BAND_TABLE, digest)

    def list(self, kind: str = BAND_TABLE) -> list[StoredInput]:
        """Imported inputs of a kind, oldest first."""
        folder = self.root / kind
        if not folder.is_dir():
            return []
        items = [
            self.get(kind, p.stem) for p in folder.glob("*.json") if not p.name.startswith(".")
        ]
        return sorted(items, key=lambda s: str(s.record.get("imported_utc", "")))

    def get(self, kind: str, digest: str) -> StoredInput:
        """One imported input by digest (``sha256:`` prefix allowed).

        Raises:
            CapaAnalyzeError: Not imported, or its file no longer matches its digest.
        """
        digest = digest.removeprefix("sha256:")
        path = self.root / kind / f"{digest}.npz"
        record_path = path.with_suffix(".json")
        if not path.is_file() or not record_path.is_file():
            raise CapaAnalyzeError(
                f"No {kind.replace('_', ' ')} {digest[:12]} is imported for {self.run_id}."
            )
        record = json.loads(record_path.read_text(encoding="utf-8"))
        return StoredInput(kind, digest, path, record)

    def band_table(self, ref: str | None) -> tuple[StoredInput, BandTable]:
        """The band table a recipe names, or the run's only one when ``ref`` is None.

        Raises:
            CapaAnalyzeError: None imported, several and none named, or the file
                was changed after import.
        """
        if ref is None:
            items = self.list(BAND_TABLE)
            if not items:
                raise CapaAnalyzeError(
                    f"The recipe uses a band table and none is imported for {self.run_id}. Import "
                    "the run's table (capa-analyze inputs import-band-table), or choose the "
                    "fraction-table background."
                )
            if len(items) > 1:
                refs = ", ".join(i.ref for i in items)
                raise CapaAnalyzeError(
                    f"{self.run_id} has {len(items)} band tables ({refs}). Name one in the recipe "
                    "(ir.radiometry.background.table)."
                )
            stored = items[0]
        else:
            stored = self.get(BAND_TABLE, ref)
        actual = hashlib.sha256(stored.path.read_bytes()).hexdigest()
        if actual != stored.sha256:
            raise CapaAnalyzeError(
                f"The band table {stored.sha256[:12]} of {self.run_id} changed after it was "
                "imported. Import it again."
            )
        return stored, read_band_table(stored.path)

    def remove_partial(self) -> None:
        """Remove leftovers of interrupted imports."""
        folder = self.root / BAND_TABLE
        if folder.is_dir():
            for p in folder.glob(".*"):
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)


__all__ = ["BAND_TABLE", "InputStore", "StoredInput", "read_band_table"]
