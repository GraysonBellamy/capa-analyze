"""Per-run decisions a person made, with who and when (and why, if they said).

``overrides/<run_id>.toml`` holds them: the region of interest, an exposure
window set by hand, and any recipe setting changed for this run. Each carries
who and when; ``reason`` is optional and left out when none was given:

```toml
schema = 2
run_id = "2026-11-09_154440_OX25_RO-70"

[ir.roi]
author = "gbellamy"
date = 2026-11-19T18:02:11Z
reason = "aperture edge, holder repainted"
[ir.roi.shape]
cx = 161.2
...

[exposure.manual]
author = "gbellamy"
date = 2026-11-20T09:12:00Z
reason = "switch bounced at removal"
start_s = 179.1
end_s = 2885.5

[settings."mass.smooth.segments"]
value = 80
author = "gbellamy"
date = 2026-11-20T09:14:00Z
reason = "short run"
```

Schema 1 files (region only) read unchanged and are written as schema 2. A
schema 3 file may hold a preset chosen for the run; there are no presets, so
it is read and ignored.

Overrides are keyed by ``run_id``, never by sample number (red oak and Douglas
fir share sample numbers). Saving checks the file against the copy that was
read, so two people editing one run are told about each other.
"""

from __future__ import annotations

import hashlib
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel, ConfigDict, Field

from capa_analyze.core.errors import ConflictError, ProjectError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.pipeline.revision import write_atomic

OVERRIDE_SCHEMA = 2
READS_UP_TO = 3
"""The newest schema this version reads (3 differs from 2 only by an ignored preset)."""


class RoiDecision(BaseModel):
    """A region of interest someone drew."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    author: str
    date: datetime
    reason: str | None = None
    shape: EllipseRoi


class IrOverrides(BaseModel):
    """IR decisions for one run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    roi: RoiDecision | None = None


class WindowDecision(BaseModel):
    """An exposure window someone set by hand, run seconds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    author: str
    date: datetime
    reason: str | None = None
    start_s: float
    end_s: float


class ExposureOverrides(BaseModel):
    """Exposure decisions for one run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manual: WindowDecision | None = None


class SettingDecision(BaseModel):
    """One recipe setting changed for this run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: Any
    author: str
    date: datetime
    reason: str | None = None


class RunOverrides(BaseModel):
    """Every decision for one run."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_version: int = Field(default=OVERRIDE_SCHEMA, alias="schema")
    run_id: str
    ir: IrOverrides = Field(default_factory=IrOverrides)
    exposure: ExposureOverrides = Field(default_factory=ExposureOverrides)
    settings: dict[str, SettingDecision] = Field(default_factory=dict)

    def recipe_settings(self) -> dict[str, Any]:
        """The decisions as dotted recipe paths and values, for ``pipeline.recipe.resolve``."""
        out: dict[str, Any] = {path: d.value for path, d in self.settings.items()}
        if self.ir.roi is not None:
            out["ir.roi"] = self.ir.roi.shape.model_dump()
        if self.exposure.manual is not None:
            window = self.exposure.manual
            out["exposure.manual"] = {"start_s": window.start_s, "end_s": window.end_s}
        return out


def _token(data: bytes | None) -> str | None:
    return None if data is None else hashlib.sha256(data).hexdigest()


class OverrideStore:
    """The ``overrides/`` folder of a project."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path(self, run_id: str) -> Path:
        """The override file of a run."""
        if not run_id or any(c in run_id for c in "/\\:") or run_id.startswith("."):
            raise ProjectError(f"{run_id!r} cannot be used as a file name")
        return self.folder / f"{run_id}.toml"

    def load(self, run_id: str) -> tuple[RunOverrides | None, str | None]:
        """The overrides of a run and a token for :meth:`save`.

        Returns:
            ``(None, None)`` when the run has no override file.
        """
        path = self.path(run_id)
        if not path.is_file():
            return None, None
        data = path.read_bytes()
        try:
            raw = tomllib.loads(data.decode("utf-8"))
            if int(raw.get("schema", 1)) > READS_UP_TO:
                raise ProjectError(
                    f"{path.name} was written by a newer capa-analyze; update this one to read it"
                )
            raw["schema"] = OVERRIDE_SCHEMA
            raw.pop("preset", None)
            value = RunOverrides.model_validate(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProjectError(f"{path} cannot be read: {exc}") from exc
        if value.run_id != run_id:
            raise ProjectError(f"{path} is for run {value.run_id}, not {run_id}")
        return value, _token(data)

    def save(self, overrides: RunOverrides, token: str | None) -> str:
        """Write the overrides of a run, replacing the file in one step.

        Args:
            overrides: What to write.
            token: The token :meth:`load` returned, or None when there was no file.

        Returns:
            The new token.

        Raises:
            ConflictError: The file changed since it was read.
        """
        path = self.path(overrides.run_id)
        now = _token(path.read_bytes()) if path.is_file() else None
        if now != token:
            raise ConflictError(
                f"{path.name} was changed by someone else since you opened the run. Reopen the "
                "run to see their change, then make yours again."
            )
        text = tomli_w.dumps(overrides.model_dump(by_alias=True, exclude_none=True, mode="json"))
        write_atomic(path, text)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
