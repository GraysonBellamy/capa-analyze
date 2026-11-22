"""The run's domain profile: specimen and program facts typed in at the rig.

capa writes the profile the run used to ``profiles/<name>.toml``, where
``<name>`` is the last dotted part of the manifest's ``domain_profile.id``
(``capa.profiles.capa_pyrolysis`` -> ``profiles/capa_pyrolysis.toml``). Its
``[specimen]`` block holds the diameter, thickness and masses the operator
entered. They are a fallback: the specimen database comes first, because
entries typed at the rig have had errors.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from capa_analyze.bundle.layout import resolve
from capa_analyze.core.errors import BundleError

PROFILES_DIR = "profiles"


class SpecimenProfile(BaseModel):
    """The ``[specimen]`` block of a domain profile. Unknown keys are kept.

    Attributes:
        id: Specimen id as typed at the rig, such as ``"OX25_RO-70"``.
        material: Material name.
        diameter_mm: Measured diameter, mm.
        thickness_mm: Measured thickness, mm.
        initial_mass_g: Dry mass as typed at the rig, g.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    id: str | None = None
    material: str | None = None
    diameter_mm: float | None = None
    thickness_mm: float | None = None
    initial_mass_g: float | None = None


def profile_path(root: Path, profile_id: str) -> Path:
    """The file of a domain profile inside a bundle."""
    name = profile_id.rsplit(".", 1)[-1]
    return resolve(root, f"{PROFILES_DIR}/{name}.toml")


def read_profile(root: Path, profile_id: str) -> dict[str, Any] | None:
    """The domain profile as plain data, or None when its file is absent.

    Raises:
        BundleError: The file exists but cannot be read.
    """
    path = profile_path(root, profile_id)
    if not path.is_file():
        return None
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise BundleError(f"the domain profile {path.name} cannot be read: {exc}") from exc


def specimen_block(profile: dict[str, Any] | None) -> SpecimenProfile | None:
    """The ``[specimen]`` block, or None when the profile has none."""
    if not profile or not isinstance(profile.get("specimen"), dict):
        return None
    return SpecimenProfile.model_validate(profile["specimen"])
