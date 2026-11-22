"""Dry mass and diameter of a run's specimen, and where each came from.

Sources, in order (recipe ``mass.reference``, default ``specimen_database``):

| Value | Order |
|---|---|
| dry mass | specimen database (lowest bare-wood weighing) → an addition after the run named "dry mass" → the bundle (profile ``initial_mass_g``, then the manifest's ``mass_g``) |
| diameter | specimen database (latest caliper set) → an addition named "diameter" → the bundle profile → the manifest's nominal diameter → the recipe's nominal diameter |

The bundle's own values come last because entries typed at the rig have had
errors (DF-68). The diameter source moves the mass loss rate (RO-70: database
69.096 mm, profile 69.04 mm, +0.16 %; nominal 70 mm, −2.6 %), so it is always
reported. Results that use an addition name its id; results that
use the database name the entries and their file hashes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from capa_analyze.bundle import Run
from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.pipeline.recipe import ReferenceRecipe

STAGE = "mass"
DRY_MASS_NAMES = {"dry mass", "specimen dry mass", "dry_mass", "dry mass (g)"}
DIAMETER_NAMES = {"diameter", "specimen diameter", "diameter (mm)"}
BUNDLE_DIFFERS_G = 0.01
"""A bundle dry mass this far from the database's is reported, g."""


class _Derived(Protocol):
    value: float
    rule: str
    entries: tuple[str, ...]
    entry_sha256: Any


class SpecimenLookup(Protocol):
    """What the pipeline needs from the specimen database."""

    def find_for_run(self, run_id: str, sample_id: str | None, material: str | None) -> Any:
        """The specimen of a run, or None."""
        ...


@dataclass(frozen=True)
class SpecimenFacts:
    """Dry mass and diameter used for a run, with their sources.

    Attributes:
        specimen_id: Specimen id in the database, or None.
        matched_by: How the run was matched to it, or None.
        dry_mass_g: Dry mass, g, or None when no source has one.
        dry_mass_source: ``specimen_database``, ``addendum``, ``bundle``, ``manual`` or ``none``.
        diameter_mm: Diameter, mm.
        diameter_source: ``specimen_database``, ``addendum``, ``bundle_profile``,
            ``manifest_nominal``, ``recipe_nominal`` or ``manual``.
        provenance: Entries, file hashes and addition ids used.
        qa: Findings.
    """

    specimen_id: str | None
    matched_by: str | None
    dry_mass_g: float | None
    dry_mass_source: str
    diameter_mm: float
    diameter_source: str
    provenance: dict[str, Any] = field(default_factory=dict)
    qa: tuple[QaItem, ...] = ()


def _addendum_value(run: Run, names: set[str], unit: str) -> tuple[float, str] | None:
    found = None
    for record in run.addenda:
        if not record.valid or record.addendum is None:
            continue
        for m in record.addendum.measurements:
            if m.name.strip().lower() in names and m.unit.strip() == unit:
                found = (float(m.value), record.id)
    return found


def _derived_record(derived: _Derived) -> dict[str, Any]:
    return {
        "value": derived.value,
        "rule": derived.rule,
        "entries": list(derived.entries),
        "entry_sha256": dict(derived.entry_sha256),
    }


def specimen_facts(
    run: Run, reference: ReferenceRecipe, database: SpecimenLookup | None
) -> SpecimenFacts:
    """Decide the dry mass and diameter of a run's specimen."""
    qa: list[QaItem] = []
    prov: dict[str, Any] = {}
    sample = run.manifest.sample
    profile = run.specimen_profile

    specimen = None
    matched_by = None
    if database is not None:
        match = database.find_for_run(
            run.run_id, sample.id if sample else None, sample.material if sample else None
        )
        if match is not None:
            specimen = match.specimen
            matched_by = str(match.how)
            prov["database"] = {
                "specimen": specimen.id,
                "matched_by": matched_by,
                "database": str(getattr(database, "name", "") or getattr(database, "root", "")),
            }

    # Dry mass
    dry: float | None = None
    dry_source = "none"
    if reference.dry_mass == "manual":
        dry, dry_source = reference.manual_dry_mass_g, "manual"
    else:
        if reference.dry_mass == "specimen_database" and specimen is not None:
            derived = specimen.dry_mass()
            if derived is not None:
                dry, dry_source = float(derived.value), "specimen_database"
                prov["dry_mass"] = _derived_record(derived)
        if dry is None and reference.dry_mass == "specimen_database":
            added = _addendum_value(run, DRY_MASS_NAMES, "g")
            if added is not None:
                dry, dry_source = added[0], "addendum"
                prov["dry_mass"] = {"value": dry, "addendum": added[1]}
        if dry is None:
            bundle_dry = (profile.initial_mass_g if profile else None) or (
                sample.mass_g if sample else None
            )
            if bundle_dry is not None:
                dry, dry_source = float(bundle_dry), "bundle"
                prov["dry_mass"] = {"value": dry, "from": "bundle specimen block"}
    if dry_source not in ("specimen_database", "manual"):
        if dry is None:
            qa.append(
                QaItem(
                    QaCode.DRY_MASS_SOURCE,
                    Severity.WARNING,
                    "No dry mass for this specimen in the specimen database, the additions or "
                    "the bundle. The mass record is not shifted to the dry mass, so it reads "
                    "the balance level. Add the specimen's weighings to the database.",
                    value="none",
                    stage=STAGE,
                )
            )
        else:
            where = "an addition after the run" if dry_source == "addendum" else "the bundle"
            qa.append(
                QaItem(
                    QaCode.DRY_MASS_SOURCE,
                    Severity.WARNING,
                    f"The dry mass ({dry:.5f} g) comes from {where}, not the specimen "
                    "database. Values typed at the rig have had errors; add the weighings to "
                    "the database.",
                    value=dry_source,
                    stage=STAGE,
                )
            )
    bundle_dry = profile.initial_mass_g if profile else (sample.mass_g if sample else None)
    if (
        dry_source == "specimen_database"
        and bundle_dry is not None
        and dry is not None
        and abs(bundle_dry - dry) > BUNDLE_DIFFERS_G
    ):
        qa.append(
            QaItem(
                QaCode.SPECIMEN_BUNDLE_DIFFERS,
                Severity.INFO,
                f"The bundle says the dry mass is {bundle_dry} g; the specimen database "
                f"says {dry:.5f} g. The database value is used.",
                value=round(bundle_dry - dry, 5),
                limit=BUNDLE_DIFFERS_G,
                stage=STAGE,
            )
        )

    # Diameter
    diameter: float | None = None
    d_source = ""
    if reference.diameter == "manual" and reference.manual_diameter_mm is not None:
        diameter, d_source = reference.manual_diameter_mm, "manual"
    if diameter is None and reference.diameter == "specimen_database":
        if specimen is not None:
            derived = specimen.diameter()
            if derived is not None:
                diameter, d_source = float(derived.value), "specimen_database"
                prov["diameter"] = _derived_record(derived)
        if diameter is None:
            added = _addendum_value(run, DIAMETER_NAMES, "mm")
            if added is not None:
                diameter, d_source = added[0], "addendum"
                prov["diameter"] = {"value": diameter, "addendum": added[1]}
    if (
        diameter is None
        and reference.diameter in ("specimen_database", "bundle")
        and profile is not None
        and profile.diameter_mm is not None
    ):
        diameter, d_source = float(profile.diameter_mm), "bundle_profile"
    if diameter is None:
        nominal = sample.extra.get("nominal_diameter_mm") if sample else None
        if isinstance(nominal, (int, float)):
            diameter, d_source = float(nominal), "manifest_nominal"
        else:
            diameter, d_source = reference.nominal_diameter_mm, "recipe_nominal"
    prov.setdefault("diameter", {"value": diameter, "from": d_source})

    labels = {
        "specimen_database": "the specimen database",
        "addendum": "an addition after the run",
        "bundle_profile": "the bundle's specimen profile",
        "manifest_nominal": "the nominal diameter in the manifest",
        "recipe_nominal": "the recipe's nominal diameter",
        "manual": "a value set by hand",
    }
    note = ""
    if d_source != "bundle_profile" and profile is not None and profile.diameter_mm:
        change = (diameter**2 / profile.diameter_mm**2 - 1) * 100
        note = f" The bundle profile says {profile.diameter_mm} mm (MLR {change:+.2f} % with it)."
    qa.append(
        QaItem(
            QaCode.DIAMETER_SOURCE,
            Severity.INFO if d_source in ("specimen_database", "manual") else Severity.WARNING,
            f"Diameter {diameter:.4f} mm from {labels[d_source]}.{note}"
            + (
                ""
                if d_source in ("specimen_database", "manual")
                else " It sets the specimen area and so the mass loss rate; add a caliper "
                "reading to the specimen database."
            ),
            value=d_source,
            stage=STAGE,
        )
    )
    return SpecimenFacts(
        specimen_id=specimen.id if specimen is not None else None,
        matched_by=matched_by,
        dry_mass_g=dry,
        dry_mass_source=dry_source,
        diameter_mm=float(diameter),
        diameter_source=d_source,
        provenance=prov,
        qa=tuple(qa),
    )
