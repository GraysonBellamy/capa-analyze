"""A specimen as its entries describe it, and the rules that derive values from them.

A specimen is the list of its entries. Its material, number, tags and status,
and every derived value (dry mass, diameter, thickness, foil mass, test-day
masses) are computed from the **active** entries, those no other entry
supersedes. A derived value is never stored; each one names the entries it
used and their file hashes, so a result computed from it can say exactly where
it came from.

A foil (registered with form ``foil``) is a specimen too. Its measurements are
of item ``foil``, and its diameter and thickness fall back to the nominal
values of its registration, because foils are usually cut to a template from
stock of a stated thickness rather than measured one by one.

Entries are ordered by when they happened (``at``): entries with no time come
first, a date with no time counts as the start of that day, and entries at the
same moment are ordered by when they were recorded.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from capa_analyze.specimens.entries import (
    ConditioningEntry,
    Entry,
    EntryBase,
    MeasurementEntry,
    MountedEntry,
    OxidizedEntry,
    RegisteredEntry,
    RetiredEntry,
    TagsEntry,
    TestedEntry,
    is_foil_form,
)

Status = Literal["registered", "conditioning", "oxidized", "mounted", "tested", "retired"]
"""How far the specimen has gone, from its active entries."""

DRY_MASS_RULE: Final = (
    "lowest bare-wood mass (item wood) among active measurements made in preparation or at "
    "an unknown phase; the mean of one entry's repeat readings counts as one weighing"
)
_SIZE_RULE: Final = (
    "latest active {quantity} measurement of the {what} (item {item}) not made after the "
    "test, ordered by when it was made and then when it was recorded; mean of its readings"
)
_NOMINAL_RULE: Final = (
    "nominal {quantity} from the foil's registration; the foil (item foil) has no active "
    "{quantity} measurement"
)
FOIL_MASS_RULE: Final = (
    "latest active mass of the foil (item foil) not made after the test, ordered by when it "
    "was made and then when it was recorded; mean of its readings"
)
_TEST_MASS_RULE: Final = (
    "latest active {phase} mass of item {item} for run {run_id}, ordered by when it was made "
    "and then when it was recorded; mean of its readings"
)
_STAGES: Final[dict[type[EntryBase], int]] = {
    ConditioningEntry: 1,
    OxidizedEntry: 1,
    MountedEntry: 2,
    TestedEntry: 3,
}
_STATUS_BY_STAGE: Final[tuple[Status, ...]] = ("registered", "conditioning", "mounted", "tested")


class Derived(BaseModel):
    """A value computed from entries by a stated rule.

    Attributes:
        value: The value, in ``unit``.
        unit: Its unit.
        rule: The rule, in plain words.
        entries: Ids of the entries the value came from.
        entry_sha256: SHA-256 of each of those entry files, by id.
    """

    model_config = ConfigDict(frozen=True)

    value: float
    unit: str
    rule: str
    entries: tuple[str, ...]
    entry_sha256: dict[str, str]


@dataclass(frozen=True, slots=True)
class EntryRecord:
    """An entry as found in the database.

    Attributes:
        entry: The entry.
        sha256: SHA-256 of its file.
        path: Its file.
        active: False when another entry supersedes it.
        superseded_by: Ids of the entries that supersede it.
    """

    entry: Entry
    sha256: str
    path: Path
    active: bool = True
    superseded_by: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        """The entry id."""
        return self.entry.id


def order_key(entry: EntryBase) -> tuple[int, datetime, datetime, str]:
    """Sort key putting entries in the order they happened.

    Entries with no ``at`` come first. A date with no time counts as the start
    of that day. Times are compared as the clock read where they were taken.
    Ties go to the earlier recorded entry.
    """
    at = entry.at
    if at is None:
        return (0, datetime.min, entry.recorded_utc, entry.id)
    if isinstance(at, datetime):
        return (1, at.replace(tzinfo=None), entry.recorded_utc, entry.id)
    return (1, datetime.combine(at, time()), entry.recorded_utc, entry.id)


@dataclass(frozen=True, slots=True)
class Specimen:
    """One specimen and its history.

    Attributes:
        id: Specimen id, such as ``RO-70``.
        material: Material name.
        number: Specimen number.
        tags: Current tags, sorted.
        status: ``registered``, ``conditioning`` (``oxidized`` for a foil
            heated to grow its oxide), ``mounted``, ``tested`` or ``retired``:
            the furthest stage its active entries reach.
        entries: Every entry, active and superseded, in the order they happened.
        folder: The specimen's folder in the database.
        registration: Its active ``registered`` entry.
    """

    id: str
    material: str
    number: int
    tags: tuple[str, ...]
    status: Status
    entries: tuple[EntryRecord, ...]
    folder: Path
    registration: RegisteredEntry

    @property
    def is_foil(self) -> bool:
        """Whether this is a foil: registered with form ``foil``."""
        return is_foil_form(self.registration.form)

    @property
    def item(self) -> str:
        """The item its own measurements are of: ``foil`` for a foil, else ``wood``."""
        return "foil" if self.is_foil else "wood"

    def active(self) -> tuple[EntryRecord, ...]:
        """The entries no other entry supersedes, in the order they happened."""
        return tuple(r for r in self.entries if r.active)

    def mounting(self) -> MountedEntry | None:
        """Its latest active mounting, or None when it was not mounted."""
        found = [r.entry for r in self.entries if r.active and isinstance(r.entry, MountedEntry)]
        return found[-1] if found else None

    @property
    def foil_id(self) -> str | None:
        """The foil it is glued to, by its specimen id, from its latest active mounting."""
        mounting = self.mounting()
        return None if mounting is None else mounting.foil

    def oxidation(self) -> OxidizedEntry | None:
        """Its latest active oxidation step, or None."""
        found = [r.entry for r in self.entries if r.active and isinstance(r.entry, OxidizedEntry)]
        return found[-1] if found else None

    def record(self, entry_id: str) -> EntryRecord:
        """The entry with this id.

        Raises:
            KeyError: The specimen has no such entry.
        """
        for r in self.entries:
            if r.id == entry_id:
                return r
        raise KeyError(entry_id)

    def measurements(
        self, quantity: str | None = None, item: str | None = None, *, active_only: bool = True
    ) -> tuple[MeasurementEntry, ...]:
        """Measurement entries, optionally of one quantity and item, in the order they happened.

        Args:
            quantity: Only this quantity, such as ``mass``.
            item: Only this item, such as ``wood``.
            active_only: Leave out superseded entries.
        """
        out = []
        for r in self.entries:
            e = r.entry
            if not isinstance(e, MeasurementEntry) or (active_only and not r.active):
                continue
            if (quantity is None or e.quantity == quantity) and (item is None or e.item == item):
                out.append(e)
        return tuple(out)

    def run_ids(self) -> tuple[str, ...]:
        """Run ids named by its active ``tested`` entries."""
        return tuple(
            r.entry.run_id
            for r in self.entries
            if r.active and isinstance(r.entry, TestedEntry) and r.entry.run_id
        )

    def dry_mass(self) -> Derived | None:
        """The dry mass of the bare wood, g, or None when it has no such weighing.

        The rule: the lowest bare-wood (item ``wood``) mass among active
        measurements made in preparation or at an unknown phase. The mean of
        one entry's repeat readings counts as that weighing. Ties go to the
        earliest weighing.
        """
        candidates = [
            m for m in self.measurements("mass", "wood") if m.phase in ("preparation", None)
        ]
        if not candidates:
            return None
        lowest = min(candidates, key=lambda m: (m.value, order_key(m)))
        return self._derived(lowest, DRY_MASS_RULE)

    def diameter(self) -> Derived | None:
        """The bare-wood diameter (a foil's own), mm, or None when it is not known.

        The latest active item-``wood`` (for a foil, item-``foil``) diameter
        measurement not made after the test; the mean of its readings. A foil
        with no such measurement takes its registration's nominal diameter.
        """
        return self._latest_size("diameter")

    def thickness(self) -> Derived | None:
        """The bare-wood thickness (a foil's own), mm, or None when it is not known.

        As :meth:`diameter`, for the thickness.
        """
        return self._latest_size("thickness")

    def foil_mass(self) -> Derived | None:
        """The foil's mass, g, or None when the foil was not weighed.

        The latest active mass of item ``foil`` not made after the test: for a
        foil weighed before and after oxidation, the mass after. On a specimen
        that is not a foil, this is a foil mass logged on the specimen itself
        (imported entries); a foil with a record of its own holds its mass there.
        """
        candidates = [m for m in self.measurements("mass", "foil") if m.phase != "after_test"]
        return self._derived(candidates[-1], FOIL_MASS_RULE) if candidates else None

    def test_masses(self, run_id: str) -> dict[str, Derived]:
        """Masses weighed for one run, g, keyed ``"<phase>.<item>"``.

        For example ``"before_test.mounted"`` or ``"after_test.assembly"``.
        Only active mass measurements with phase ``before_test`` or
        ``after_test`` that name the run count; of several for one phase and
        item, the latest is used.

        Args:
            run_id: The run's id.
        """
        latest: dict[str, MeasurementEntry] = {}
        for m in self.measurements("mass"):
            if m.run_id != run_id or m.phase not in ("before_test", "after_test"):
                continue
            latest[f"{m.phase}.{m.item}"] = m  # measurements() is in time order
        return {
            key: self._derived(m, _TEST_MASS_RULE.format(phase=m.phase, item=m.item, run_id=run_id))
            for key, m in sorted(latest.items())
        }

    def _latest_size(self, quantity: Literal["diameter", "thickness"]) -> Derived | None:
        item = self.item
        candidates = [m for m in self.measurements(quantity, item) if m.phase != "after_test"]
        if candidates:
            what = "foil" if self.is_foil else "bare wood"
            rule = _SIZE_RULE.format(quantity=quantity, what=what, item=item)
            return self._derived(candidates[-1], rule)
        if not self.is_foil:
            return None
        reg = self.registration
        nominal = reg.nominal_diameter_mm if quantity == "diameter" else reg.nominal_thickness_mm
        if nominal is None:
            return None
        return Derived(
            value=nominal,
            unit="mm",
            rule=_NOMINAL_RULE.format(quantity=quantity),
            entries=(reg.id,),
            entry_sha256={reg.id: self.record(reg.id).sha256},
        )

    def _derived(self, entry: MeasurementEntry, rule: str) -> Derived:
        return Derived(
            value=entry.value,
            unit=entry.unit,
            rule=rule,
            entries=(entry.id,),
            entry_sha256={entry.id: self.record(entry.id).sha256},
        )


def assemble(
    specimen_id: str, folder: Path, found: Iterable[tuple[Entry, str, Path]]
) -> tuple[Specimen | None, list[str]]:
    """Build a specimen from the entries read from its folder.

    An entry is superseded when any entry of the specimen names it in
    ``supersedes``.

    Args:
        specimen_id: The specimen id (its folder name).
        folder: The specimen's folder.
        found: Each readable entry with the SHA-256 and path of its file.

    Returns:
        The specimen, or None when it has no active ``registered`` entry, and
        the problems found.
    """
    entries = sorted(found, key=lambda t: order_key(t[0]))
    problems: list[str] = []
    ids = {e.id for e, _, _ in entries}
    by: dict[str, list[str]] = {}
    for e, _, _ in entries:
        for old in e.supersedes:
            if old not in ids:
                problems.append(
                    f"{specimen_id}: entry {e.id} supersedes {old}, which is not among its "
                    "readable entries. Check whether that entry file is missing or unreadable."
                )
            by.setdefault(old, []).append(e.id)
    records = tuple(
        EntryRecord(e, sha, path, active=e.id not in by, superseded_by=tuple(by.get(e.id, ())))
        for e, sha, path in entries
    )
    registrations = [r.entry for r in records if r.active and isinstance(r.entry, RegisteredEntry)]
    if not registrations:
        if records:
            problems.append(
                f"{specimen_id}: has entries but no active registered entry, so it is left out. "
                "Add a registered entry for it, superseding the wrong one if there is one."
            )
        return None, problems
    if len(registrations) > 1:
        problems.append(
            f"{specimen_id}: has {len(registrations)} active registered entries; the latest is "
            "used. Supersede the wrong ones."
        )
    registration = registrations[-1]
    return (
        Specimen(
            id=specimen_id,
            material=registration.material,
            number=registration.number,
            tags=_tags(registration, records),
            status=_status(records),
            entries=records,
            folder=folder,
            registration=registration,
        ),
        problems,
    )


def _tags(registration: RegisteredEntry, records: Sequence[EntryRecord]) -> tuple[str, ...]:
    tags = set(registration.tags)
    for r in records:
        if r.active and isinstance(r.entry, TagsEntry):
            tags.update(r.entry.add)
            tags.difference_update(r.entry.remove)
    return tuple(sorted(tags))


def _status(records: Sequence[EntryRecord]) -> Status:
    active = [r.entry for r in records if r.active]
    if any(isinstance(e, RetiredEntry) for e in active):
        return "retired"
    stage = max((_STAGES.get(type(e), 0) for e in active), default=0)
    if stage == 1 and any(isinstance(e, OxidizedEntry) for e in active):
        return "oxidized"
    return _STATUS_BY_STAGE[stage]


def day_of(at: date | datetime | None) -> date | None:
    """The calendar day of an ``at`` value, or None when it is unknown."""
    if at is None:
        return None
    return at.date() if isinstance(at, datetime) else at
