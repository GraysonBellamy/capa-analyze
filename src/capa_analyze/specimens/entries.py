"""Entries of the specimen database: one small JSON file per thing that happened.

Every event in a specimen's life (receipt, conditioning, a weighing, a foil's
oxidation, mounting, the test, a photo, a note) is one entry. An entry is written once and never
changed. A correction is a new entry that names the entries it **supersedes**,
with an optional reason; the old entries stay on disk, marked superseded.

Each entry has a ``kind`` and the fields of that kind, plus the common fields
of :class:`EntryBase`. The JSON file holds exactly the model's fields, with
``schema`` for the schema number. Derived values such as the dry mass are
never stored; :mod:`capa_analyze.specimens.specimen` computes them from the
entries.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Any, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

SCHEMA: Final = 1
"""Schema number written into every entry."""

ENTRY_ID: Final = re.compile(r"^\d{8}T\d{12}Z_[0-9a-f]{6}$")
"""Entry id: UTC ``yyyymmddTHHMMSSffffffZ``, an underscore and six hex digits."""

SPECIMEN_ID: Final = re.compile(r"^(?P<prefix>[A-Z][A-Z0-9]*)-(?P<number>0|[1-9][0-9]*)$")
"""Specimen id: material prefix, a hyphen and the number, such as ``RO-70``."""

QUANTITY_UNITS: Final[dict[str, str]] = {
    "mass": "g",
    "diameter": "mm",
    "thickness": "mm",
    "moisture_content": "%",
}
"""The unit each known quantity is recorded in. Other quantities name their own."""

BALANCES: Final[dict[str, tuple[str, float]]] = {
    "analytical": ("Semi-micro balance (0.01 mg)", 0.00001),
    "high_capacity": ("Precision balance (10 mg)", 0.01),
}
"""The lab's balances, by the name an entry stores: the name shown to people, and
the smallest step the balance reads, g."""

INCH_UNITS: Final = frozenset({"in", "inch", "inches", '"'})
"""Ways of writing inches. A length read in inches is stored in millimetres."""

FOIL_FORM: Final = "foil"
"""The registered ``form`` of a foil: specimens are glued to foils."""


def is_foil_form(form: str | None) -> bool:
    """Whether a registered form marks a foil, however it is capitalised."""
    return form is not None and form.strip().casefold() == FOIL_FORM


Phase = Literal["preparation", "before_test", "after_test"]
"""When in the specimen's life a measurement was made."""

ConditioningMethod = Literal["oven", "vacuum_oven", "desiccator", "room", "other"]

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PHOTO_FILE = re.compile(r"^files/[0-9a-f]{64}(\.[a-z0-9]{1,10})?$")


def is_inches(unit: str) -> bool:
    """Whether the unit is inches, however it is written."""
    return unit.strip().lower() in INCH_UNITS


def inches_to_mm(readings: Iterable[float]) -> tuple[float, ...]:
    """Readings in inches as millimetres: 25.4 exactly, worked in decimal."""
    return tuple(float(Decimal(repr(float(r))) * Decimal("25.4")) for r in readings)


def instrument_name(instrument: str) -> str:
    """The name to show for an entry's instrument: a lab balance by kind and resolution."""
    known = BALANCES.get(instrument)
    return instrument if known is None else known[0]


def balance_resolution(instrument: str | None, unit: str) -> float | None:
    """The smallest step, g, a lab balance reads; None for anything else."""
    known = BALANCES.get(instrument or "")
    return None if known is None or unit != "g" else known[1]


def entry_id_for(moment: datetime, suffix: str) -> str:
    """The entry id for a UTC moment and six hex digits.

    Args:
        moment: When the entry is recorded; converted to UTC.
        suffix: Six lowercase hex digits that keep ids written in the same
            microsecond apart.
    """
    return f"{moment.astimezone(UTC).strftime('%Y%m%dT%H%M%S%fZ')}_{suffix}"


def _parse_when(value: Any) -> Any:
    # JSON holds dates and times as text; a ten-character value is a date only.
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return date.fromisoformat(text) if len(text) == 10 else datetime.fromisoformat(text)
    return value


def _require_zone(value: datetime | date | None) -> datetime | date | None:
    if isinstance(value, datetime) and value.utcoffset() is None:
        raise ValueError("give the time with its time zone, or give only the date")
    return value


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("give the time with its time zone")
    return value.astimezone(UTC)


When = Annotated[
    datetime | date | None, BeforeValidator(_parse_when), AfterValidator(_require_zone)
]
"""When something happened: a time with its zone, a date only, or None when unknown."""

UtcTime = Annotated[datetime, AfterValidator(_utc)]


def _text(value: str | None) -> str | None:
    if value is not None and not value.strip():
        raise ValueError("must not be blank")
    return value


class Source(BaseModel):
    """Where an imported entry came from.

    Attributes:
        file: The imported file, as an absolute path on the computer that imported it.
        sha256: SHA-256 of the whole file when it was imported.
        key: What in the file the entry holds, such as
            ``registry:RO-70/weighing/2026-10-06/wood``. A re-import finds earlier
            imports by this key.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file: str = Field(min_length=1)
    sha256: str = Field(pattern=_SHA256.pattern)
    key: str = Field(min_length=1)


class EntryBase(BaseModel):
    """Fields every entry has.

    Attributes:
        schema_version: Schema number, written as ``schema``.
        id: The entry id, which is also its file name without ``.json``.
            Empty until the database writes the entry.
        specimen: The specimen id, such as ``RO-70``.
        kind: What sort of entry it is.
        at: When it happened: a time with its zone, a date only, or None when
            unknown (imported values often have only a date, or nothing).
        recorded_utc: When it was written to the database, in UTC. The
            database sets it on writing.
        by: Who recorded it.
        source: The imported file and the place in it, for imported entries.
        note: Free text.
        supersedes: Ids of earlier entries of the same specimen this one corrects.
        reason: Why those entries are superseded (optional), or why the
            specimen is retired (required for that kind).
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, allow_inf_nan=False
    )

    schema_version: Literal[1] = Field(default=SCHEMA, alias="schema")
    id: str = ""
    specimen: str = Field(pattern=SPECIMEN_ID.pattern)
    kind: str
    at: When = None
    recorded_utc: UtcTime = Field(default_factory=lambda: datetime.now(UTC))
    by: str = Field(min_length=1)
    source: Source | None = None
    note: str | None = None
    supersedes: tuple[str, ...] = ()
    reason: str | None = None

    @field_validator("by")
    @classmethod
    def _by_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("say who recorded the entry")
        return value

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if value and not ENTRY_ID.match(value):
            raise ValueError("is not an entry id (yyyymmddTHHMMSSffffffZ_xxxxxx)")
        return value

    @field_validator("supersedes")
    @classmethod
    def _supersedes_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for item in value:
            if not ENTRY_ID.match(item):
                raise ValueError(f"{item!r} is not an entry id")
        if len(set(value)) != len(value):
            raise ValueError("names an entry twice")
        return value

    @model_validator(mode="after")
    def _not_self_superseding(self) -> Self:
        if self.id and self.id in self.supersedes:
            raise ValueError("an entry cannot supersede itself")
        return self


class RegisteredEntry(EntryBase):
    """The specimen exists: received or cut, and given its id.

    Attributes:
        material: Material name as listed in the database's ``[materials]``.
        number: Specimen number; the id is ``<prefix>-<number>``.
        form: Shape, such as ``disk``. ``foil`` marks a foil: specimens are
            glued to foils, and a foil's own measurements are of item ``foil``.
        batch: Batch, board or supplier, in words.
        label: What is written on the specimen, when it differs from the id.
        nominal_diameter_mm: Intended diameter, mm.
        nominal_thickness_mm: Intended thickness, mm.
        tags: Initial tags.
    """

    kind: Literal["registered"] = "registered"
    material: str = Field(min_length=1)
    number: int = Field(ge=0)
    form: str | None = None
    batch: str | None = None
    label: str | None = None
    nominal_diameter_mm: float | None = Field(default=None, gt=0)
    nominal_thickness_mm: float | None = Field(default=None, gt=0)
    tags: tuple[str, ...] = ()

    @field_validator("tags")
    @classmethod
    def _tags_not_blank(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not t.strip() for t in value):
            raise ValueError("a tag must not be blank")
        return value


class TagsEntry(EntryBase):
    """Tags added to or removed from the specimen.

    Attributes:
        add: Tags to add.
        remove: Tags to remove.
    """

    kind: Literal["tags"] = "tags"
    add: tuple[str, ...] = ()
    remove: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _something(self) -> Self:
        if not (self.add or self.remove):
            raise ValueError("name at least one tag to add or remove")
        if any(not t.strip() for t in self.add + self.remove):
            raise ValueError("a tag must not be blank")
        return self


class MeasurementEntry(EntryBase):
    """A measured quantity: a weighing, a caliper reading, a moisture content.

    Attributes:
        quantity: ``mass``, ``diameter``, ``thickness``, ``moisture_content``,
            or another quantity named in words.
        item: What was measured: ``wood``, ``wood_foil_adhesive``, ``mounted``,
            ``assembly``, ``foil``, ``insulation``, ``specimen_holder``,
            ``retainer``, ``residue``, ``wood_oven_dry`` or another name.
        readings: One or more repeat readings, in ``unit``.
        unit: ``g`` for mass, ``mm`` for diameter and thickness, ``%`` for
            moisture content; filled in for those when left empty. Other
            quantities must give theirs.
        instrument: The instrument, such as ``analytical`` or
            ``high_capacity`` (balances) or ``caliper``.
        resolution: Smallest step the instrument shows, in ``unit``.
        uncertainty: Standard uncertainty of one reading, in ``unit``.
        phase: ``preparation``, ``before_test``, ``after_test``, or None when
            not known.
        run_id: The run the measurement belongs to, for before- and after-test
            measurements.
    """

    kind: Literal["measurement"] = "measurement"
    quantity: str = Field(min_length=1)
    item: str = Field(min_length=1)
    readings: tuple[float, ...] = Field(min_length=1)
    unit: str = ""
    instrument: str | None = None
    resolution: float | None = Field(default=None, gt=0)
    uncertainty: float | None = Field(default=None, ge=0)
    phase: Phase | None = None
    run_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_unit(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("unit"):
            unit = QUANTITY_UNITS.get(str(data.get("quantity", "")))
            if unit is not None:
                return {**data, "unit": unit}
        return data

    @model_validator(mode="after")
    def _check_unit(self) -> Self:
        expected = QUANTITY_UNITS.get(self.quantity)
        if expected is not None and self.unit != expected:
            raise ValueError(
                f"{self.quantity} is recorded in {expected}, not {self.unit!r}; "
                f"convert the readings to {expected}"
            )
        if not self.unit.strip():
            raise ValueError(f"give the unit of {self.quantity!r}")
        if self.quantity == "mass" and min(self.readings) < 0:
            raise ValueError("a mass cannot be negative")
        if self.quantity in ("diameter", "thickness") and min(self.readings) <= 0:
            raise ValueError(f"a {self.quantity} must be greater than zero")
        return self

    @property
    def value(self) -> float:
        """Mean of the readings, in ``unit``; exactly the reading when there is one."""
        return math.fsum(self.readings) / len(self.readings)


class ConditioningEntry(EntryBase):
    """The specimen was dried or conditioned.

    Attributes:
        method: ``oven``, ``vacuum_oven``, ``desiccator``, ``room`` or ``other``.
        temperature_c: Temperature, °C.
        duration_h: How long, hours.
        pressure_kpa: Absolute pressure, kPa (vacuum oven).
        relative_humidity: Relative humidity, percent.
        ended: When it ended, when known.
    """

    kind: Literal["conditioning"] = "conditioning"
    method: ConditioningMethod
    temperature_c: float | None = None
    duration_h: float | None = Field(default=None, ge=0)
    pressure_kpa: float | None = Field(default=None, ge=0)
    relative_humidity: float | None = Field(default=None, ge=0, le=100)
    ended: When = None


class OxidizedEntry(EntryBase):
    """The foil was heated to grow its oxide layer before it was glued.

    Attributes:
        temperature_c: Furnace temperature, °C.
        duration_h: Time at that temperature, hours.
        atmosphere: The gas around the foil, such as ``air``.
        furnace: The furnace or oven used.
        ended: When it ended, when known.
    """

    kind: Literal["oxidized"] = "oxidized"
    temperature_c: float | None = None
    duration_h: float | None = Field(default=None, ge=0)
    atmosphere: str | None = None
    furnace: str | None = None
    ended: When = None


class MountedEntry(EntryBase):
    """The specimen was bonded to its foil and prepared for the holder.

    Attributes:
        foil: The foil it is glued to, as that foil's specimen id (``CU-12``).
        foil_number: Number of the foil it is bonded to, when the foil has no
            record of its own (imported entries, or a database without foils).
        adhesive: Adhesive, such as ``Resbond 904``.
        paint: Paint on the exposed face.
        retainer: Retainer ring used.
        insulation: Insulation used.
    """

    kind: Literal["mounted"] = "mounted"
    foil: str | None = Field(default=None, pattern=SPECIMEN_ID.pattern)
    foil_number: int | None = Field(default=None, ge=0)
    adhesive: str | None = None
    paint: str | None = None
    retainer: str | None = None
    insulation: str | None = None

    @model_validator(mode="after")
    def _one_foil(self) -> Self:
        if self.foil is not None and self.foil_number is not None:
            raise ValueError("give the foil's id or its number, not both")
        if self.foil is not None and self.foil == self.specimen:
            raise ValueError("a specimen cannot be glued to itself")
        return self

    @property
    def foil_label(self) -> str | None:
        """The foil as people name it: ``CU-12``, or ``foil 114`` without a record."""
        if self.foil is not None:
            return self.foil
        return None if self.foil_number is None else f"foil {self.foil_number}"


class TestedEntry(EntryBase):
    """The specimen was tested.

    Attributes:
        run_id: The run's id, such as ``2026-11-09_154440_OX25_RO-70``; None
            when the run is not known (some imported tests).
        bundle: Where the run bundle was, as a hint for finding it.
    """

    __test__ = False  # not a pytest test class, despite the name

    kind: Literal["tested"] = "tested"
    run_id: str | None = None
    bundle: str | None = None

    @field_validator("run_id")
    @classmethod
    def _run_id_not_blank(cls, value: str | None) -> str | None:
        return _text(value)


class PhotoEntry(EntryBase):
    """A photo of the specimen, copied into its ``files`` folder.

    Attributes:
        file: Path from the specimen folder, ``files/<sha256>.<suffix>``.
        sha256: SHA-256 of the file.
        caption: What the photo shows.
    """

    kind: Literal["photo"] = "photo"
    file: str = Field(pattern=_PHOTO_FILE.pattern)
    sha256: str = Field(pattern=_SHA256.pattern)
    caption: str | None = None


class NoteEntry(EntryBase):
    """Something a person wants kept with the specimen.

    Attributes:
        text: The note.
    """

    kind: Literal["note"] = "note"
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a note must not be blank")
        return value


class RetiredEntry(EntryBase):
    """The specimen is out of use: broken, lost or used up.

    Its ``reason`` (the common field) says why and is required here.
    """

    kind: Literal["retired"] = "retired"

    @model_validator(mode="after")
    def _needs_reason(self) -> Self:
        if not (self.reason and self.reason.strip()):
            raise ValueError("say why the specimen is retired")
        return self


Entry = Annotated[
    RegisteredEntry
    | TagsEntry
    | MeasurementEntry
    | ConditioningEntry
    | OxidizedEntry
    | MountedEntry
    | TestedEntry
    | PhotoEntry
    | NoteEntry
    | RetiredEntry,
    Field(discriminator="kind"),
]
"""Any entry, told apart by its ``kind``."""

ENTRY_KINDS: Final[dict[str, type[EntryBase]]] = {
    "registered": RegisteredEntry,
    "tags": TagsEntry,
    "measurement": MeasurementEntry,
    "conditioning": ConditioningEntry,
    "oxidized": OxidizedEntry,
    "mounted": MountedEntry,
    "tested": TestedEntry,
    "photo": PhotoEntry,
    "note": NoteEntry,
    "retired": RetiredEntry,
}
"""Each kind and its model."""

_ADAPTER: TypeAdapter[Entry] = TypeAdapter(Entry)


def parse_entry(data: object) -> Entry:
    """Validate a mapping as an entry of any kind.

    Raises:
        pydantic.ValidationError: The data is not a valid entry.
    """
    return _ADAPTER.validate_python(data)


def entry_from_json(data: str | bytes) -> Entry:
    """Read an entry from the text of its JSON file.

    Raises:
        pydantic.ValidationError: The text is not a valid entry.
    """
    return _ADAPTER.validate_json(data)


def entry_to_json(entry: EntryBase) -> bytes:
    """The bytes of an entry's JSON file: UTF-8, indented, ending in a newline."""
    return entry.model_dump_json(by_alias=True, indent=2).encode("utf-8") + b"\n"
