---
description: The lab-wide specimen database. Its folder and entry format, foils and their defaults, how corrections work, the rules for dry mass and diameter, and how the legacy registry and samples workbook are imported.
---

# Specimen database

This page is the reference: the folder, the entry format and the rules. To
log a measurement, see [Log a specimen](../how-to/log-a-specimen.md).

The specimen database replaces the lab's samples spreadsheet. People log what
happens to each specimen as it happens: receipt and preparation, conditioning
and drying, dimensions and moisture, mounting, the test, and what was found
after it. Foils are kept the same way, each under its own id (see
[Foils](#foils)). It is one folder for the whole lab, kept apart from any
project, on a shared drive or in a git repository of its own.

- Each record is one small JSON file. Several lab computers can write at the
  same time, because no file is ever rewritten.
- Entries are never edited or deleted. A correction is a new entry that
  supersedes the wrong ones and says why.
- Derived values, such as the dry mass and the diameter, are never stored.
  They come from stated rules over the entries, and each one names the
  entries it used.
- The legacy registry and samples workbooks are imported once.

## Folder

```
<db>/
├── capa-specimens.toml
└── specimens/<SPECIMEN_ID>/
    ├── entries/<entry id>.json    one entry each
    └── files/                     photos, named by their SHA-256
```

`capa-specimens.toml` marks the folder as a database:

```toml
schema = 1
name = "Fire lab specimens"

[materials]
"Red Oak" = "RO"
"Douglas Fir" = "DF"
"Copper foil" = "CU"

[defaults."Copper foil"]
form = "foil"
batch = "C11000 copper, annealed"
nominal_thickness_mm = 0.0127
nominal_diameter_mm = 83.69
```

A specimen id is the material's prefix, a hyphen and the number: `RO-70`.
Red oak and Douglas fir share numbers, so the prefix is always part of the id.
To add a material, add a line under `[materials]`; this is the only file a
person edits by hand, and only one person should do it at a time.

A `[defaults."<material>"]` table is optional. It gives what a new specimen of
that material is registered with unless told otherwise: `form`, `batch`,
`nominal_diameter_mm`, `nominal_thickness_mm` and `tags`. Each new specimen's
`registered` entry holds the values, so changing a default later does not
change specimens already registered. `form = "foil"` makes the material's
specimens foils. Every lab computer needs a capa-analyze that knows
`[defaults]` before the table is added; an older one refuses to open the
database.

An entry id is the UTC time it was recorded, to the microsecond, and six
random hex digits: `20261119T203015123456Z_3fa9c1`. The file name is the id.

### How writing stays safe on a shared drive

- A new specimen takes its folder with one `mkdir`. If another computer took
  that number a moment earlier, the next number is used. A number given
  explicitly that is already taken is refused.
- An entry is written to a dot-file in its folder and renamed into place, so
  a reader sees the whole entry or nothing.
- Readers skip dot-files. A file that cannot be read is reported in
  `problems` and left out; it never stops the database from opening.
- The program keeps what it read in memory. `reload()` shows what other
  computers wrote since.

### In a git repository

The same folder can be a git repository, cloned on each lab computer.
Entries merge without conflicts, because every entry is a new file and none
is ever rewritten. A clone does not see a number another clone took until it
pulls, though, so two computers can register the same new specimen. The
database then reports that specimen as having two active `registered`
entries. Pull before registering specimens, and push soon after logging.

## Entries

Every entry has these fields:

| Field | Holds |
|---|---|
| `schema` | 1 |
| `id` | the entry id, also its file name |
| `specimen` | the specimen id |
| `kind` | one of the kinds below |
| `at` | when it happened: a time with its zone, a date only, or `null` when unknown |
| `recorded_utc` | when it was written to the database |
| `by` | who recorded it |
| `source` | for imported entries, `{file, sha256, key}`: the file, its hash, and what in it the entry holds |
| `note` | free text |
| `supersedes` | ids of earlier entries of the same specimen this one corrects |
| `reason` | why they are superseded (optional); required for `retired` |

| Kind | Fields |
|---|---|
| `registered` | `material`, `number`, `form` (such as `disk`; `foil` for a foil), `batch`, `label`, `nominal_diameter_mm`, `nominal_thickness_mm`, `tags` |
| `tags` | `add`, `remove` |
| `measurement` | `quantity`, `item`, `readings`, `unit`, `instrument`, `resolution`, `uncertainty`, `phase`, `run_id` |
| `conditioning` | `method` (`oven`, `vacuum_oven`, `desiccator`, `room`, `other`), `temperature_c`, `duration_h`, `pressure_kpa`, `relative_humidity` (%), `ended` |
| `oxidized` | a foil's oxidation: `temperature_c`, `duration_h` (time at temperature), `atmosphere` (such as `air`), `furnace`, `ended` |
| `mounted` | `foil` (the foil's id, such as `CU-12`) or `foil_number` (a foil with no record of its own), `adhesive`, `paint`, `retainer`, `insulation` |
| `tested` | `run_id` (`null` when not known), `bundle` (where the bundle was) |
| `photo` | `file` (`files/<sha256>.<suffix>`), `sha256`, `caption` |
| `note` | `text` |
| `retired` | `reason` (required) |

A measurement's `quantity` is `mass` (in g), `diameter` or `thickness` (in
mm), `moisture_content` (in %), or another quantity in words with its own
unit. A known quantity in another unit is refused, with a message to convert
it. `readings` holds one or more repeat readings. `item` says what was
measured:

| Item | What |
|---|---|
| `wood` | the bare wood disc |
| `wood_oven_dry` | the bare wood after oven drying |
| `wood_foil_adhesive` | the disc bonded to its foil, before painting |
| `mounted` | wood, adhesive, foil and paint; after the test, what is left on the foil |
| `foil` | the copper foil; a foil's own measurements are of this item |
| `insulation` | the insulation rings |
| `specimen_holder` | the sample cup |
| `retainer` | the retainer ring |
| `assembly` | all of the above together |
| `residue` | the char or ash left by the test |
| `copper` | the workbook's "Copper" after the test (foil or ring is not stated) |

`phase` is `preparation`, `before_test`, `after_test`, or `null` when not
known. Before- and after-test measurements name their `run_id`.

## Corrections

An entry is **superseded** when another entry of the same specimen lists it in
`supersedes`. It stays on disk and in the history, marked superseded, and no
longer counts anywhere. The correcting entry can be of any kind: a corrected
weighing, or a note saying the weighing was wrong. To undo a retirement,
supersede the `retired` entry with a note.

A specimen's **status** is the furthest stage its active entries reach:
`registered`, `conditioning` (`oxidized` for an oxidized foil), `mounted`,
`tested`, or `retired` when an active `retired` entry exists.

## Derived values

Entries are put in the order they happened: entries with no `at` first, a
date with no time as the start of that day, and ties in the order they were
recorded. A value derived from them carries its rule in words, the ids of the
entries it used and the SHA-256 of those entry files.

| Value | Rule |
|---|---|
| `dry_mass()`, g | the lowest bare-wood (item `wood`) mass among active measurements with phase `preparation` or unknown; the mean of one entry's repeat readings counts as one weighing |
| `diameter()`, `thickness()`, mm | the latest active item-`wood` measurement not made after the test; the mean of its readings. For a foil, item `foil`, and when it has no such measurement, its registration's nominal value |
| `foil_mass()`, g | the latest active item-`foil` mass not made after the test: for a foil weighed before and after oxidation, the mass after |
| `test_masses(run_id)`, g | for each phase (`before_test`, `after_test`) and item, the latest active mass measurement naming the run, keyed `"<phase>.<item>"` |

The mean of one reading is that reading exactly, so a diameter of
69.09646666666666 mm comes back as exactly that number.

A wood specimen's diameter never falls back to a nominal value here:
processing has its own fallback for a disc with no measured diameter, and
reports it with [`DIAMETER_SOURCE`](qa-codes.md#diameter_source).

## Foils

A foil is a specimen registered with `form = "foil"`, under a material of its
own such as `"Copper foil" = "CU"`. Its number is the one written on it, so
foil 12 is `CU-12`. It is registered, weighed and oxidized under that id, and
can have photos and notes like any specimen.

- Foils are usually cut to a template from stock of a stated thickness, so a
  foil's diameter and thickness come from its registration's nominal values
  until it is measured. The material's [defaults](#folder) fill those in at
  registration. A foil measured later (item `foil`) takes the measurement.
- An `oxidized` entry records the oxidation; the foil's status becomes
  `oxidized`.
- The specimen glued to a foil names it in its `mounted` entry: `foil =
  "CU-12"`. The database refuses a foil that is not registered, is not a
  foil, is retired, or is already glued to another specimen (a foil is used
  once), and a second foil for a specimen that has one, unless the new
  mounting supersedes the old ones.
- `foil_of(specimen_id)` gives a specimen's foil and `glued_to(foil_id)` the
  specimen on a foil. A foil glued to two specimens, which two computers can
  write before they see each other's entries, is reported in `problems`.
- `resolve_foil("12")` gives `CU-12` when the database has one foil material.

Processing does not read foil records: the bonded-region filter takes the
foil's material and thickness from the
[instrument registry](instrument-registry.md).

## Finding the specimen of a run

`find_for_run(run_id, sample_id, material)` tries, in order:

1. a `tested` entry naming the run;
2. the trailing `<PREFIX>-<number>` of the bundle's sample id (`OX25_RO-70`
   gives `RO-70`), only when the bundle's material is the specimen's.

It never matches by number alone. The result says which way it matched and
lists anything to check, such as the specimen having been tested in another
run. One run can be linked to only one specimen.

## From Python

```python
from capa_analyze.specimens import MeasurementEntry, MountedEntry, OxidizedEntry, SpecimenDatabase

db = SpecimenDatabase.open("/lab/share/specimens")
s = db.register("Red Oak", by="gb", form="disk", nominal_thickness_mm=7.0)
foils = db.register_many("Copper foil", 20, number=120, by="gb")  # CU-120 to CU-139
db.add(
    MeasurementEntry(
        specimen=s.id,
        by="gb",
        quantity="mass",
        item="wood",
        readings=(17.47692,),
        instrument="analytical",
        phase="preparation",
    )
)
db.get(s.id).dry_mass()  # Derived(value=17.47692, unit='g', rule=..., entries=(...))
db.supersede(old_id, corrected_entry, reason="typed 17.60702 for 17.50702")
db.add_photo(s.id, "back face.jpg", caption="after the test", by="gb")
db.add(OxidizedEntry(specimen="CU-120", by="gb", temperature_c=400, duration_h=2, atmosphere="air"))
db.add(MountedEntry(specimen=s.id, by="gb", foil="CU-120", adhesive="Resbond 904"))
db.foil_of(s.id).foil_mass()  # the foil's mass, from its own record
```

## Balances

An entry stores a balance by a short name. CAPA Analyzer, the history and the
Excel export show it by kind and resolution, the smallest step it reads.

| `instrument` | Shown as | `resolution` (g) |
|---|---|---|
| `analytical` | Semi-micro balance (0.01 mg) | 0.00001 |
| `high_capacity` | Precision balance (10 mg) | 0.01 |

A mass logged with either one, in CAPA Analyzer, on the command line or by
import, records that `resolution`.

## Importing the legacy files

```python
from capa_analyze.specimens.importers import import_registry, import_samples_workbook

import_registry(db, "data/capa/red_oak/specimens.toml", by="gb")
import_samples_workbook(db, "data/capa/red_oak/samples.xlsx", "Red Oak", by="gb")
```

Import the registry first, then the workbook: the registry's weighings give
the dry mass, and the workbook's `Dry Mass (g)` counts only for a specimen
with none.
Reading `.xlsx` needs the `excel` extra.

Each import returns a report: the keys `written`, the keys `skipped`, and
`problems`. Importing a file again is safe. A key already imported with the
same value is skipped; a key whose value changed is reported as a problem and
nothing is written, so a correction made in the database is never undone. The
source files are only read.

### Registry (`specimens.toml`)

| Registry | Entry |
|---|---|
| `[specimens.<ID>]`, `number`, `nominal_thickness_mm` | `registered` |
| `weighings[]` | `measurement`: mass, the weighing's `item`, `balance` as instrument, with its [resolution](#balances), `date` as `at`, `note`, phase `preparation` |
| `foil_number` | `mounted` with that foil |
| `foil_mass_g` | `measurement`: mass of item `foil`, phase `preparation` |
| `note` | `note` |
| `[...test]` `run_id`, `bundle`, `note` | `tested`, dated by the run id |
| `[...test.before]` / `[...test.after]` `mounted_mass_g`, `insulation_mass_g`, `specimen_holder_mass_g`, `retainer_mass_g`, `assembly_mass_g` | `measurement`: mass of that item, phase `before_test` / `after_test`, with the run id |
| `[...test.after]` `ash_mass_g`, `ash_thickness_mm` | `measurement`: mass and thickness of item `residue`, `after_test` |
| `[...test.before]` `initial_mass_g` | not imported: it is the dry mass as typed at the rig, rounded, and would become the lowest weighing |
| `dry_mass_g`, `dry_mass_date` | not stored; each specimen's `dry_mass()` is checked against them and a difference is a problem |

Keys look like `registry:RO-70/weighing/2026-10-06/wood` (a second weighing
of the same item on the same day gets `#2`) and
`registry:RO-70/test/after/mounted_mass_g`.

### Samples workbook (`samples.xlsx`)

The first sheet is read. A row without a `Sample No.` (the summary rows at
the bottom) is skipped. A specimen not yet in the database is registered.
Numbers are imported exactly as read; a text cell that holds a number (such
as `"124.5"`) is read as that number; `-` and empty cells are skipped. No
workbook value has a date or a run id, so `at` and `run_id` stay empty.

| Column | Entry |
|---|---|
| `Sample No.` | the specimen number; `registered` when new |
| `Diam. (mm)` | diameter of item `wood`, one reading, phase `preparation` |
| `Thickness (mm)` | thickness of item `wood`, `preparation` |
| `Dry Mass (g)` | mass of item `wood`, `preparation`, **only when the specimen has no bare-wood weighing**; otherwise skipped and compared with the dry mass (a difference over 1e-9 g is a problem) |
| `Oven Dry Mass (g)` | mass of item `wood_oven_dry`, `preparation` |
| `MC from Dessicator (%)`, `MC (%)` | moisture content of item `wood`, %, `preparation` |
| `Foil No.`, `Epoxy` | `mounted` (foil number, adhesive) when the specimen has none; a different foil number is a problem |
| `Assembly Mass after Epoxy` | mass of item `wood_foil_adhesive`, `preparation` |
| `Assembly Mass after Paint` | mass of item `mounted`, `preparation` |
| `Insulation Mass` | mass of item `insulation`, `before_test` |
| `Sample Cup Mass` | mass of item `specimen_holder`, `before_test` |
| `Sample Assembly Mass` | mass of item `assembly`, `before_test` |
| `Sample Assembly After Mass` | mass of item `assembly`, `after_test` |
| `Sample After Mass` | mass of item `mounted`, `after_test` (the lab's "sample" is the mounted disc) |
| `Insulation After Mass` | mass of item `insulation`, `after_test` |
| `Copper After Mass` | mass of item `copper`, `after_test` |
| `Sample Cup After Mass` | mass of item `specimen_holder`, `after_test` |
| `Diam after (mm)` | diameter of item `residue`, `after_test` |
| `Thickness after (mm)` | thickness of item `residue`, `after_test` |
| any after-test column | also a `tested` entry with no run id, when the specimen has none |
| `Sample Dim`, `Sample After Thickness` | a note with the value: the workbook does not state their unit |
| `Notes` | `note` |
| `Volume (m^3)`, `Density`, `Epoxy Mass`, `Char Density`, `Density after (kg/m^3)`, `Sample Assembly Mass Loss`, `Char Yield` | not imported: computed from other columns; a cell holding words instead of a number is kept as a note |
| any other column | not imported; reported as a problem |

Keys look like `workbook:RO-70/Diam. (mm)`.

## Working with the database

- **CAPA Analyzer**: the Specimens tab (also from View, Specimen database, without a run open)
  lists the specimens and foils with their derived mass and diameter and what
  each is glued to, shows each one's history, registers several alike at once,
  and logs measurements, conditioning steps, oxidation and mounting (for one
  selected specimen or several), photos and notes. A correction of a
  measurement, a conditioning or oxidation step or a mounting keeps the old
  entry, struck through.
- **Command line**: `capa-analyze specimens init | use | import | list | show |
  log | export`.
- **Excel view**: `capa-analyze specimens export specimens.xlsx` (or Export in
  the Specimens tab) writes a workbook with a Specimens sheet (derived values,
  and each row's foil: what it is glued to, the foil's mass and oxidation)
  and an Entries sheet (every entry, superseded ones marked). It is a view; the
  database stays the record.
- **Processing** reads the dry mass and diameter from the database the project
  names, else the user's default (`specimens use`), and records the entries it
  used in each revision's provenance.
