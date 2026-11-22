---
description: How photos, masses and notes made after a CAPA test are added to its bundle, and the format they are kept in.
---

# Adding to a run after the test

Photos of the specimen, the residue mass and notes such as when ignition was
seen often exist only after the test. They can be kept with the run without
touching what was recorded: each addition goes into its own sealed folder in
the bundle.

## In the application

Open the run, then press **Add photos, masses or notes…** under the run facts
(or File, Add photos, masses or notes…). Add any of the following, with an
optional one-line reason:

- files to copy in, such as photos from a phone;
- files already in the run folder that no seal covers, such as photos copied
  in by hand (ticked by default; they stay where they are);
- measurements: name, value, unit, optional uncertainty and note;
- notes, optionally with the run time they refer to.

The run facts then list the addition, and the photos no longer show as extra
files.

## From the command line

```sh
capa-analyze add <bundle> --reason "post-test photos and residue mass" \
    --file "back face.jpg" --adopt-extra \
    --measure "residue mass=4.1234 g" --measure "char thickness=5.1±0.2 mm" \
    --observe "312 s: flaming ignition" --observe "char cracked in the middle"
```

`--adopt PATH` adopts one file by its path in the bundle; `--adopt-extra`
adopts every file no seal covers. `capa-analyze inspect` lists additions and
`capa-analyze verify` checks them.

## What is written

```
<bundle>/addenda/<id>/
├── addendum.json
├── addendum.sha256
└── files/
```

`<id>` is the UTC time and six random hex digits, for example
`2026-11-19T231502_3fa9c1`. `addendum.json`:

| Field | Holds |
|---|---|
| `format` | 1 |
| `id`, `run_id` | the addition and the run |
| `seal_digest` | SHA-256 of the bundle's `manifest.sha256` when the addition was made |
| `created_utc`, `author`, `reason` | when, who and why (`reason` is `""` when none was given) |
| `tool` | program, version, whether it was a development install |
| `files` | each file's path from the bundle root, `sha256`, `bytes`, `kind` (`photo`, `data`, `file`), `note`, `origin` (`added` or `adopted`) |
| `measurements` | `name`, `value`, `unit`, `uncertainty`, `note` |
| `observations` | `text`, `run_time_s` |

`addendum.sha256` has one `sha256sum` line for `addendum.json` and for each
file, with paths from the bundle root, so from the bundle folder

```sh
sha256sum -c addenda/<id>/addendum.sha256
```

checks the addition without capa-analyze.

## Rules

- Only a sealed bundle takes additions.
- `manifest.json`, `manifest.sha256` and every recorded file are never
  changed, so the run's identity and the results computed from it stay valid.
- An addition is never edited. To correct one, add another that says so.
- Files of the recording's own seal and SQLite side files (`-shm`, `-wal`)
  cannot be adopted.
- An addition written for another copy of the run (another seal digest) is
  reported as not valid.

## Masses that processing reads

Processing takes a specimen's dry mass and diameter from the specimen
database. When the database has no value, a measurement in a valid addition
is used instead, and the result names the addition in its provenance:

| Measurement name | Unit | Used as |
|---|---|---|
| `dry mass` (or `specimen dry mass`) | g | the dry mass for the reference shift |
| `diameter` (or `specimen diameter`) | mm | the diameter for the exposed area |

The latest valid addition wins. Other measurements, such as a residue mass,
are kept with the run and shown, but not used in processing yet.
