---
description: Whether a run needs a band table, where it comes from, how to import it, its format, and how a revision names the table it used.
---

# Band table

The back-face temperature needs the background the foil reflects toward the
camera. A band table holds that background as measured for one run.

## Do you need one?

No. By default a run's background comes from its own **camera bands**, the
band table capa-analyze makes from the run's IR frames. A run whose camera bands
cannot be used takes its background from the fraction table, a fixed rule, and
shows the findings [`CAMERA_BANDS_REFUSED`](qa-codes.md#camera_bands_refused)
and [`BACKGROUND_UNMEASURED`](qa-codes.md#background_unmeasured). An imported
table is used only when you name it.

A table comes from one of two places. The **imported** kind is made outside
capa-analyze, by the lab's cavity model (the script
`scripts/capa_cavity_field.py reflection` in the lab's research code), one
table per run. The **camera bands** are made by capa-analyze itself, from the
run's own IR frames: the [cavity bands](cavity-bands.md) stage reads each
surface of the cavity under the face through the run, and every revision it
ran in holds the run's table (`band_table_camera.npz`). The camera bands are the
default (`ir.radiometry.background.provider = "auto"`). An imported table is
used only when named: `ir.radiometry.background.provider = "band_table"`
(the run's only imported table, or the one `table` names). capa-analyze uses a
table as it is for the frames it covers; the fraction table serves the rest.

## Importing

In CAPA Analyzer, File, Import band tables… picks a folder (the cavity model writes
one `.npz` per run, named by run id) and lists each table with the project's run
it is for and what importing it would do; nothing is written until Import. The
same from the command line, for a folder or for one table:

```sh
capa-analyze inputs import-band-tables FOLDER -p PROJECT --reason "cavity field, pass 3"
capa-analyze inputs import-band-table RUN TABLE.npz -p PROJECT --reason "cavity field, 4 iterations"
```

A table is matched to the run it names (`meta.run`), else to its file name.
Files in the folder that are not band tables, and tables for runs the project
does not have, are listed and left out; subfolders are not searched.

A run with an imported band table is processed with it only when the recipe
names it (`ir.radiometry.background.provider = "band_table"`); the default is
the run's camera bands. Projects processed when the default was the imported
table show their results as out of date until processed again, and then move
to camera bands; to keep the imported table, name it for the run or the project.

The file is stored by its SHA-256 under `inputs/<run_id>/band_table/` with a
record of who imported it, when and from where. A table whose `meta.run`
names another run is refused. The recipe a revision records names the table by
digest (`ir.radiometry.background.table = "sha256:…"`); a run's settings can
name an older one to go back to it (importing a table again that was imported
before keeps its first import date, so it does not become the latest). Every revision records the digest, so it states exactly
which generation of the table it used: the cavity model reads foil
temperatures from an earlier retrieval, and the iteration to a fixed point
stays with the cavity model.

## Format

A NumPy `.npz` file with these arrays, as the cavity model writes them:

| Array | Shape | Meaning |
|---|---|---|
| `t` | rows | time of each row, seconds from exposure start (the first balance sample in the exposure window), increasing |
| `TJ` | rows × bands | radiosity temperature of each band, K |
| `w` | bands | view factor of each band to the receiver |
| `band_names` | bands | band names; their prefixes group them (`bore_`, `ringunder_`, `cupfloor_edge`, `holderbore_`, `holderunder_`, `cooledwall`, `gap_mouth`, `aperture`) |
| `camera_mask` | bands | bands read from camera frames: an imported table's shift together in the Monte Carlo (σ 15 K by default) |
| `tube_mask` | bands | bands that follow the inner-wall thermocouple draw |
| `T_wall_nominal` | rows | the wall temperature the table was made with, K |
| `covered` | rows | rows where the bands were measured |
| `meta` | scalar | JSON text: `run`, `case`, `receiver`, `iterations`, and notes |

Other arrays (the cavity model also writes `aperture_mask` and
`T_open_nominal`) are kept but not read. A camera-band table also holds how each
uncertain input of its geometry moves each band: `shifts` (inputs × rows ×
bands, K), `shift_names` and `shift_kinds` (`normal`: by one standard
uncertainty; `uniform`: the whole of a one-sided range); see
[their uncertainty](cavity-bands.md).

## How it is used

An imported table and the camera bands are used the same way.

At each frame time the band temperatures and the nominal wall are
interpolated from the rows. The effective background is the signal-weighted
blend `s_amb = Σ w_j s(T_j) / Σ w_j`, turned back into a temperature with
the camera response of the draw; the wall thermocouple's draw moves the tube
bands by its difference from the nominal wall, and the camera-read bands move
together by the band offset. Frames before the first covered row or after the
last use the fraction table and are marked ambient unmeasured
(`TC ambient unmeasured`).

The view factors were traced for the detected region. A run processed with a
drawn region is warned (`BACKGROUND_RECEIVER_DIFFERS`).

Camera exports store the scalar boolean `per_row`. A true value means each frame
takes its nearest row’s coverage. Earlier camera exports identify this convention
with `source = "camera bands"` in their metadata. Legacy research tables use the
span of their covered rows.
