---
description: The band-table format capa-analyze imports for a run's reflected background - the per-run cavity tables of the research repo's cavity model - and how a revision names the table it used.
---

# Band table

The back-face temperature needs the background the foil reflects toward the
camera. In production that background comes from the research repo's cavity
model (`scripts/capa_cavity_field.py reflection`), which writes one table per
run. capa-analyze imports that table as it is and uses it for the frames it
covers; the fraction table serves the rest.

## Importing

In the window, File, Import band tables… picks a folder (the cavity model writes
one `.npz` per run, named by run id) and lists each table with the project's run
it is for and what importing it would do; nothing is written until Import. The
same from the command line, for a folder or for one table:

```sh
capa-analyze inputs import-band-tables PROJECT FOLDER --reason "cavity field, pass 3"
capa-analyze inputs import-band-table PROJECT RUN TABLE.npz --reason "cavity field, 4 iterations"
```

A table is matched to the run it names (`meta.run`), else to its file name.
Files in the folder that are not band tables, and tables for runs the project
does not have, are listed and left out; subfolders are not searched.

A run with an imported band table is processed with it: the default background
(`ir.radiometry.background.provider = "auto"`) is the run's latest
imported table, else the fraction table. Importing a table so makes the run's
result out of date until it is processed again.

The file is stored by its SHA-256 under `inputs/<run_id>/band_table/` with a
record of who imported it, when and from where. A table whose `meta.run`
names another run is refused. The recipe a revision records names the table by
digest (`ir.radiometry.background.table = "sha256:…"`); a run's settings can
name an older one to go back to it (importing a table again that was imported
before keeps its first import date, so it does not become the latest). Every revision records the digest, so it states exactly
which generation of the table it used: the cavity model reads foil
temperatures from an earlier retrieval, and the iteration to a fixed point
stays in the research repo.

## Format

A NumPy `.npz` file with these arrays (production's cavity tables):

| Array | Shape | Meaning |
|---|---|---|
| `t` | rows | time of each row, seconds from exposure start (production's: the first balance sample in the window), increasing |
| `TJ` | rows × bands | radiosity temperature of each band, K |
| `w` | bands | view factor of each band to the receiver |
| `band_names` | bands | band names; their prefixes group them (`bore_`, `ringunder_`, `cupfloor_edge`, `holderbore_`, `holderunder_`, `cooledwall`, `gap_mouth`, `aperture`) |
| `camera_mask` | bands | bands read from camera frames: they shift together in the Monte Carlo (σ 15 K by default) |
| `tube_mask` | bands | bands that follow the inner-wall thermocouple draw |
| `T_wall_nominal` | rows | the wall temperature the table was made with, K |
| `covered` | rows | rows where the bands were measured |
| `meta` | scalar | JSON text: `run`, `case`, `receiver`, `iterations`, and notes |

Other arrays (production writes `aperture_mask` and `T_open_nominal`) are
kept but not read.

## How it is used

At each frame time the band temperatures and the nominal wall are
interpolated from the rows. The effective background is the signal-weighted
blend `s_amb = Σ w_j s(T_j) / Σ w_j`, turned back into a temperature with
the camera response of the draw; the wall thermocouple's draw moves the tube
bands by its difference from the nominal wall, and the camera-read bands move
together by the band offset. Frames before the first covered row or after the
last use the fraction table and are marked ambient unmeasured
(`TC ambient unmeasured`).

The view factors were traced for production's detected region. A run
processed with a drawn region is warned (`BACKGROUND_RECEIVER_DIFFERS`).
