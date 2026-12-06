---
description: The calibration workflows of capa-analyze - the camera's response and the mirror reflectance from a blackbody session, the paint emissivity from a slug run - and how they write instrument registry entries without moving existing results.
---

# Calibration workflows

The IR temperatures depend on three calibrations kept in the
[instrument registry](instrument-registry.md): the camera's response (a
blackbody fit), the fold mirror's reflectance, and the paint's emissivity
curve. The commands below remake them from new measurements and add them to
a registry folder as new dated entries. They never change an existing entry,
and by default no run already recorded resolves to a new one, so no result
moves unless you give an earlier `--applies-from`.

## Blackbody session: the camera and the mirror

A session is a set of recordings of the IR-564 cavity blackbody, one per
setpoint, seen directly and through the fold mirror (capa's
`blackbody_cal` experiment). A session file names them:

```toml
name = "2026-10"
reference_geometry = "direct21"                 # the fit's ladder
image_size_pair = ["D_600C", "D_600C_22in"]     # same setpoint, both geometries

[geometry]                                      # camera to aperture, m
direct21 = 0.515
direct22 = 0.538
mirror51 = 0.516

[[runs]]
label = "D_300C"
bundle = "../runs/blackbody_cal/2026-10-11_192349_D_300C"   # relative to this file
view = "direct"
setpoint_c = 300
geometry = "direct21"
in_fit = true

[[runs]]
label = "M_300C"
bundle = "../runs/blackbody_cal/2026-10-09_004944_M_300C"
view = "mirror"
setpoint_c = 300
geometry = "mirror51"
aoi_deg = 51
pair = "D_300C"                                 # the direct run it is compared with
```

`[settings]` changes any of the defaults for a `blackbody_calibration` run:
cavity ε 0.996 ± 0.003, the ROI at 0.4 × the aperture radius
(0.2 and 0.6 for the sensitivity check), the aperture from the first 300
frames, the reference thermocouple reading 0.45 ± 0.15 °C high at 22 °C as a
fixed emf on the Type S curve, the walls as the air, 30 % humidity when none
was entered, and the mirror constant from the pairs at 300 °C and above.

```sh
capa-analyze calibrate blackbody session.toml --out bb_2026-10
capa-analyze calibrate blackbody session.toml --out bb_2026-10 --registry my_project/instrument
capa-analyze calibrate blackbody --from-extraction capa-tools/examples/output/blackbody_2026-10 --out check
```

Each recording gives one point: the aperture (the largest blob brighter than
halfway between the image's median and its 99.9th percentile), the mean ROI
signal over every frame with its temporal and spatial scatter, the clock
gaps and the steps across them, the reference thermocouple's mean and the
scatter of its 20 s block means, the walls and the humidity. The fit points
are corrected for image size where they were recorded from another position,
both models (R1, O) and (R1, O, B) are fitted with effective-variance
weights, and the F-test chooses (3-parameter when p < 0.05). The method and
its equations are in `methods.calibration.blackbody`.

Outputs: `runs.csv` (one row per recording; it reads
back with `--from-extraction`), `mirror_reflectance.csv`, `summary.md` (the
fit, the points and their residuals, the checks, the ROI sensitivity, the
uncertainty budget, the mirror) and `blackbody_calibration_<name>.json`
(with the covariance).

`--from-extraction` refits an earlier extraction, such as the lab's October 2026
one (made with capa-tools, the lab's earlier analysis package). It gives that
fit again (R1 15296.0109, B 1368.1406, O −7694.2581,
rms 0.280 K over 9 points) and ρ = 0.97834 ± 0.00171 to the last digit.

## New entries and the runs they apply to

With `--registry FOLDER` the command adds a camera entry
(`<model>_<serial>/<last recording date>_blackbody`) and a mirror entry
(`mirror/<date>`). The folder must be a registry (make one with
`capa-analyze instrument init FOLDER`); the package's own snapshot is never
written, and an existing id is never overwritten (`--camera-id`, `--mirror-id`
choose others).

Each entry has two dates. `measured_on` is the last recording's date;
`applies_from`, the first run date the entry is for, is tomorrow unless
`--applies-from` says otherwise, so every run already recorded keeps the
entries it had and its results do not move. Applying a new calibration to
earlier runs is a decision: give the date, and those runs get new product
keys and new temperatures when they are processed again.

The emissivity curve was extracted with one calibration and one reflectance,
and a run gets temperatures only when its resolved curve, camera and mirror
belong together (the consistency rule). Runs from a new camera entry's
`applies_from` need a curve re-extracted with it (`capa-analyze calibrate
emissivity`).

## Slug run: the paint emissivity

A copper slug with a painted face is heated while the camera watches the face
through the mirror and a thermocouple measures the slug. At each
thermocouple sample, the mirror path is solved for the emissivity that makes
the slug's temperature give the measured signal. The air and mirror
temperatures, and so the transmission of each half of the path, are taken
per sample. A row counts when the slug is more than 55 K above its effective
background. Its 1 sigma propagates the ROI signal's standard error, the
thermocouples, the mirror's reflectance and its 1 sigma, the path and the
calibration's covariance (in 60 blocks of the record), combined with the
cavity surfaces' term. These are the defaults for an `emissivity_slug`
run.

The rows come from one of three places: a slug run capa recorded
(`--from-bundle`), the per-sample rows of an earlier extraction
(`--from-extraction`), or an existing entry (`--from-entry`).

### From a capa bundle

capa's `slug_holds` experiment heats a copper slug, both faces painted, in
the sample cup through five heater holds (slug about 100, 200, 300, 400 and
500 °C). Each hold is an approach and then a steady hold, with the air purge
on for 20 min at the last one and a cool-down at the end. The slug
thermocouple (role `slug_temperature`) has its tip under the centre of the
face, and each step is tagged `slug win=<name>`.

```sh
capa-analyze calibrate emissivity \
    --from-bundle runs/slug_holds/2026-11-27_213632_SLUG_r1 --out slug_r1
```

- **Instruments.** The camera, mirror, rig and thermocouple entries are
  those resolved for the run's date and camera, as for a run's temperature
  (`--camera` and `--mirror` choose others). The recording's range block
  must match the calibration's.
- **Region.** The slug's face is found as a run's region is, on the variance
  image of every 30th frame. The region is the pixels within 5 mm
  (`--radius-mm`, in the image's scale at the slug's painted face, its
  thickness below the cup's top) of the thermocouple tip, by default the face's centre
  (`--tip X,Y` in pixels). Any pixel whose rise from the cold baseline to the
  hottest hold in the table differs by more than 1 % from the face's median
  rise is left out, with every pixel within 3 row and column steps of it.
  These are the plates that hold the thermocouple in. `region.png` shows the
  region.
- **Rows.** There is one row per thermocouple sample. The frames within half a
  sample interval of it give the row's signal (their mean over the region) and
  its standard error. Samples in the camera's shutter gaps (about 1.6 s every
  5 min) have fewer than two frames and no signal. Frames with a saturated
  pixel in the region are left out. On SLUG_r1, the signal steps across a gap
  by 0.03 % of the signal (median), 0.11 % at most for nine gaps in ten.
- **Thermocouples and air.** The slug and inner-wall thermocouples are
  corrected as the walls are (NI 9214 entry, the run's timing mode). The air
  and the mirror are at the room sensor's temperature, row by row, as a run
  takes them. The humidity is the room sensor's median over the rows of the
  table's windows, and the path is the rig's.
- **Background.** The effective background is the fraction-table model that
  runs use without a band table, taken at the slug's temperature, the inner
  wall, and the mirror temperature through the open end. There is no cavity
  surfaces' term in the 1 sigma.
- **Windows.** Each row carries its method window and number. The table takes
  the usable rows of the steady holds by default. `--windows` chooses others:
  a name takes every window of that name (`hold`), and a name and number takes
  one (`hold#3`). The command prints every window's median ε beside the holds,
  so the approaches, purge and cool-down serve as checks.
- **Thermocouple lag.** `--tc-lag` takes a first-order lag of the slug
  thermocouple off its readings: each becomes T + lag · dT/dt, the slope from
  a quadratic fitted over 5 s around the sample. It matters on the approaches,
  not in the steady holds. On SLUG_r1 the thermocouple follows the camera's
  face by about 1.6 s, on heating and on cooling.
- **Spans left out.** `--exclude START-END` (seconds of the run's clock, as
  the rows' `t_s`; several spans comma-separated) keeps those rows out of the
  table whatever their window. They stay in the outputs, marked `excluded`,
  and `--from-extraction` reads the mark back. On SLUG_r1, 7380-7905 s is
  left out: during approach 3 the fresh paint's signal left the curve for
  about 5 minutes near 285 °C while the thermocouple rose smoothly.

With `--out` it writes the following beside `emissivity_rows.csv`:

- `windows.csv`;
- the rows as `extract_emissivity.csv` and `.json`, which `--from-extraction`
  reads back with their windows, so other windows need no second pass over
  the frames;
- every frame's region mean (`roi_frames.parquet`);
- `region.png`;
- `emissivity.png`, which shows ε against temperature by window, with the
  curve in use.

### From an earlier extraction or entry

The MDH slug runs are TDMS and FLIR `.seq` recordings, which capa-analyze
does not read, and their effective background comes from the lab's cavity
model. For them, the command takes the per-sample rows of an earlier
extraction (the lab's MDH_5 extraction is in its research code,
`charts/capa/mdh5`), or an existing entry's rows:

```sh
# The lab's MDH_5 extraction, with the October 2026 camera and mirror:
capa-analyze calibrate emissivity \
    --from-extraction oxidative_pyrolysis/charts/capa/mdh5/extract_emissivity.csv \
    --measured-on 2026-08-19 --camera E40_49033158/2026-10_blackbody --mirror mirror/2026-10-12

# After a new blackbody calibration: re-extract the curve in use with the new entries.
capa-analyze calibrate emissivity --from-entry emissivity/paint_mdh5 \
    --registry my_project/instrument --camera E40_49033158/2027-03-02_blackbody \
    --mirror mirror/2027-03-02 --write
```

With those rows and the October entries, it gives the same extraction
again: every emissivity and transmission to the last bit, the same
6 525 valid rows, the 1 sigma to 1e-10, and so the registry's `paint_mdh5`
table value for value.

`--write` adds the valid rows to `--registry` as a new entry
(`emissivity/paint_<run>_<camera date>`). It names the camera entry and the
reflectance it was extracted with, so the consistency rule holds for runs
that resolve to all three. Its `applies_from` defaults to the later of
tomorrow and the camera's and mirror's own dates, so a curve re-extracted
with a new calibration takes over on the same day as it. A re-extracted curve
keeps each row's effective background. The cavity field made that
background with the calibration of its day, and the shift a new calibration
would give it is left out, as the Monte Carlo's re-extraction does.

### The curves in the snapshot

| Entry | Runs | From |
|---|---|---|
| `emissivity/paint_mdh5` | before 2026-11-09 | MDH_5 (2026-08-19): every valid row, the cavity-field background |
| `emissivity/paint_slug_r1_camera` | from 2026-11-09 | SLUG_r1 (2026-11-27): the holds and approaches, the thermocouple's 1.6 s lag taken off, 7380-7905 s left out; the background from the run's own camera bands |
| `emissivity/paint_slug_r1_bands` | only when pinned | the same rows with the research cavity field's background from the run's bands |
| `emissivity/paint_slug_r1` | only when pinned | the same rows with the fraction-table background |

All were extracted with `E40_49033158/2026-10_blackbody` and
`mirror/2026-10-12`. SLUG_r1 was recorded by capa on one clock, with steady
holds, on freshly painted copper, as the foils are painted for runs. The curve
in use is 0.001 to 0.009 above MDH_5's, which puts back faces 0.3 to 2.1 K
lower (about 1 K at 200 to 400 °C), inside the 2 % emissivity term of the
uncertainty.

The holder bore and underside were painted for SLUG_r1, the insulation not,
which the fraction table does not allow for. `paint_slug_r1_camera` therefore
takes its background from the run's own [camera bands](cavity-bands.md): the
cavity bands stage run on the slug's frames, its band table seen from the
region around the thermocouple, the fraction table on the rows it does not
cover (127 of 34,028; such rows leave the table). Its 1 sigma has the cavity
surfaces' term, as MDH_5's does: half the spread of ε with the camera-read
bands 15 K low and high. The entry's `[source]` holds the band table's SHA-256.
It was written with:

```sh
capa-analyze calibrate emissivity --from-bundle runs/slug_holds/2026-11-27_213632_SLUG_r1 \
    --windows hold,approach --tc-lag 1.6 --exclude 7380-7905 --background camera_bands \
    --registry <copy of the snapshot> --write --applies-from 2026-11-09 --id emissivity/paint_slug_r1_camera
```

Its background is 0.2 to 2.3 K warmer at the holds (104 to 504 °C) than
`paint_slug_r1_bands`'s, which took the research cavity field from the run's
bands, so its curve is 0.0002 to 0.0003 lower; against the fraction table
(`--background fraction_table`, the default, which wrote `paint_slug_r1`) it is
0.0013 (504 °C) to 0.0049 (104 °C) lower.

Runs from 2026-11-09 that were processed with another curve get new product
keys and new temperatures when they are processed again.
