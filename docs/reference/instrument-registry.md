---
description: The instrument registry of capa-analyze. Dated entries for the camera response, mirror reflectance, emissivity extraction, thermocouple corrections, rig profile and timeline; how a run's entries are chosen and checked.
---

# Instrument registry

Apparatus facts are dated data, not code defaults. Each fact is one entry: a
TOML file, plus a CSV table for an emissivity extraction. The package ships
the UMD CAPA snapshot; a project can name its own copy of the folder.

```
umd_capa/
├── camera/E40_49033158/2026-10_blackbody.toml   response fit, covariance, factory block
├── mirror/2026-10-12.toml                       rho 0.9783, sigma 0.002
├── emissivity/paint_mdh5.toml + .csv            MDH_5 copper-slug extraction rows (runs before 2026-11-09)
├── emissivity/paint_slug_r1_camera.toml + .csv  SLUG_r1 rows, background from its camera bands (runs from 2026-11-09)
├── emissivity/paint_slug_r1_bands.toml + .csv   SLUG_r1 rows, the research cavity field's background (used only when pinned)
├── emissivity/paint_slug_r1.toml + .csv         SLUG_r1 rows, fraction-table background (used only when pinned)
├── thermocouples/ni9214.toml                    cold-junction error, high-speed offsets
├── rig.toml                                     optical path, segmentation imager, fraction table
└── timeline.toml                                dated apparatus facts
```

The snapshot is written by `tools/registry/build_umd_capa.py` from the lab's
calibration files, value for value. The three SLUG_r1 entries are not:
`emissivity/paint_slug_r1` and `emissivity/paint_slug_r1_camera` were written
by `capa-analyze calibrate emissivity --from-bundle` (the second with
`--background camera_bands`), and `emissivity/paint_slug_r1_bands` from the
first's rows with a band table's background. Their `[source]` names the
bundle, its seal and the settings, and the build script leaves them as they are.

## Fields every entry has

| Field | Meaning |
|---|---|
| `id` | unique name, such as `E40_49033158/2026-10_blackbody` |
| `kind` | `camera`, `mirror`, `emissivity`, `thermocouples`, `rig` or `timeline` |
| `measured_on` | when the measurement was made |
| `applies_from` | the first run date the entry applies to |
| `description` | one paragraph for people |
| `[source]` | where the values came from, with file hashes |

## A project's own registry

```sh
capa-analyze instrument init --project my_project      # copy the snapshot to my_project/instrument
capa-analyze instrument init /shared/umd_capa_registry # or anywhere, then:
capa-analyze instrument check --registry my_project/instrument
```

With `--project` the project's runs are processed with its copy from then on
(`registry = "instrument"` in `capa-project.toml`). The copy holds the same
entries with the same digests, so nothing is reprocessed. The calibration
workflows ([calibration workflows](calibration.md)) and CAPA Analyzer's Instruments
tab add entries to such a folder; the package's own snapshot is never
written.

New entries are added, never edited in place: a new calibration is a new
dated entry beside the old one. Its `applies_from` decides which runs use it.
By default it is tomorrow, so every run already recorded keeps the entries it
had and its numbers do not move. Giving an earlier date applies
the entry to earlier runs, which then get new product keys and new
temperatures when they are processed again. A revision remembers the folder
and the digests of the entries it was made with; the IR maps and the
composite video reopen that registry, and refuse with a message if it no
longer gives the same entries.

## In CAPA Analyzer

View, Instrument registry (or the Instruments tab) shows the registry
the open project uses: every entry with its kind, its two dates and its
digest, and the selected entry's file. Without a project, or with a project
that has no registry of its own, it is the package's registry and read only;
**Give this project its own registry** copies it into the project.

- **Add entry from file…** adds an entry a calibration workflow wrote
  elsewhere (with its table for an emissivity entry). An id already there is
  refused.
- **Applies from** and **Description** are the two fields that can change.
  Changing the date lists the project's runs whose entry would change before
  anything is saved; saving records the date and the login name in the
  entry's `[source]`, with the reason when one is given (optional). The entry's digest changes, so
  the runs that use it get new product keys when they are processed again.
- **Check consistency** checks every entry and the set each of the project's
  run dates resolves to.

## How a run's entries are chosen

For each kind, the entry with the latest `applies_from` on or before the run
date; of two with the same date, the one whose id sorts later. A camera entry must also match the IR camera's serial number. A recipe
can pin an entry by id instead (`ir.radiometry.calibration`, for example).
`applies_from` is chosen by whoever adds the entry and can be earlier than `measured_on`:
the snapshot's 2026-10 blackbody fit applies to every run.

The chosen set must be consistent: the emissivity extraction must have been
made with the chosen calibration and the chosen mirror reflectance. Otherwise
processing stops and says which entry to re-extract or pin.

Each entry has a content digest: SHA-256 of its canonical JSON form and, for
an emissivity entry, its table (line endings normalised). The digests go into
product keys and provenance, so a changed entry makes new results.

## Entry kinds

**camera.** `camera` (model, serial, lens), `range_k` (the range block of the
fit), `factory` and `response` (Planck constants `R1 R2 B F O alpha1 alpha2
beta1 beta2 X`), `fitted` (names of the fitted constants), `covariance` (their
covariance, in `fitted` order) and `rms_kelvin` (the fit residual, used as the
lack-of-fit floor). A recording whose header constants differ from `factory`
(R1, R2, B, F, O within `isclose(rtol=1e-6, atol=1e-6)`) was made on another
range block; its temperature stage is blocked (`IR_CAL_RANGE_MISMATCH`).

**mirror.** `rho` and `sigma_rho`.

**emissivity.** `table` (the CSV), `calibration` (camera entry it was made
with), `rho`, `rh_percent` and `distance_m` of the extraction, `rows`. The
table holds, per row: `T_tc_K` (slug thermocouple), `s_tot` (raw signal),
`eps`, `eps_1sigma`, `T_amb_eff_K` (that row's effective background),
`T_atm_K`, `T_mirror_K`, and any other columns. Values are printed with full
precision so they read back exactly.

**thermocouples.** `apply_modes` (timing modes in which channel offsets
apply), `default_type`, `default_k_uv`, `cold_junction_error_k`,
`cold_junction_ref_c`, and per channel role (`inner_wall`, `outer_wall`) the
type and the high-speed offset in µV.

**rig.** `[optical_path]` (`kind` mirror or direct, total `distance_m`,
defaults for humidity and air temperature), `[segmentation_imager]` (the
direct FLIR model of the variance image the region is detected on) and
`[fraction_table]` (extension fractions against sample temperature and the
view factors of the fraction-table background), `[image_scale]` (`mm_per_px`:
a displayed pixel, mm, on a face `reference_depth_mm` below the cup's top;
`camera_distance_mm` from the camera to that face; `back_layer_mm` of adhesive
and foil under a coupon. A sample's top is flush with the cup's top, so its
painted face sits its thickness and the back layer down, and the pixel there is
`mm_per_px × (1 + (reference_depth_mm − depth) / camera_distance_mm)`: 0.4912 mm
at 12 mm, measured on a painted-bar target, and 0.497 mm under a 7 mm coupon) and `[foil]` (the copper under the coupons: `thickness_um`,
`density_kg_m3`, `cp_j_kgk`, `k_293_w_mk`), which the [filters](filters.md)
read. An older rig file without the last two takes the UMD CAPA values.

Two more tables describe the cavity under the painted face and how the camera
sees it. Each has a `sources` table that names, key by key, where its values
come from.

- `[cavity]`, every length in mm, depths below the cup's top:
  `cup_depth_mm` (to the insulation ring's underside), `cup_floor_thickness_mm`,
  `cup_floor_bore_mm`, `holder_bore_mm`, `holder_bore_depth_mm`,
  `holder_od_mm`, `holder_outer_chamfer_mm` (the camera sees the holder's outer
  edge at the chamfer's top), `holder_corner_visible_mm` (the radius of the
  holder bore's rounded bottom corner as the camera sees it),
  `ring_bore_nominal_mm` (the punched bore; every run's ring is fitted),
  `tube_bore_mm`, `tube_length_mm`, and the copper anchor ring under a
  coupon's foil: `anchor_bore_mm`, `anchor_od_mm`, `anchor_thickness_mm`,
  `anchor_mass_g`. The UMD CAPA values are the research repo's parameter
  ledger's calipered ones: the cup floor 0.889 mm, the holder bore 14.75 mm
  deep, so the holder's underside is 40.64 mm below the cup's top.
- `[camera_view]`: `blur_sigma_px` (one Gaussian), `slant_px_per_mm` (how far the
  cavity's circles' centres move per mm of depth, x and y), `side_sectors_deg`
  (the mirror's clean sectors, degrees about the face centre, x right and y
  down; a sector whose start exceeds its end wraps through 0),
  `rod_sectors_deg` (the support rods' sectors; none mapped yet),
  `holder_edge_tolerance_px`, and `[camera_view.sigmas]`: one standard
  uncertainty each of `blur_px`, `slant_px`, `camera_distance_mm` and
  `bore_taper_mm`.

Two values follow from these and are not stored, so they cannot disagree with
them: the angle of a pixel, `mm_per_px / camera_distance_mm` (1.2486 mrad), and
the radius at which the holder's outer edge should image, `holder_od_mm / 2`
over the pixel size at `cup_depth_mm + cup_floor_thickness_mm +
holder_bore_depth_mm − holder_outer_chamfer_mm` (95.60 px). The camera moves
and is refocused a little between sessions, so each run takes its own image
scale from where its holder edge sits against that radius (on the runs of
2026-11, 95.64 to 95.85 px); a run whose holder edge sits farther than
`holder_edge_tolerance_px` from it (1 px, about 1 %) was taken on another setup. A rig file
without `[cavity]` or `[camera_view]` has no cavity facts; nothing fills them in.

**timeline.** `facts`: a list of `{from, fact, note}`.
