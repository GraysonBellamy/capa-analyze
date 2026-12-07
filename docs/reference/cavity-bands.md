---
description: The cavity bands stage. The cavity under the painted face fitted once per run with the image model, each surface's radiance through the run, its checks, and the camera-band background.
---

# Cavity bands

The IR camera looks up through the fold mirror at the painted face and the
cavity under it (see [Instrument nomenclature](instrument-nomenclature.md) for
1:1 drawings of every part and edge). Each surface of the cavity shows as a
thin ring round the painted face in the image:

| Surface | In the image |
|---|---|
| **Insulation bore wall** | from the **insulation bore top edge** (`r0`) out to the **insulation bore bottom edge** |
| **Insulation underside** | out to the **cup floor cutout** |
| **Pedestal bore wall** | the **cup floor cutout** and the **pedestal bore wall**, out to the **pedestal inner corner** |
| **Pedestal underside** | out to the **pedestal outer edge** |
| **Beyond pedestal** | past the **pedestal outer edge** (clearance gap and **cooled tube wall**) |
| **Anchor ring** (coupon runs) | a narrow copper strip from the **anchor inner edge** out to the **insulation bore top edge** |

The **cavity bands** stage fits where these rings sit once per run, then reads
each surface's in-band radiance through the run. Processing a run with IR runs
it (`ir.cavity.run`), and by default the reflected background comes from it
(`ir.radiometry.background.provider = "auto"`, which settles to camera bands);
a run whose camera bands cannot be used gets the fraction table, with
[`CAMERA_BANDS_REFUSED`](qa-codes.md#camera_bands_refused) saying why.

## What it does

1. **Two stretches of the run.** The *fit stretch* is hot and steady: a slug
   run's hottest hold, its last 300 s (`ir.cavity.fit_seconds`); a coupon run's
   last 300 s of exposure. A coupon heated unevenly through the wood does not
   place the opening early in the run, so the geometry is fitted at the end and
   held for the whole run. The *cold stretch* is the baseline window, else the
   cold window, else the minute before exposure. Either can be named instead
   (`ir.cavity.fit_window`, `ir.cavity.cold_window`: a method window such as
   `"hold#3"`, or `[start, end]` in exposure seconds).
2. **Mean images.** The mean counts of each stretch, frames with a pixel at
   the camera's raw limits near the cavity left out.
3. **The holder's outer edge**, on the warm image minus the cold one: the
   steepest fall along rays in the mirror's clean sectors (`side_sectors_deg`,
   2° inside each end), and a circle through it. Without such an edge the stage
   does not run. The camera moves and is refocused a little between sessions,
   so the edge's radius against the one the rig entry predicts (95.60 px) is the
   run's own image scale, and the whole cavity is placed with it (on the runs of
   2026-11 the scale is 1.0004 to 1.0027). The holder bore's visible corner is
   measured the same way and shown beside it: it should follow the same scale,
   but where its steepest fall sits depends on the holder's temperatures by
   about ±0.2 px, so it is not a check.
4. **The fit.** The image model draws every surface as a ring at its own
   depth from the rig entry's cavity facts (`[cavity]`), blurred and slanted as
   the camera sees it (`[camera_view]`), and fits the opening's radius, the face
   centre and the opening's out-of-round shape to the fit stretch's image, with
   every surface's radiance solved per 45° sector inside each step. The wall is
   fitted with a top and a bottom level (linear in depth). Every term with any
   weight in the fit's pixels is solved; those the pixels barely see (the
   face's centre, of which only its last few pixels are in view; the anchor
   ring's narrow strip; the undersides outside the mirror's clean sectors) are
   held by two ties of fixed strength: the face's centre within about 30 K of
   its edge, and each sector within about 15 K of its surface's mean round the
   circle. A well-seen sector leaves its tie as far as its pixels say: real
   sectors differ by tens of kelvin, which the ties leave as they are. On coupon runs the
   anchor ring's edge is held at its measured radius, placed at its lower
   corner's depth (the copper ring's inner wall, seen end-on about 85° from
   face-on, mirrors the face just above it, so the face reaches the lower corner), and the face has its own term for a foil cooler toward its
   edge. The fit starts from the region's centre and the punched bore (65.0 mm;
   the fifteen wood runs of 2026-11 fit 64.7 to 66.0 mm with median 65.0 mm),
   and is run again on
   the pixels drawn about its first result, as the series draws its pixels
   about the final one. The residual against the opening's radius, the rest
   held, checks where it stopped. Two more fits can check it, the wall as one
   level and the slant left free (`ir.cavity.check_fits`, off by default: they
   take most of the stage's time).
5. **The series.** Every timed frame is read once more. Each 1 s bin from the
   exposure's start (`ir.cavity.step_s`) is averaged over the fit's pixels and
   multiplied by the model's pseudo-inverse at the fitted geometry, for the
   wall one level and the wall top and bottom. A bin with fewer than half its
   usual frames, or whose wall or holder bore varies round the circle more than
   three times as much as usual for its rise above the run's coldest level, is not
   covered. (The range grows with the rise: judged against the run's typical range
   alone, a slug's hottest hold would read three times usual.)

The first processing of a run adds about 3 to 10 minutes with 4 threads (the
two fits, the scan, and one more read of the IR file, which is the larger part
on a long slug run); the two check fits add 3 to 55 minutes more. Later
processing reuses the stored fit and series, and judges the checks again with
the recipe's limits.

## The checks

| Check | Limit | When it fails |
|---|---|---|
| The holder's outer edge against the radius the registry predicts (95.60 px) | the registry's `holder_edge_tolerance_px` (1 px, about 1 %: the camera's moves between sessions are a quarter of that) | [`CAVITY_HOLDER_EDGE`](qa-codes.md#cavity_holder_edge): the run was probably on another setup |
| The residual's minimum against the fitted opening (not judged when the residual is flat, below, or when the residual at the fitted opening sits within `r0_scan_counts` of the lowest: openings the image cannot tell apart) | `ir.cavity.checks.r0_scan_px` (0.02 px), `r0_scan_counts` (1 count) | [`CAVITY_FIT_UNFINISHED`](qa-codes.md#cavity_fit_unfinished) |
| The residual over ±0.2 px of the opening changes by at least 1 count | — | [`CAVITY_OPENING_LOOSE`](qa-codes.md#cavity_opening_loose), information: the image places the opening only loosely (wood runs) |
| With the check fits: the one-level fit's opening against the top-and-bottom fit's, and its residual | `wall_split_px` (0.15 px), `wall_residual_ratio` (1.2) | [`CAVITY_WALL_STEEP`](qa-codes.md#cavity_wall_steep): the wall is far from flat (fitted with its own opening, a steep wall's one-level temperature reads 0 to 17 K high) |
| With the check fits: the slant fitted free (wall one level) against the camera's, where each puts the bore's bottom edge against the opening | `slant_px` (0.3 px) | [`CAVITY_SLANT`](qa-codes.md#cavity_slant) |
| The residual's rms against the face's signal above the holder's surroundings | `residual_ratio` (0.045) | [`CAVITY_RESIDUAL`](qa-codes.md#cavity_residual) |

A check fit that did not move from the main fit's result, or did not converge
within 150 evaluations, cannot judge its check: the check is then not judged
([`CAVITY_CHECK_NOT_JUDGED`](qa-codes.md#cavity_check_not_judged),
information), and neither passes nor fails the run.

Every failure is a warning. When the reflected background is
`camera_bands`, a failed holder edge or an unfinished fit stops processing
instead, with the remedy, and so does a run whose face cannot be placed for
want of a thickness
([`CAVITY_THICKNESS_MISSING`](qa-codes.md#cavity_thickness_missing)). A run
the stage does not apply to (a run that is neither a coupon nor a slug run,
such as an IR scale target tagged `ir-scale` or `target-…`, a rig entry
without cavity facts, no holder edge in the image, the stage turned
off) gets [`CAVITY_SKIPPED`](qa-codes.md#cavity_skipped), and so does a
failure inside the stage, as a warning; with camera bands such a failure stops
processing instead.

## The camera-band background

The default background (`auto`), and `ir.radiometry.background.provider =
"camera_bands"` when named, take the reflected background from the run's own
bands, as a [band table](band-table.md) in the research's format with its 43
bands. Named, a run whose camera bands cannot be used stops with the reason
(`ir.radiometry.background.refused = "stop"`); under `auto` it falls back to
the fraction table (`refused = "fraction_table"`):

| Bands | Temperature | Weight |
|---|---|---|
| `bore_0` … `bore_19` | The wall one level, flat (`ir.cavity.wall = "one_level"`); `"top_bottom"` takes the line between its top and bottom | The region's view factors |
| `ringunder_0`, `ringunder_1` | The ring underside's inner and outer edge | 0 (the face cannot see it) |
| `cupfloor_edge` | The holder bore's top | The region's |
| `holderbore_0` … `holderbore_5` | Linear in depth from the holder bore's top to its bottom | The region's |
| `holderunder_0` … `holderunder_2` | Inner to outer edge, linear | 0 |
| `gap_mouth`, `cooledwall_0` … `cooledwall_5` | The corrected inner-wall thermocouple | The region's |
| `aperture` | The mirror temperature (the open end) | The region's |
| `ceiling_0` … `ceiling_2` | The face's own reading (a placeholder) | 0 |

Temperatures are radiosity temperatures (emissivity 1) through the run's own
mirror and air. The weights are first-hit view factors of the cavity's bands,
traced for this run: the face at its depth (the sample's thickness and the
adhesive and foil), the bore at its fitted diameter, and the pixels of the
run's region (detected or drawn) placed about the fitted face centre with the
face's pixel size. Each frame takes its nearest row's coverage: frames on
rows the series does not cover use the fraction table, are marked ambient
unmeasured and are counted in
[`BACKGROUND_FALLBACK_FRAMES`](qa-codes.md#background_fallback_frames). (In
the stored table those rows hold their neighbours' values; an imported table
covers the span from its first to its last covered row.)

**Their uncertainty** (`ir.cavity.uncertainty = "geometry"`, the default). Each
uncertain input of the cavity's geometry moves the bands its own way, and the
series records how: the pseudo-inverse is taken again with the input moved up
and down by its standard uncertainty, and each surface's median over sectors
under the two, half their difference, is kept per row. The inputs:

| Input | Standard uncertainty | From |
|---|---|---|
| The opening | the width of the residual's valley within 1 count of its lowest (widened up to ±1.0 px when either side stays within 1 count of the lowest) | the r0 scan |
| The blur | 0.1 px | `[camera_view.sigmas]` `blur_px` |
| The camera's distance | 13 mm, with the holder edge's radius held (the run's scale is taken from it), so it changes the scale between the cavity's depths: about 0.3 % between the face and the holder's edge | `camera_distance_mm` |
| The bore's taper | 0.2 mm (bottom minus top diameter) | `bore_taper_mm` |
| The slant, along x and along y | 0.3 px over the cavity's depth | `slant_px` |
| The anchor ring's corner (coupon runs) | the image distance between its lower inner corner, where its edge is placed, and its upper one (about 0.11 px) | the ring's thickness |
| The wall's reading (coupon runs) | one-sided: the bore bands up to 22 K higher, uniformly | made-up images of a wood run's wall: the one-level wall solved at the top-and-bottom fit's opening reads 1 to 22 K below its true average for the wall shapes nearest DF-72's image; retained provisionally for gypsum and other coupons without an independent bore-wall temperature measurement |

In the Monte Carlo each draw takes one value per input, shared by every frame of
the run (a standard normal, or uniform on 0 to 1 for the wall's reading); in the
first-order budget each input counts on its own (the wall's reading by its
standard deviation, 22 K over √12). It shows in `tc_sigma_reflected_k`.
`ir.cavity.uncertainty = "offset"` moves the camera bands together by one draw
of `ir.radiometry.background.sigma_band_k` instead, as an imported table's do.

Every revision the stage ran in holds the table (`band_table_camera.npz`),
whatever the background, so the two can be compared before choosing.

## The back boundary's T_surr

On coupon runs (`ir.cavity.tsurr`, on by default; about a minute) the stage
also gives an inverse model of the coupon the surroundings temperature its
back face sees, `T_surr`: the net loss of the face is then
`ε σ (T⁴ − T_surr⁴)` with the paint's exchange emissivity (0.917) and a view
factor of 1.

- **The wall.** The camera reads the bore wall's level well and its shape
  poorly, so a model of the insulation ring gives the shape: the recorded Kaowool board’s
  conduction from the bore out to the cup, radiation in the bore in two bands
  (all wavelengths, and the camera's), the copper anchor held by the foil at
  the back face's temperature, the cup at the holder bore's temperature, the
  cavity below the ring at its real radii, and the bore's still gas
  (5 W/m²K). Its boundaries are the run's own: the back face, the camera's
  holder bore, the cooled tube and the open end. Room temperature comes from the
  holder bore before exposure, or the open end when no cold row is available.
  A blocking holder or fit check withholds the boundary. A gap in the camera
  readings can be bridged to evolve the wall, and the export marks that gap uncovered.
  The insulation field in the specimen record selects the conductivity of Kaowool M or
  PM. An unidentified grade uses PM. The export records the grade and its source.
- **The tie.** Every 10 s the model's wall is shifted by one amount over its
  whole depth until the mean of its in-band radiosity equals the camera's
  one-level wall; T_surr follows from the shifted wall.
- **T_surr** is `(G / σ)^¼`, `G` the receiver's irradiation over its
  first-hit view factors of the cavity's bands: the bore bands the tied wall's
  total radiosity at their depth, the others the camera bands', the inner
  wall's and the room's. The receiver is the exported back face's pixels;
  the whole bore disc is given beside it.
- **The range is provisional**: until thermocouples on the bore wall measure
  its shape, low is the least of two other versions of the model, whose
  shapes differ under the tie (the ring's outer side free of the cup; the cup
  heated from its flange, 1.6 times its rise), and of the nominal tied to the
  camera's wall less its geometry's standard uncertainty; high is the most of
  the versions and of the nominal tied to the camera's wall 22 K higher (on
  wood the one-level wall reads up to that much below the wall's average).
- **The check.** The ring underside's inner edge, the camera's against the
  model's like for like (a straight line in radius over the model's
  underside): [`CAVITY_UNDERSIDE_GAP`](qa-codes.md#cavity_underside_gap),
  information, when they differ by more than 10 K.

The Back boundary T_surr export (`<run>_tsurr.csv`) has one row per second
from the exposure's start:

| Column | Unit | What |
|---|---|---|
| `time_s` | s | From the exposure's start |
| `t_surr_k`, `t_surr_low_k`, `t_surr_high_k` | K | T_surr and its provisional range, the back face's pixels |
| `g_w_m2` | W/m² | Their irradiation (an inverse model with another receiver interpolates G) |
| `t_surr_bore_disc_k`, `g_bore_disc_w_m2` | K, W/m² | The same for the whole bore disc |
| `t_back_k` | K | The back face, as exported |
| `t_wall_camera_k`, `t_wall_shift_k` | K | The camera's one-level wall, and the tie's shift of the model's wall |
| `t_holder_bore_top_k`, `t_holder_bore_bottom_k` | K | The camera's holder bore |
| `t_tube_k`, `t_open_k` | K | The cooled tube (the inner wall) and the open end (the room) |
| `covered` | 0/1 | Rows with a measured back face, covered camera bands and finite model outputs |

Its `.provenance.json` holds both receivers' view factors and the range's
definition.

## The Cavity page

The IR workspace's **Cavity** side tab shows the stage's result for the run's
accepted revision: the fit image (or the model, or the residual, the pixels
the fit did not use shaded) with the fitted circles drawn on it (the opening,
the bore's bottom edge, the cup floor's opening, the holder bore's corner, the
holder's outer edge and, on coupon runs, the anchor ring's edge); each
surface's temperature through the run with the camera bands' effective
background, and the background in use when that is another; the residual
against the opening's radius; on coupon runs the back boundary's T_surr with
its provisional range; and the checks with their values and limits.
It reads the revision only; processing fits.

## Files

| File | What |
|---|---|
| `product_cavity.parquet` | One row per 1 s bin: `time_s`, `frames`, `covered`, the residual's rms (`rms_counts`, `rms_one_level_counts`), and per surface its median over sectors and the sector minimum and maximum, K: `wall_one_level_k`, `wall_top_k`, `wall_bottom_k`, `ring_underside_inner_k`, `ring_underside_outer_k`, `holder_bore_top_k`, `holder_bore_bottom_k`, `holder_underside_inner_k`, `holder_underside_outer_k`, `beyond_k`, `face_centre_k`, `face_edge_k`, and on coupon runs `face_rim_k` and `anchor_k` (each with `_min_k` and `_max_k`, and each input's move of it, `<surface>_d_<input>_k`); `camera_background_k`, the camera bands' effective background at the nominal camera response, on covered rows |
| `cavity_fit.npz` | The fit and cold images, the model, the residual and the fit's pixels, over the fit's window |
| `cavity.json` | The geometry (px and mm), every fit, the residual against the opening, the holder edge, the checks with their values and limits, the settings and the product keys |
| `band_table_camera.npz` | The run's camera-band table |
| `product_tsurr.parquet` | The back boundary's T_surr (coupon runs), as exported; `cavity.json`'s `tsurr` holds the receivers' view factors, the range's definition and the check |

The Cavity bands table, the band table and T_surr can be exported with the
run's other results.

## Limits

- **The wall's shape.** The camera sees the bore wall nearly edge-on and
  places its level well and its slope poorly. On made-up wood images whose wall
  is hotter at its top, the one-level wall solved at the main fit's opening (as
  the camera bands take it) reads 1 to 22 K below the wall's true average, as
  the fit pulls the opening in; a one-level fit with its own opening reads up
  to 17 K high instead. The background takes the wall flat, and its
  uncertainty draws the bore bands up to 22 K higher on coupon runs; under 1 K
  on the face either way.
- **The opening on wood runs.** With the anchor ring and the foil's cooler
  edge beside it, the residual changes by only a few counts over half a pixel
  of the opening's radius, so the image places the opening loosely; over that
  half pixel the one-level wall moves about 25 K. Made-up wood images with
  known openings come back within 0.05 to 0.06 px (median; 0.17 px at worst).
- **The ring underside's corner.** The undersides are checks only: the face
  cannot see them.
- **The mirror's spill.** Beyond the holder bore's corner only the mirror's
  clean side sectors are fitted; the support rods are not masked yet.
