---
description: The findings capa-analyze reports, by code - what each means and what to do about it.
---

# QA codes

Every step of the processing reports what it noticed as **findings**. CAPA
Analyzer lists them on the Review and Mass & MLR tabs, and the run list shows
a run's worst one. Each finding has:

- a stable **code**, such as `DRY_MASS_SOURCE`. A code is never reused for
  another meaning;
- a **severity**: `info` (for the record), `warning` (check before using the
  result) or `error` (the result is missing or cannot be trusted);
- a message in plain words, and, where it applies, the value and the limit.

Each code below has its own heading, so a link can point straight at it.

Where a code says **report it**, tell whoever looks after CAPA Analyzer in the
lab, or [open an issue](https://github.com/GraysonBellamy/capa-analyze/issues),
with the run id.

## Bundle

Reading the bundle and its seal.

### BUNDLE_NOT_SEALED {#bundle_not_sealed}

**Severity:** error · **Step:** bundle

The bundle has no `manifest.sha256` or its status is not `sealed`. It may still be recording, or capa stopped before finishing it.

**What to do:** Run `capa finalize <bundle>` on the acquisition PC. The bundle can be inspected but not processed until then.

### BUNDLE_HASH_MISMATCH {#bundle_hash_mismatch}

**Severity:** error · **Step:** bundle

capa's own check at sealing time did not pass (`integrity.status` is not `ok`).

**What to do:** Run `capa-analyze verify --full` to see which files differ.

### BUNDLE_FILE_MISSING {#bundle_file_missing}

**Severity:** warning · **Step:** bundle

A file the seal or the manifest lists is not on disk, for example a copy made without the video.

**What to do:** Usually nothing: the other streams stay usable. Copy the file back if it is needed.

### BUNDLE_EXTRA_FILES {#bundle_extra_files}

**Severity:** info · **Step:** bundle

Files are present that no seal covers, such as photos copied in by hand.

**What to do:** To keep them with the run, [add them after the run](addenda.md); they are adopted where they are.

### BUNDLE_SQLITE_SIDE_FILES {#bundle_sqlite_side_files}

**Severity:** info or warning · **Step:** bundle

`-shm` or `-wal` files sit beside a sealed database: a program opened it without the immutable flag. Empty write-ahead logs hold no run data (`info`); a non-empty one may mean the database was changed (`warning`).

**What to do:** Nothing for `info`. For a `warning`, run `verify` and find which program wrote it.

### BUNDLE_ADDENDUM_INVALID {#bundle_addendum_invalid}

**Severity:** error · **Step:** bundle

An addition after the run cannot be trusted: it cannot be read, it was written for another copy of the run, or it covers a recorded file. Its files are reported as extra.

**What to do:** Check where the addition came from; add a correct one if needed.

### BUNDLE_IR_PACKED {#bundle_ir_packed}

**Severity:** info · **Step:** bundle

The IR file was replaced by a verified packed copy (`repack.json`).

**What to do:** Nothing; the run is read from the packed copy.

### RUN_ABORTED {#run_aborted}

**Severity:** warning · **Step:** bundle

The run ended early (`run_status` `aborted` or `crashed`).

**What to do:** Check the record covers what you need before using it.

### EVENT_CLOCK_MISMATCH {#event_clock_mismatch}

**Severity:** warning · **Step:** bundle

An event during the run has a run time and a wall time more than 1 s apart. Events logged while capa connects to the devices, before the run starts, always sit on another clock origin (12 to 243.5 s away in the current data); they are expected, not used and not reported.

**What to do:** Report it with the run id.

### WINDOW_UNMATCHED {#window_unmatched}

**Severity:** warning · **Step:** bundle

A method window has a start without an end or an end without a start.

**What to do:** Expected in an aborted run. Otherwise check the method's events.

### CAMERA_NOT_RECORDED {#camera_not_recorded}

**Severity:** info · **Step:** bundle

The recording plan left a camera out.

**What to do:** Nothing.

## IR file

Reading the IR file and its frame clock.

### IR_FRAMES_WITHOUT_CLOCK {#ir_frames_without_clock}

**Severity:** warning · **Step:** ir

Frames in the IR file have no clock row: more than two at the end, or any inside the record. They stay in the index and are left out of the analysis. One or two frames after the last clock row are normal as recording stops (3 of 19 files) and are not reported.

**What to do:** Check the frame clock file is complete.

### IR_CLOCK_ROWS_WITHOUT_FRAME {#ir_clock_rows_without_frame}

**Severity:** warning · **Step:** ir

The frame clock names frames the file does not hold.

**What to do:** Check the IR file is complete (`verify --full`).

### IR_CLOCK_GAPS {#ir_clock_gaps}

**Severity:** warning · **Step:** ir

A step in the frame clock longer than 0.2 s where the camera's frame counter does not jump, so frames arrived late. Shutter recalibrations (the counter jumps, about every 5 min) are in every recording; they are drawn on the timeline and not reported.

**What to do:** Treat frame times near the gap with care.

### IR_COUNTER_MISMATCH {#ir_counter_mismatch}

**Severity:** warning · **Step:** ir

The camera's frame counter skips where the frame clock has no gap. Frames and clock rows may not line up there.

**What to do:** Report it with the run id.

### IR_TRUNCATED_RECORD {#ir_truncated_record}

**Severity:** warning · **Step:** ir

The IR file ends inside a frame, as after a crash. The frames before it are usable.

**What to do:** Nothing, unless the missing end matters.

### IR_PROFILE_UNQUALIFIED {#ir_profile_unqualified}

**Severity:** warning · **Step:** ir

The recording is outside the profile the direct reader was checked for (camera, lens, range, size, Atlas version, compression). It opens as raw counts only.

**What to do:** Qualify the profile against the FLIR SDK before temperatures are offered for it.

## Exposure window

Finding when the heater was on the specimen.

### CONTACT_SWITCH_DEAD {#contact_switch_dead}

**Severity:** warning · **Step:** exposure

The contact switch never closed, so the exposure window comes from the next source in the recipe (the outer-wall temperature: its first sharp rise and fall).

**What to do:** Check the window on the Mass & MLR plot; drag it if it is wrong.

### EXPOSURE_SOURCES_DISAGREE {#exposure_sources_disagree}

**Severity:** warning · **Step:** exposure

The heater arrival or removal seen in the outer-wall temperature is more than 2 s from the switch closing or opening, the wall shows no removal at all, or the switch times fall outside the method's `move_on` and `move_off` steps. The arrival is the wall's first sharp rise within 30 s of the switch closing: on bundles whose switch was right it falls 1.0 s before to 0.7 s after, and on USG-UL-2 it came 3.3 s after, a switch closed before the heater was in place. A wall that warms too slowly to show a sharp rise (a low heater setting) leaves the start unchecked. The removal is 0.3 to 1.3 s after the switch opens on all 15 bundles checked; when it comes first (a switch stuck closed) the window ends there.

**What to do:** Look at the window on the Mass & MLR plot. When the heater arrived after the switch closed, set the start to the time the message gives (the wall's arrival plus the 0.2 s start buffer).

### EXPOSURE_MANUAL {#exposure_manual}

**Severity:** info · **Step:** exposure

The exposure window was set by hand; the message names who and why.

**What to do:** Nothing; it records the decision.

### OPERATOR_ACK_DELAY {#operator_ack_delay}

**Severity:** info · **Step:** exposure

The operator acknowledged the heater-on prompt more than 5 s after the switch closed (1.7 to 2.75 s is usual). The window comes from the switch, never from the prompt.

**What to do:** Nothing, unless the delay hides a problem with the run.

## Mass

Tare, dry mass, diameter, the mass fit and the mass loss rate.

### MASS_GLITCHES_DROPPED {#mass_glitches_dropped}

**Severity:** info · **Step:** mass

Balance spikes (isolated samples about 344 g high, with no status flag) were dropped by the rule: more than 5 g from the running median of 51 samples. The message gives the count.

**What to do:** Nothing. Raw exports keep every sample.

### TARE_FALLBACK_USED {#tare_fallback_used}

**Severity:** warning · **Step:** mass

The method's `baseline` window is missing or holds 100 balance samples or fewer, so the tare is the mean of the 3 s ending 0.5 s before contact. In bundle runs that reads 15 to 47 mg high, because the heater is sliding over the chamber then.

**What to do:** Check the run's method steps; set a manual tare in the recipe if the fallback is wrong.

### HEATER_STEP_FORCE {#heater_step_force}

**Severity:** info · **Step:** mass

The balance stepped more than 0.15 g when the heater slid on or off (0.06 to 0.08 g is usual). The step is force on the balance, not mass; it is reported and never removed. The heater-on step is the mean 5 to 15 s after contact minus the tare, which counts mass already lost as a fall; for a specimen that loses mass from the start, `mass.heater_step_on = "extrapolated"` measures it at contact instead (USG gypsum: about +0.15 g, where the mean gives −0.04 to 0.00 g).

**What to do:** Look at the mass plot around contact and removal.

### DRY_MASS_SOURCE {#dry_mass_source}

**Severity:** warning · **Step:** mass

The dry mass does not come from the specimen database: it comes from an addition after the run or from the bundle (typed at the rig), or there is none, in which case the record is not shifted to the dry mass.

**What to do:** Add the specimen's weighings to the specimen database.

### DIAMETER_SOURCE {#diameter_source}

**Severity:** info or warning · **Step:** mass

Where the diameter came from, and what the bundle profile says. Info when it is the specimen database (or set by hand); warning for an addition, the bundle profile or a nominal value, because the diameter sets the area and so the mass loss rate (RO-70: profile +0.16 %, nominal −2.6 %).

**What to do:** For a warning, add a caliper reading to the specimen database.

### SPECIMEN_BUNDLE_DIFFERS {#specimen_bundle_differs}

**Severity:** info · **Step:** mass

The dry mass typed into the bundle differs from the specimen database's by more than 10 mg. The database value is used.

**What to do:** Nothing, unless the database is the one that is wrong.

### MASS_FIT_DIAGNOSTICS {#mass_fit_diagnostics}

**Severity:** warning · **Step:** mass

A stored Bayesian mass fit (made by an earlier version) may not have converged: R-hat above 1.01, effective sample size below 400, or divergent transitions.

**What to do:** Process the run again (the analytic fit); report it with the run id.

### MASS_CLOSURE {#mass_closure}

**Severity:** warning · **Step:** mass

The integrated mass loss rate times the area differs from the mass drop by more than 0.001 g.

**What to do:** Look at the mass and rate plots; report it with the run id.

### MLR_NEGATIVE_AT_EDGE {#mlr_negative_at_edge}

**Severity:** info · **Step:** mass

The mass loss rate is negative in the last 30 s of the record, where the spline has the least data. It is flagged, not altered.

**What to do:** Nothing; take care with the last seconds of the curve.

## Thermocouples

The wall and heater thermocouples.

### TC_TIMING_MODE_UNKNOWN {#tc_timing_mode_unknown}

**Severity:** warning · **Step:** thermocouples

The bundle's configuration does not say which timing mode the NI thermocouple channels used, so only the cold-junction correction is applied to the walls (the high-speed offsets are not).

**What to do:** Check the run's `config.toml`; report it with the run id.

## IR temperature

The region, its filter, the background and the back-face temperature.

### ROI_MANUAL {#roi_manual}

**Severity:** info · **Step:** region counts

The region was drawn by a person; the message names who and why.

**What to do:** Nothing; it records the decision.

### IR_CAL_RANGE_MISMATCH {#ir_cal_range_mismatch}

**Severity:** error · **Step:** ir

The IR file was recorded on another temperature range block than the calibration was fitted on (its factory constants differ). Temperatures would be wrong, so none are computed.

**What to do:** Nothing for this run; record on the 0 to 650 °C range.

### IR_TEMPERATURE_SKIPPED {#ir_temperature_skipped}

**Severity:** warning or error · **Step:** ir

The back-face temperature was not computed; the message says why (no IR camera, an unqualified recording profile, a missing input).

**What to do:** Follow the message.

### IR_SATURATED_PIXELS {#ir_saturated_pixels}

**Severity:** warning · **Step:** ir

Some ROI pixels sit at the camera's raw limits in some frames.

**What to do:** Check the hot frames; consider a higher range block for future runs.

### ROI_DETECTED {#roi_detected}

**Severity:** info · **Step:** ir

The region was found automatically from the variance image, with its centre, axes and pixel count.

**What to do:** Check it in the IR tab; draw one if it is wrong.

### ROI_DEGENERATE {#roi_degenerate}

**Severity:** warning · **Step:** ir

The ellipse fit was degenerate (a semi-axis under 10 px or a region under 1000 pixels) or failed, and the region is the circle of the largest high-variance blob.

**What to do:** Check the region in the IR tab; draw one if it is wrong.

### REGION_EMPTY {#region_empty}

**Severity:** warning · **Step:** ir

The run's filter left no pixel of the region, so there is no back-face temperature; the message gives each step's share removed.

**What to do:** Adjust the filter's steps for the run on the IR tab, or choose another filter (`ir.filter.name`). See [Filters](filters.md).

### FILTER_STEP_SKIPPED {#filter_step_skipped}

**Severity:** info · **Step:** ir

A step of the run's filter did not apply, and the message says why (the heater moves after the judged record, too few frames after heater-off, the exposure shorter than the step's start).

**What to do:** Nothing, unless the step matters for this run.

### ATMOSPHERE_FALLBACK {#atmosphere_fallback}

**Severity:** warning · **Step:** ir

The room sensors or the baseline window are missing, so the air and mirror temperature come from the inner wall over the first 10 s of exposure.

**What to do:** Type the room values into the recipe (`ir.radiometry.atmosphere.source = "manual"`).

### EPS_OUTSIDE_LOOKUP {#eps_outside_lookup}

**Severity:** info · **Step:** ir

Some frames are hotter or colder than the emissivity lookup covers; the end value is used and the frames are flagged (`TC beyond eps lookup`), their σ not inflated.

**What to do:** Nothing; take care with those frames.

### BACKGROUND_UNMEASURED {#background_unmeasured}

**Severity:** info · **Step:** ir

The reflected background comes from the fraction table for every frame (no band table), so every row is marked ambient unmeasured.

**What to do:** To use the background measured in the run, import its [band table](band-table.md) (File, Import band tables…, or `inputs import-band-tables`) and process the run again.

### BACKGROUND_FALLBACK_FRAMES {#background_fallback_frames}

**Severity:** info · **Step:** ir

The band table does not cover some frames (before contact, after its end); those use the fraction table and are marked ambient unmeasured.

**What to do:** Nothing.

### BACKGROUND_RECEIVER_DIFFERS {#background_receiver_differs}

**Severity:** warning · **Step:** ir

The band table's view factors were traced for another region than the one used (a drawn region).

**What to do:** Regenerate the band table for this region, or use the detected region.

### CAMERA_BANDS_REFUSED {#camera_bands_refused}

**Severity:** warning, or info for a run the cavity stage does not apply to · **Step:** ir

The default background is the run's camera bands, and they could not be used: the cavity stage did not run, failed, or refused them (a holder edge further off than the camera's small moves, a fit that did not run to its end). The fraction table gives the background instead, as without camera bands; its temperatures differ from the camera bands' by a kelvin or two, so a series of runs may now mix the two. The message says why.

**What to do:** Follow the message to make the camera bands usable, or set `ir.radiometry.background.provider = "fraction_table"` for the run to keep the fraction table without the finding.

### CAVITY_SKIPPED {#cavity_skipped}

**Severity:** info, or warning for a failure · **Step:** ir

The [cavity bands](cavity-bands.md) stage did not fit this run: a run that is neither a coupon nor a slug run (an IR scale target, tagged `ir-scale` or `target-…`, among them), a rig entry without cavity facts, no IR frames in a stretch it needs, no holder edge in the image, or the stage turned off (`ir.cavity.run`). As a warning: the stage failed (the message names the error), and the run's temperatures do not use it; with the camera-band background a failure stops processing instead. The message says which.

**What to do:** Nothing, unless the run should have its cavity bands; then follow the message (`ir.cavity.force` runs the stage on another kind of run; a failure names what to fix).

### CAVITY_THICKNESS_MISSING {#cavity_thickness_missing}

**Severity:** warning · **Step:** ir

The run has no sample thickness (specimen profile, manifest or nominal), so the face, and the cavity under it, cannot be placed. With the camera-band background, processing stops with this message.

**What to do:** Set the thickness in the specimen database or the bundle's manifest, then process the run again. For a run without a coupon, turn the stage off instead (`ir.cavity.run = false`).

### CAVITY_HOLDER_EDGE {#cavity_holder_edge}

**Severity:** warning · **Step:** ir

The holder's outer edge sits farther from the radius the registry predicts (95.60 px) than the registry's tolerance (1 px, about 1 %). Each run takes its own image scale from this edge, since the camera moves and is refocused a little between sessions (up to 0.3 % so far); an edge further off than that means the run was probably on another setup, where the cavity's facts may not hold. With the camera-band background, processing stops with this message.

**What to do:** Re-measure the camera facts on a target run, or choose another background for this run.

### CAVITY_EMISSIVITY_RANGE {#cavity_emissivity_range}

**Severity:** information · **Step:** ir

The nominal wall model uses the ring’s in-band emissivity above its highest measured temperature of 499 K. The check records the hottest exposed surface at the model outputs, including the camera tie.

**What to do:** Treat the boundary as provisional where the wall exceeds the measured range.

### CAVITY_UNDERSIDE_GAP {#cavity_underside_gap}

**Severity:** information · **Step:** ir

The ring underside's inner edge, as the camera reads it, sits more than 10 K from the wall model's, like for like (a straight line in radius over the model's underside, the run's mean). The wall model gives the bore wall's shape for the back boundary's T_surr; either it or the camera's reading of the underside is off, and only thermocouples there would say which. It stops nothing; T_surr is labelled provisional.

**What to do:** Nothing for the run. Thermocouples at the ring underside's inner edge and on the bore wall would settle it.

### CAVITY_FIT_UNFINISHED {#cavity_fit_unfinished}

**Severity:** warning · **Step:** ir

The residual against the opening's radius, with the rest of the geometry held, is lowest away from the fitted radius, and higher at the fit by more than a count (`ir.cavity.checks.r0_scan_counts`): the fit stopped before its minimum. A residual too flat to place its minimum ([`CAVITY_OPENING_LOOSE`](#cavity_opening_loose)), or a fit within a count of the lowest, is not held against the fit. With the camera-band background, processing stops with this message.

**What to do:** Look at the residual against the opening's radius on the IR tab's Cavity page; try another fit stretch (`ir.cavity.fit_window`), or choose another background for this run.

### CAVITY_OPENING_LOOSE {#cavity_opening_loose}

**Severity:** info · **Step:** ir

The residual hardly changes as the opening's radius moves ±0.2 px: the image places the opening only loosely. Usual on wood runs, where the anchor ring and the foil's cooler edge sit at the opening.

**What to do:** Nothing.

### CAVITY_WALL_STEEP {#cavity_wall_steep}

**Severity:** warning · **Step:** ir

With the check fits (`ir.cavity.check_fits`): the bore wall fitted as one level puts the opening well inside the top-and-bottom fit's, or fits clearly worse: the wall is far from flat. Fitted with its own opening, a steep wall's one-level temperature reads high (0 to +17 K in wood geometry); the camera bands take it at the main fit's opening, where it reads low instead (up to 22 K), which their uncertainty draws on coupon runs. Possible on wood runs; under 1 K on the back face.

**What to do:** Nothing; `ir.cavity.wall = "top_bottom"` gives the background the wall's line between top and bottom, for comparison.

### CAVITY_SLANT {#cavity_slant}

**Severity:** warning · **Step:** ir

With the check fits (`ir.cavity.check_fits`): the slant fitted free (the wall one level) puts the bore's bottom edge farther from where the camera's slant (`[camera_view]` in the rig entry) puts it than its limit. The bands move a few kelvin; the back face under 1 K.

**What to do:** If it recurs on several runs, re-measure the camera's slant.

### CAVITY_RESIDUAL {#cavity_residual}

**Severity:** warning · **Step:** ir

The fit's residual is large against the face's signal above the holder's surroundings: the image holds something the model lacks (a ragged foil edge, a reflection, a moved part).

**What to do:** Look at the residual on the IR tab's Cavity page.

### CAVITY_CHECK_NOT_JUDGED {#cavity_check_not_judged}

**Severity:** info · **Step:** ir

A check fit (the wall one level, or the slant free) did not move from the main fit's result, or did not converge within 150 evaluations, so its check cannot be judged: it neither passes nor fails the run. A step in the residual next to the fitted opening holds a check fit at its start.

**What to do:** Look at the residual against the opening's radius on the IR tab's Cavity page for a step.

## Group average

Averaging a group of replicate runs.

### GROUP_ONE_RUN {#group_one_run}

**Severity:** warning · **Step:** average

The group has one run, so its average is that run and every standard error is NaN.

**What to do:** Add replicates, or report the run on its own.

### GROUP_TRUNCATED {#group_truncated}

**Severity:** info · **Step:** average

The average stops with the shortest run; the seconds the longer runs have beyond it are not in it.

**What to do:** Nothing, or set `replicates.length = "available"` to keep them with their run count.

### GROUP_MEMBER_QA {#group_member_qa}

**Severity:** warning · **Step:** average

A member's own QA has an error.

**What to do:** Open that run and check it before using the average; leave it out of the group if it is bad.

### GROUP_RUN_EXCLUDED {#group_run_excluded}

**Severity:** info · **Step:** average

A person left a run of the group out; the message gives who and why.

**What to do:** Nothing.

## Retired codes

Codes of earlier versions are never used again with another meaning. Results
made before keep them as text.

| Code | Meant |
|---|---|
| `SEGMENTATION_CAL_DIFFERS` | The masks were made with another calibration than the temperature. |
| `OXYGEN_UNKNOWN` | The oxygen fraction was not recorded, so the attached-region rule was applied. |
| `ATTACHED_FRACTION_LOW` | Under 30 % of the region stayed attached in some frames, which had no temperature. |
