# Changelog

Notable changes to capa-analyze. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions come from
git tags through hatch-vcs, so there is no version number to edit by hand.

Changes that alter numbers a user would see (mass, mass loss rate,
temperature, uncertainty) are listed under **Numbers** and name the recipe
option that controls them.

## Unreleased

### Fixed

- **Windows: a run's result could fail to load or to be accepted** when the
  run list refreshed at the moment a job accepted its revision. Windows holds
  a file for a moment while it is replaced; reading or replacing it now tries
  again for up to two seconds.

## 0.1.0 - 2026-12-08

The first version.

### Added

- **Reading runs.** Opens capa run bundles (schema 2) without changing them:
  the manifest, channels by role, events and method windows, cameras, and a
  health report of the seal. SQLite files are opened read-only and immutable.
  `capa-analyze inspect` and `verify`.
- **IR frames without the vendor SDK.** Reads the recorded `.csq` file
  directly, with a frame index of physical and timed frames and the clock
  gaps. The counts equal the FLIR SDK's on 304 RO-70 frames. Atlas-compressed
  files open with the `jpegls` extra, as raw counts only until such a
  recording has been checked against the SDK.
- **Mass and mass loss rate.** The exposure window from the contact switch
  (the wall temperature when the switch is dead), despike, tare, the
  reference shift to the dry mass, and an analytic P-spline whose band is
  widened for the balance's correlated noise; the mass loss rate with its band
  on a 1 s grid. The smoothing weight λ comes from the V-curve, from
  cross-validation on blocks of the record, or is set by hand, on the Mass &
  MLR tab or in the recipe. The switch closing is checked against the heater
  arrival seen in the outer-wall temperature, as its opening is against the
  removal: a switch that closed more than 2 s before the heater was in place
  (USG-UL-2: 3.3 s) is reported with the start to set by hand.
- **Back-face temperature.** A dated instrument registry (camera response,
  mirror reflectance, paint emissivity, thermocouple corrections, the rig),
  shipped with the UMD CAPA snapshot. The region is detected or drawn by
  hand, and a filter chooses which of its pixels count: `whole_circle` (every
  pixel, the default), `bonded_region`, or a project's own. Each pixel is
  solved through the mirror path with its own ε(T), against the run's band
  table or the fraction table, with a Monte Carlo uncertainty.
- **Projects and revisions.** Results live in a project folder as immutable
  revisions that keep the exact recipe. The mass fit and the IR passes are
  stored and reused while their inputs are unchanged. Per-run changes are kept
  with who made them and when.
- **Specimens.** A lab-wide specimen database of weighings, caliper readings,
  conditioning, mounting and tests, with importers for a specimen registry
  (`.toml`) and a samples workbook (`.xlsx`). In CAPA Analyzer, measurements,
  conditioning and mounting are logged for one specimen or several at once.
  Lengths read in inches are stored in millimetres, and a balance is shown with
  its resolution. Foils have records of their own (`CU-12`): registered in
  batches with their material's defaults (form, stock thickness, template
  diameter), weighed and oxidized, and named by the mounting of the specimen
  glued to them, which refuses a foil used twice. Under a specimen's history,
  a chart of one quantity (such as the mass of the wood) against the date
  measured, with its conditioning steps; clicking a point selects its entry
  for correction.
- **Groups.** Replicate groups by material, flux, oxygen and thickness, runs
  left out or put back, the group average with its standard error, and
  `batch` to process and average a project.
- **Exports.** A run's Results (one row per second), Balance (every reading)
  and IR frames, and a group's Average, each as Excel, CSV or Parquet with the
  same columns. `<run_id>_detailed.csv` and `averaged.csv` keep the columns the
  research code reads. Also figures, one-page reports (HTML and PDF), IR
  temperature maps with radial profiles, a composite video, and IR clips.
- **Packed IR files.** A lossless copy of a run's IR file at about a quarter
  of its size, checked against the seal before it is kept; the original can be
  restored byte for byte. Runs read from the copy with the same numbers.
  `capa-analyze ir pack | unpack | verify | info | clip`.
- **Calibration.** `capa-analyze calibrate blackbody` and `calibrate
  emissivity` write new dated registry entries, never changing an existing one.
  `capa-analyze instrument init | list | show | check`.
- **Paint emissivity from a slug run's bundle.** `calibrate emissivity
  --from-bundle` reads a run of capa's `slug_holds` experiment: the signal
  over a 5 mm region around the slug thermocouple's tip, less the pixels that
  heat unlike the paint (the plates that hold the thermocouple in), one row
  per thermocouple sample labelled with its method window, the fraction-table
  background and the room sensors per row. The table takes the steady holds
  by default (`--windows`); the approaches, purge and cool-down are reported
  beside them as checks, with a figure of the region and of ε against
  temperature by window. New role `slug_temperature`. `--tc-lag` takes the
  slug thermocouple's lag off its readings, so the approaches can go in the
  table; `--exclude` leaves spans of the run out of it.
- **Paint emissivity from SLUG_r1 for runs from 2026-11-09.** The snapshot's
  new entry `emissivity/paint_slug_r1_camera` (holds and approaches of the
  2026-11-27 slug run, the thermocouple's 1.6 s lag taken off, a five-minute
  excursion near 285 °C left out, the reflected background from the run's own
  camera bands) replaces `paint_mdh5` from that date. Its curve is 0.001 to
  0.009 higher, so back faces read 0.3 to 2.1 K lower. `paint_slug_r1_bands`
  (the same rows with the research cavity field's background) and
  `paint_slug_r1` (with the fraction table's) are used only when pinned.
  `calibrate emissivity --from-bundle --background camera_bands` runs the
  cavity bands stage on the slug's frames for it.
- **Additions after the run.** Photos, masses and notes go into the bundle in
  their own sealed folder (`capa-analyze add`).
- **CAPA Analyzer**, the desktop application: a run list with one processing
  queue; Review, Mass & MLR, Channels, IR (with the filter panel), Video,
  Compare, Export, Specimens and Instruments; one time cursor across the
  run's tabs; changes from every tab collected and applied together. A
  welcome screen and a Help menu lead to a guide to a first run; every export
  goes through the Export tab; temperatures show in K or °C, and the window
  keeps its layout between sessions.
- **Command line and Python API**: `capa-analyze` and `capa_analyze.api`,
  with `revisions`, `project remove` and `group remove`, examples in every
  command's help, and one line per failed run instead of a traceback.
- **Install**: from PyPI (`uv tool install "capa-analyze[app]"`), or on
  Windows with one pasted PowerShell line that also adds the desktop and
  Start menu shortcuts; a lab PC without internet installs from a locked set
  of wheels (`tools/installer/`). No administrator rights either way.
- **Windows, Linux and macOS.** The tests run on all three; macOS needs
  version 15 or newer. On a Mac numpy and scipy use Accelerate, which
  processing in the caller's own process cannot hold to one thread, so the
  region detector's ellipse fit there may differ slightly from a lab PC's.
- **The cavity's image model** (`capa_analyze.methods.cavity`): the IR image
  round the face drawn from the cavity's measured geometry and the camera's
  blur and slant, the opening fitted to an image with every surface's radiance
  solved inside each step (terms the image barely sees, such as the face's
  centre, held by ties of fixed strength to their neighbours rather than
  left out, so the residual has no steps), the holder's outer edge, radiances through a run
  with the geometry held, and the face's view factors of the cavity's 43
  bands, traced as the research's band tables were. A recovery set
  (`tests/recovery`) checks it at full size on made-up images.
- **Cavity bands.** Processing a run with IR fits the cavity under the face
  once with the image model, reads each surface's radiance through the run,
  and checks itself (`ir.cavity`, on by default). Its bands are the reflected
  background by default (below); a failure inside it, or a check that refuses
  them, then leaves the run on the fraction table with a warning. Each
  run takes its own image scale from the holder's outer edge, since the
  camera moves and is refocused a little between sessions. IR scale target
  runs (tagged `ir-scale` or `target-…`) are a run kind of their own and are
  skipped, as other runs that are neither coupon nor slug runs. Two
  more fits that check the wall's shape and the slant are off by default
  (`ir.cavity.check_fits`). `capa-analyze ir cavity` and `Result.cavity()`
  report it; the exports gain Cavity bands (one row per second) and Band table
  (NPZ). The IR workspace shows the cavity fit's image, model, residual and
  toggleable fitted circles on the main IR view (aligned with the frame and
  region), while the **Cavity** side tab stacks each surface through the run,
  `T_surr`, the opening's residual scan and the checks vertically with
  double-click enlargement. Window divider states are keyed by named splitter
  and preserve each splitter's orientation across tab switches.
- **The back boundary's T_surr** for an inverse model of a coupon
  (`ir.cavity.tsurr`, on by default on coupon runs, about a minute): the
  insulation ring's bore wall modelled through the run with the run's own
  boundaries, shifted every 10 s to the camera's one-level wall, and the
  surroundings temperature the exported back face sees, with the whole bore
  disc's beside it and a range labelled provisional until the wall's shape is
  measured. Exported as Back boundary T_surr (`<run>_tsurr.csv`, its view
  factors and the range's definition in the provenance); shown on the Cavity
  page. `CAVITY_UNDERSIDE_GAP` (information) says when the ring underside the
  camera reads and the model's differ by more than 10 K. No number of the
  run's own results moves.

### Numbers

- The rig entry's camera slant uses the calipered 32.89 mm depth from the holder
  edge to a 7.25 mm coupon face (+0.0456 rather than +0.0449 px/mm along image y).
  Under the tied fit this moves the validated SLUG_r1 hold 5 refit by +0.006 px
  and −2.24 / −0.28 K (wall top / bottom), and DF-72 by −0.062 px and +3.83 / +0.79 K.
- Each tie keeps the same residual component throughout a geometry fit, including when a term disappears.
  The tied opening scan reports the fitted mean-square objective in counts and its measured endpoint on a descending scan.
- A steady cavity now flags an unusual sector spread even when its median rise is zero.
  The opening check uses the sampled endpoint when a scan is still descending.
- The opening fit now starts from the punched 65.0 mm bore instead of 65.5 mm
  (the median fitted bore across the fifteen November wood runs is 65.0 mm).
- A camera-band table imported from an export retains its per-row gaps.
  Research tables retain their recorded coverage convention. Re-running the
  `emissivity/paint_slug_r1_camera` extraction under the updated +0.0456 px/mm
  slant keeps all 21,867 valid rows and moves `T_amb_eff_K` by −0.017 K median
  and emissivity by at most +8.1e-6 (median +3.5e-6).
- The camera-distance uncertainty now reprojects a held anchor at its measured depth.
  At 13 mm nearer on DF-72 its image radius decreases by 0.195 px. A free anchor retains its fitted pixel radius.
- Flat or shallow opening scans now widen beyond ±0.2 px (up to ±1.0 px in 0.05 px steps)
  until both one-count crossings are resolved, so `opening_sigma` measures the true valley width
  instead of capping at 0.400 px while the flatness check keeps its ±0.2 px span.
- The wall model uses M Board conductivity when the specimen records Kaowool M Board.
  On DF-72 this raises the camera-tied run mean by 0.013 K with the other inputs held.
- The wall model uses covered camera inputs and the holder bore before exposure for room temperature,
  or the measured open end when no pre-exposure row exists. Its export retains the exact back-face
  column and derives both surroundings temperatures from interpolated irradiation. On DF-72 the
  previous back-face interpolation differed by up to 0.55 K. A blocking camera gate suppresses the boundary.

The defaults reproduce production's numbers except for the following.

- The back-face temperature is the mean temperature of every pixel of the
  region (`ir.radiometry.quantity = "mean_pixel_temperature"`). Production
  removed the region's cold holes first and inverted the region's mean signal
  once. On RO-70 `TC back 1` differs from production's by a median of −0.40 K
  (−2.1 to +0.5 K). `"temperature_of_mean_signal"` gives production's
  quantity; where production found no cold hole in a frame, the temperature
  and its σ are then production's.
- The spatial part of the temperature's σ counts the camera's native pixels
  (`ir.uncertainty.spatial_pixels = "native"`): the displayed image upsamples
  them 2 × 2, so production's count understated it by half.
  `tc_sigma_spatial_k` doubles (RO-70: a median of 0.054 to 0.108 K);
  `tc_back_1_sigma_k`, dominated by the shared terms, moves by 0.03 %.
  `"displayed"` gives production's.
- The mass and mass loss rate bands are the analytic P-spline's, widened by
  each run's noise factor (`mass.smooth.noise = "psd_band"`): ×1.04 to ×1.65
  the plain analytic band on the red oak 25 kW runs and ×1.71 to ×2.32 on the
  Douglas fir 30 kW runs, where production's Bayesian band was ×1.03 to ×1.50.
  The curves are production's. Production's stored Bayesian draws still read
  and give its band exactly.
- Options that change numbers when switched on: `mass.smooth.grid =
  "evaluate_spline"`, `mass.smooth.axis = "exposure_seconds"` (about 1e-9
  relative on RO-70) and `ir.frames.precision = "float64"`.
- `mass.smooth.lambda_method = "blocked_cv"` chooses the smoothing weight by
  cross-validation on 10 s blocks (`cv_block_s`, `cv_folds`, `cv_rule`)
  instead of the V-curve; `"fixed"` takes `mass.smooth.lambda_value`. On
  three USG gypsum runs at 35 kW/m² the V-curve's fit had an effective
  dimension of 6 to 10, and after the first 30 s its residuals (5 s means)
  reached 32 to 76 mg (rms 10 to 22 mg); cross-validation's had 25 to 38,
  residuals up to 13 to 37 mg (rms 4 to 7 mg) and a sharper end of
  dehydration in the mass loss rate.
- `mass.heater_step_on = "extrapolated"` measures the reported heater-on step
  at contact, from a line through the readings 0.5 to 5 s after it, instead of
  the mean 5 to 15 s after, which counts mass already lost as a fall. On USG
  gypsum it gives +0.15 g where the mean gives −0.04 to 0.00 g. The mass and
  mass loss rate do not change.
- The IR image's pixel size on the painted face follows the sample's
  thickness (the rig entry's `[image_scale]`): 0.4912 mm on a face 12 mm below
  the cup's top, measured on a painted-bar target, and 0.26 % larger per mm
  higher (0.497 mm under a 7 mm coupon with its adhesive and foil). It was
  0.485 mm for every run. It sets the millimetre lengths of a filter's steps
  (the default `whole_circle` has none) and the slug calibration's 5 mm
  region: 10.18 px on SLUG_r1's 12 mm slug, where it was 10.31 px. The
  thickness is the bundle's; the filter's facts record it and its source.
- The rig's stack is the calipered one (cup floor 0.889 mm, holder bore
  14.75 mm deep), so the camera sits 393.4 mm from the 12 mm reference face,
  not 397 mm: the image scale under a 7 mm coupon moves from 0.49708 to
  0.49713 mm/px. The rig entry gains `[cavity]` (the cavity's measured
  dimensions) and `[camera_view]` (the camera's blur, slant and clean
  sectors), each value with its source.
- **The reflected background is the run's own camera bands**
  (`ir.radiometry.background.provider = "auto"`, the default): the cavity
  bands stage's band table, seen from the run's region. Where they cannot be
  used (the stage did not run, its holder edge is off, or its fit stopped
  short) the run takes the fraction table, with
  `CAMERA_BANDS_REFUSED` and the background in use named in the cavity
  report. An imported band table is
  used only when named (`"band_table"`); a project processed when `auto`
  meant its imported tables shows its results as out of date until processed
  again. On the fifteen wood runs of 2026-11 the back face (`TC back 1`, run
  medians) reads −0.03 to +0.89 K (median +0.47 K) against their imported
  research tables, and −1.1 to −2.6 K (median −2.0 K) against the fraction
  table, the default without an imported table. `"fraction_table"` or
  `"band_table"` gives the old numbers. The first processing of a run adds
  about 3 to 10 minutes (4 threads) for the cavity fit and one more read of
  the IR file.
- **The camera bands' uncertainty is their geometry's**
  (`ir.cavity.uncertainty = "geometry"`): the opening (its residual's valley,
  0.4 px on DF-72, where the image places it loosely), the blur, the camera's
  distance, the bore's taper, the slant and the anchor ring's corner each move
  the bands their own way, and on coupon runs the bore bands may read up to
  22 K low (a one-sided draw). It replaces the one 15 K offset of the
  camera-read bands for camera bands: on DF-72 `tc_sigma_reflected_k` is
  0.28 K (median) where the offset gave 0.37 K; `tc_back_1_sigma_k` moves
  by under 0.01 K. `"offset"` gives the 15 K offset, which imported tables
  keep.
