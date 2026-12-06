---
description: What every mass and mass loss rate column of capa-analyze's outputs means, with the uncertainty columns defined exactly.
---

# Uncertainty and output fields

## The columns most people need

From a run's results (`<run_id>_detailed.csv`, the Results sheet) and a
group's average (`averaged.csv`, the Average sheet). The exact definitions of
these and every other column follow.

| Column | What it is |
|---|---|
| Time (s) | Exposure time: seconds from the start of the exposure (defined below). |
| Mass (g) | The smoothed specimen mass. The record is shifted so that it starts at the specimen's dry mass. |
| MLR (kg/m2/s) | Mass loss rate per square metre of exposed specimen. |
| MLR SD (kg/m2/s) | **The uncertainty of the mass loss rate**: one standard error. Use this one. |
| MLR SE (kg/m2/s) | Not a standard deviation and not symmetric: half the upper band width, divided by 1.96. Kept so older spreadsheets still read the file. Use MLR SD instead. |
| MLR lower 95 %, MLR upper 95 % (kg/m2/s) | The edges of the 95 % band of the mass loss rate. |
| TC back 1 (K) | Back-face temperature from the IR camera (not a thermocouple): the mean temperature of the region's pixels. |
| TC back 1 sigma (K) | Its total 1 sigma. Almost all of it is shared by every frame of the run (mostly the calibration), so it does not shrink when frames are averaged. |
| MLR (kg/m2/s) SE, in the average | Between-run standard error of the mean mass loss rate: the scatter between specimens only. |
| TC back 1 (K) combined SE, in the average | The between-run standard error and the runs' mean sigma combined, so it includes the calibration that every run shares. |

## Time zero and the mass band

The same word has meant different things in earlier outputs, so every column
is defined here. Times are on **exposure time**: seconds from the first
balance sample inside the exposure window (it is 0.2 s plus at most one
balance period, 20 ms, after the heater closed the contact switch).

The mass fit is the analytic P-spline: the curve is the penalized
fit; the band is the curve ± 1.96 standard errors, the delta-method error
`sqrt(φ B A⁻¹ Bᵀ)` (φ the residual variance) times the run's noise factor
`√k`, where `k` is the residuals' power spectral density over 0.03 to 0.1 Hz
over the white-noise level, never below 1 (`mass.smooth.noise`). `k`, the
10 s batch-means figure and the residuals' lag-1 autocorrelation are in the
summary's `fit`.

A revision made by an earlier version with the Bayesian fit keeps its
meaning: the
curve is the posterior mean and the band edges are the 2.5 % and 97.5 %
posterior percentiles.

## The 1 s product (`product_1s.parquet`)

| Column | Unit | Definition |
|---|---|---|
| `time_s` | s | Exposure time, whole seconds from 0 to the last whole second of the record. |
| `mass_g` | g | Smoothed specimen mass, interpolated linearly from the balance samples to the second. The balance record is shifted so that its tare level equals the specimen's dry mass. |
| `mass_lower_g`, `mass_upper_g` | g | Lower and upper edges of the 95 % band of the smoothed mass. |
| `mlr` | kg/m²/s | Mass loss rate: minus the analytic derivative of the mass spline, over the exposed area `π d²/4` (d the specimen diameter). |
| `mlr_p2_5`, `mlr_p97_5` | kg/m²/s | Lower and upper edges of the 95 % band of the mass loss rate (after the sign change, so `mlr_p2_5 ≤ mlr ≤ mlr_p97_5`). |
| `mlr_sd` | kg/m²/s | Standard error of the mass loss rate: the noise-corrected delta-method error (over the posterior draws, `ddof = 0`, for a stored Bayesian fit). |
| `mlr_se` | kg/m²/s | The legacy `MLR SE`: `(mlr_p97_5 − mlr) / 1.96`. Half the upper band width; **not a standard deviation** and not symmetric. Kept exactly for compatibility. |
| `tc_back_1_k` | K | Back-face temperature: the mean temperature of the region's pixels. At about 2 Hz each native pixel (2 × 2 block of the displayed image) is solved through the mirror path with its own ε(T) and the background at its own temperature, and they are averaged; between those frames the mean is carried by its difference to the temperature of the region's mean signal (`t_mean_pixel_k` per frame); interpolated from the exposure frames to the second, NaN after the last valid frame. `ir.radiometry.quantity = "temperature_of_mean_signal"` reports instead the temperature of the region's mean raw signal, over every pixel, the quantity the lab's results reported before. Where the foil is uneven the mean signal reads hotter than the mean temperature, because the signal grows faster than the temperature. |
| `inner_wall_k`, `outer_wall_k` | K | Wall thermocouples on the grid, NI 9214 corrections removed (cold-junction emf; high-speed offsets in high-speed mode). |
| `heater_k` | K | The heater controller's reading on the grid (not an NI channel; no correction). |
| `tc_back_1_sigma_k` | K | Total 1 sigma of `tc_back_1_k` per frame: the Monte Carlo standard deviation over all roots (`ddof = 1`), with the calibration's lack-of-fit rms and the camera-state term added in quadrature. A marginal of an almost fully run-correlated error: only the spatial part is frame-independent. With the `gum` method, the first-order equivalent. |
| `tc_sigma_shared_k` | K | Part from the roots shared with the emissivity extraction (response constants, reflectance, path length), drawn on both sides, so their cancellation is included. |
| `tc_sigma_emis_ind_k` | K | Part from the emissivity curve's independent uncertainty (the calibration thermocouple's smooth bias and the per-bin rest). |
| `tc_sigma_spatial_k` | K | Part from the spatial standard error of the region's mean signal (`sd / √n`, n the region's native pixel count: a quarter of the displayed one, which upsamples it; `ir.uncertainty.spatial_pixels = "displayed"` counts the displayed pixels instead). |
| `tc_sigma_reflected_k` | K | Part from this run's air and mirror temperature, humidity and wall thermocouple, and the bands the camera reads: for camera bands, the cavity geometry's inputs and on coupon runs the wall's one-sided reading doubt (`ir.cavity.uncertainty = "geometry"`, [the inputs](cavity-bands.md)); for an imported table, one common offset of its camera-read bands (σ `ir.radiometry.background.sigma_band_k`). |
| `tc_sigma_naive_k` | K | What independent quadrature of the published σ_ε with the other terms would claim. For comparison only; never for fitting. |
| `tc_sigma_camera_k` | K | The camera-state term: half the temperature change for a ±2 % scale on the emissivity transfer. |
| `tc_beyond_eps_lookup` | 0 or 1 | 1 where the temperature is outside the emissivity lookup's range (the end value was used; σ not inflated). |
| `tc_ambient_unmeasured` | 0 or 1 | 1 where the reflected background came from the fraction table (no band table, camera bands refused, or outside their coverage; for the camera bands, outside their covered rows). |
| `tc_back_1_spread_k` | K | Standard deviation of the region's pixel temperatures (`ddof = 0`): how uneven the foil is, not how well its mean is known (that is `tc_sigma_spatial_k`). NaN with `temperature_of_mean_signal`. |

With the default output grid (`interpolate_samples`) every column is evaluated
at each balance sample and then interpolated to whole seconds. The `evaluate_spline` option evaluates the spline directly on the grid.

## Every balance sample (`product_mass_samples.parquet`)

| Column | Unit | Definition |
|---|---|---|
| `time_s` | s | Exposure time of the sample. |
| `run_time_s` | s | Run time of the sample (seconds from the run start). |
| `mass_g` | g | Balance reading after despike, shifted to the dry mass. Samples sharing a microsecond are averaged. |
| `smoothed_mass_g`, `smoothed_mass_lower_g`, `smoothed_mass_upper_g` | g | The smoothed mass and its band at the sample. |
| `residual_g` | g | `mass_g − smoothed_mass_g`. |
| `mlr`, `mlr_p2_5`, `mlr_p97_5`, `mlr_se` | kg/m²/s | As in the 1 s product, at the sample. |

## Exported tables

Excel, CSV and Parquet hold the same columns under the same names, in this
order; the workbook's Columns sheet says what each holds. The results and the
average start with a fixed set of columns, so scripts that read
`<run_id>_detailed.csv` and `averaged.csv` by name keep working, formatted the
same way: in the
results `Time (s)` is whole seconds and the two flags print as 0 or 1; in the
average every column is a float. The columns after them were added later;
code that reads these files by column name is not affected. Yes/no columns
of the IR frames are 0 or 1.

`TC attached fraction` is 1 where `TC back 1` is valid and empty elsewhere
(the inverse fits read the column; the attached-region mask was removed);
a result made before keeps its own values.

### Results

`<run_id>_detailed.csv`, `.parquet`, sheet Results; from `product_1s.parquet`.

| Column | From |
|---|---|
| Time (s) | `time_s` |
| Mass (g) | `mass_g` |
| MLR (kg/m2/s) | `mlr` |
| MLR SE (kg/m2/s) | `mlr_se` |
| TC back 1 (K) | `tc_back_1_k` |
| Inner Wall Temperature (K) | `inner_wall_k` |
| Outer Wall Temperature (K) | `outer_wall_k` |
| Heater Temperature (K) | `heater_k` |
| TC back 1 sigma (K) | `tc_back_1_sigma_k` |
| TC sigma shared (K) | `tc_sigma_shared_k` |
| TC sigma emis-ind (K) | `tc_sigma_emis_ind_k` |
| TC sigma spatial (K) | `tc_sigma_spatial_k` |
| TC sigma reflected (K) | `tc_sigma_reflected_k` |
| TC sigma naive (K) | `tc_sigma_naive_k` |
| TC sigma camera (K) | `tc_sigma_camera_k` |
| TC beyond eps lookup | `tc_beyond_eps_lookup` |
| TC ambient unmeasured | `tc_ambient_unmeasured` |
| TC attached fraction | `tc_attached_fraction` |
| Mass lower 95 % (g) | `mass_lower_g` |
| Mass upper 95 % (g) | `mass_upper_g` |
| MLR lower 95 % (kg/m2/s) | `mlr_p2_5` |
| MLR upper 95 % (kg/m2/s) | `mlr_p97_5` |
| MLR SD (kg/m2/s) | `mlr_sd` |
| TC back 1 spread (K) | `tc_back_1_spread_k` |

### Balance

`<run_id>_balance.csv`, `.parquet`, sheet Balance; from `product_mass_samples.parquet`.

| Column | From |
|---|---|
| Time (s) | `time_s` |
| Run time (s) | `run_time_s` |
| Balance reading (g) | `mass_g` |
| Mass (g) | `smoothed_mass_g` |
| Residual (g) | `residual_g` |
| MLR (kg/m2/s) | `mlr` |
| MLR SE (kg/m2/s) | `mlr_se` |
| Mass lower 95 % (g) | `smoothed_mass_lower_g` |
| Mass upper 95 % (g) | `smoothed_mass_upper_g` |
| MLR lower 95 % (kg/m2/s) | `mlr_p2_5` |
| MLR upper 95 % (kg/m2/s) | `mlr_p97_5` |

### IR frames

`<run_id>_ir_frames.csv`, `.parquet`, sheet IR frames; from `product_frames.parquet`.

| Column | From |
|---|---|
| Frame | `frame` |
| Time (s) | `time_s` |
| Run time (s) | `t_ns` |
| Region pixels | `pixels_roi` |
| Mean signal (counts) | `mean_roi` |
| Signal SD (counts) | `sd_roi` |
| Saturated pixels | `saturated` |
| Mean pixel temperature (K) | `t_mean_pixel_k` |
| Temperature of mean signal (K) | `t_back_k` |
| Emissivity | `eps` |
| Inner Wall Temperature (K) | `t_wall_k` |
| Background temperature (K) | `background_k` |
| Background from band table | `background_band_table` |
| TC beyond eps lookup | `beyond_lookup` |
| TC back 1 sigma (K) | `sigma_total` |
| TC back 1 sigma without camera (K) | `sigma_total_no_camera` |
| TC sigma shared (K) | `sigma_shared` |
| TC sigma emis-ind (K) | `sigma_emis_ind` |
| TC sigma spatial (K) | `sigma_spatial` |
| TC sigma reflected (K) | `sigma_reflected` |
| TC sigma naive (K) | `sigma_naive` |
| TC sigma camera (K) | `sigma_camera` |

`Run time (s)` is `t_ns` in seconds.

### Average

`averaged.csv`, `averaged.parquet`, sheet Average; from `product_avg.parquet`.

| Column | From |
|---|---|
| Time (s) | `time_s` |
| Mass (g) | `mass_g` |
| Mass (g) SE | `mass_g_sem` |
| MLR (kg/m2/s) | `mlr` |
| MLR (kg/m2/s) SE | `mlr_sem` |
| TC back 1 (K) | `tc_back_1_k` |
| TC back 1 (K) SE | `tc_back_1_k_sem` |
| TC sigma_T mean (K) | `tc_sigma_mean_k` |
| TC back 1 (K) combined SE | `tc_combined_se_k` |
| TC n replicates | `tc_n` |
| Mass n replicates | `mass_n` |
| MLR n replicates | `mlr_n` |
| TC sigma shared mean (K) | `tc_sigma_shared_mean_k` |

## Summary (`summary.json`, Excel "Summary" sheet)

| Field | Definition |
|---|---|
| `peak_mlr_kg_m2_s`, `peak_mlr_time_s` | Largest value of `mlr` on the 1 s grid and its exposure time. |
| `total_mass_loss_g` | `mass_g` at the first grid point minus `mass_g` at the last. |
| `mlr_integral_g` | `∫ mlr · A dt` by the trapezoid rule on the 1 s grid, in g. |
| `closure_error_g` | `mlr_integral_g − total_mass_loss_g` (QA limit 0.001 g). |
| `residue_fraction` | Last `mass_g` over the dry mass. |
| `tare_g`, `tare_source` | Balance level before exposure and how it was taken. |
| `heater_step_on_g`, `heater_step_off_g` | Apparent balance steps when the heater slid on and off (force, not mass; not removed). `heater_step_on_rule` says how the on step was measured (`mass.heater_step_on`). |
| `dry_mass_g`, `diameter_mm` and their `_source` | The values used and where they came from. |
| `fit` | Smoother, penalty weight (`lambda`) and how it was chosen (`lambda_method`; for `blocked_cv` also `cv_rule`, `cv_block_s`, `cv_folds`, `cv_lambda_min`, the weight of the best prediction, and `lambda_at_bound`), the fit's effective dimension (`effective_dimension`), whether the stored fit was reused, its key, the noise correction (`noise_correction`, `noise_variance_factor`, `noise_se_factor`, `noise_psd_ratio`, `noise_band_hz`, `noise_batch_ratio`, `residual_lag1`), and for a stored Bayesian fit R-hat, effective sample size and divergences. |
| `peak_back_temperature_k`, `peak_back_temperature_time_s` | Largest `tc_back_1_k` on the grid and its exposure time. |
| `median_tc_sigma_k` | Median of `tc_back_1_sigma_k`. |
| `region` | The region used: its geometry, pixel count, native pixel count (`native_pixels`) and source (`ellipse_variance`, `blob_fallback` or `drawn`). |
| `back_temperature_quantity` | `mean_pixel_temperature` or `temperature_of_mean_signal`: what `tc_back_1_k` is. |
| `filter` | The run's filter ([Filters](filters.md)): its `name`, `title`, `sha256` and number of `steps`; with steps, `heater_off_s` and `judged_at_s` (exposure seconds), `kept_share` (of the region before filtering), `removed_share` per step, `skipped` (step and why), `switched_off`, and `image_scale`: the pixel size on the painted face (`mm_per_px`), the face's depth below the cup's top (`face_depth_mm`), and the sample thickness it came from (`thickness_mm`, `thickness_source`: `bundle_profile`, `manifest`, `manifest_nominal` or `none`). |

## Per frame (`product_frames.parquet`)

One row per timed IR frame: `frame`, `t_ns` (run time), `time_s` (exposure
time); the mean, standard deviation and pixel count of the region's raw
counts (`mean_roi`, `sd_roi`, `pixels_roi`) and `saturated` (region pixels at
the raw limits, counted and not removed);
`t_back_k` (the temperature of the region's mean signal: the nominal the σ
are computed for), `eps` (its emissivity), `t_wall_k` (corrected inner wall),
`background_k` (the effective background at the nominal),
`background_band_table` (covered by the band table), `beyond_lookup`, the σ
components above without the `tc_` prefix (`sigma_total`,
`sigma_total_no_camera`, `sigma_camera`, `sigma_shared`, `sigma_emis_ind`,
`sigma_spatial`, `sigma_reflected`, `sigma_naive`), and `t_mean_pixel_k`
(the mean pixel temperature, the reported back-face temperature; NaN with
`temperature_of_mean_signal`). The raw statistics are float32 arithmetic by
default (`ir.frames.precision`).

## Cavity bands (`product_cavity.parquet`)

One row per 1 s bin of the [cavity bands](cavity-bands.md) stage, when it
ran: `time_s` (the bin's mean frame time, exposure seconds), `frames`,
`covered`, the model's residual `rms_counts` (wall top and bottom) and
`rms_one_level_counts`, and for each surface its median over sectors with the
coldest and hottest sector (`<surface>_k`, `<surface>_min_k`,
`<surface>_max_k`), radiosity temperatures (emissivity 1) through the run's
mirror and air: `wall_one_level`, `wall_top`, `wall_bottom`,
`ring_underside_inner`, `ring_underside_outer`, `holder_bore_top`,
`holder_bore_bottom`, `holder_underside_inner`, `holder_underside_outer`,
`beyond`, `face_centre`, `face_edge`, and on coupon runs `face_rim` and
`anchor`; each uncertain input's move of each surface, K
(`<surface>_d_<input>_k`, [the inputs](cavity-bands.md)); and
`camera_background_k`, the camera bands' effective background
at the nominal camera response, on covered rows. Exported as Cavity bands, `<run>_cavity_bands.csv`, under the
names `Time (s)`, `Frames`, `Covered`, `Residual rms (counts)`, and
`<Surface> (K)`, `<Surface> min (K)`, `<Surface> max (K)` (for example
`Wall, one level (K)`).

The provenance records the stage under `inputs.ir.cavity`: whether it ran
(and why not), the geometry, every check with its value and limit, the holder
edge, the face's depth and the product keys. With the camera bands as the
background, `inputs.ir.background` names the provider `camera_bands`, the
table's digest (`table = "camera_bands:…"`), the series key, the receiver and
its view factors by group.

## The filter's maps (`filter_region.npz`)

Written when the filter has steps. Native-pixel images (160 × 120): `circle`
(the region before filtering), `region` (after), `interior` (after the edge
trim), and per step `removed/<id>` (the pixels it removed) and `measure/<id>`
(the map it decided on: W/m², s or K).

## Pixel temperatures (`product_pixels.parquet`)

One row per frame of the pixel temperatures (about 2 Hz, the timed frame at or
before each half second): `frame`, `t_ns`, `time_s`, `t_mean_pixel_k` (mean of
the region's native pixel temperatures), `t_sd_pixel_k` (their standard
deviation) and `pixels_valid` (how many had a temperature), over the filtered region. The images
themselves, over the region before filtering, are a keyed product (`ir_pixels`): each native pixel's temperature
in 0.02 K steps.

## A group's average (`product_avg.parquet`)

The members' 1 s products, in run-id order, aligned by row (every run starts
at exposure time 0 on the same grid). By default the average stops with the
shortest run (`replicates.length = "truncate"`, the default); `available`
keeps every second any run has, and the `n` columns say how many runs each
row averages. The arithmetic is NumPy's NaN-aware mean and `std(ddof = 1)`
over the runs with a value.

| Column | Unit | Definition |
|---|---|---|
| `time_s` | s | Exposure time of the row. |
| `mass_g`, `mlr`, `tc_back_1_k` | g, kg/m²/s, K | Mean over the runs with a value. |
| `mass_g_sem`, `mlr_sem` | g, kg/m²/s | Between-run standard error of the mean, `std(ddof=1) / √n`; NaN where fewer than two runs have a value. Scatter between specimens only. |
| `tc_back_1_k_sem` | K | The same for the temperature, NaN where fewer than two runs have one. |
| `mass_n`, `mlr_n`, `tc_n` | | Runs with a value at the row. |
| `tc_sigma_mean_k` | K | Mean of the runs' `tc_back_1_sigma_k`. Mostly the shared calibration: it does **not** average down with more runs. |
| `tc_sigma_shared_mean_k` | K | Mean of the runs' `tc_sigma_shared_k`, the part shared with the emissivity extraction. |
| `tc_combined_se_k` | K | `√(SEM² + tc_sigma_mean_k²)`, each missing term taken as 0; NaN where the mean is NaN. |

## Group summary (`summary.json` of a group revision, Excel "Runs" sheet)

`runs` lists each member with its revision, specimen, dry mass, worst QA,
rows and the metrics `peak_mlr_kg_m2_s`, `peak_mlr_time_s`,
`total_mass_loss_g`, `residue_fraction`, `peak_back_temperature_k` and
`exposure_duration_s`; `statistics` gives each metric's mean, standard
deviation (`ddof = 1`) and count over the runs. `peak_mean_mlr_kg_m2_s` and
`peak_mean_mlr_time_s` are the largest mean MLR and its time.
