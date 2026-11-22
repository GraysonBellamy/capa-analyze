---
description: Filters choose which pixels of the region the back-face temperature averages; the steps, their settings, the bonded region and filter files.
---

# Filters

The back-face temperature is the mean temperature of the pixels in the
region. A **filter** decides which pixels of the region count. It is a short
file that lists steps, in order, each with its numbers. You can read it,
change its numbers for one run on the IR tab, or copy it and make your own.

capa-analyze ships two filters:

| Filter | What it keeps |
|---|---|
| `whole_circle` (the default) | every pixel of the region (detected or drawn) |
| `bonded_region` | the foil still bonded to the coupon at the end of the record (the research repo's rules) |

Choose one for a run, a group or the whole project with the setting
`ir.filter.name`. Change one number for one run with
`ir.filter.changes.<step>.<setting>`, for example
`ir.filter.changes.sudden_fall.fall_k = 7.0`. Switch a step off for a run with
`ir.filter.changes.<step>.enabled = false`.

## On the IR tab

The IR tab's **Filter** tab (beside **Temperature**) shows the run's filter:

- **Choose a filter.** Use the dropdown at the top. **Save as filter file…**
  keeps the numbers on screen as a filter of the project. **Load filter
  file…** brings a filter file into the project.
- **Each step is a box.** Tick or untick it to switch the step on or off for
  this run. Each setting has a slider and a number; a number this run changes
  from the filter file is in bold. **Show map** puts what the step measured
  on the image.
- **The preview updates as you move.** The filter runs over the accepted
  result's pixel temperatures. Under each step is its share of the region
  removed. The temperature plot shows the back-face temperature over the
  previewed region, dashed.
- **The Filter layer on the image** shows what the filter does. The image
  turns grey so the colours read. Each test has its own colour, the same in
  every filter and next to its box in the panel: heater-off loss blue,
  sudden fall orange, ring comparison aqua (both sides). Pixels the finishing
  steps trim (edge trim, margin, small pieces) are dimmed. The region kept is
  outlined, dark outside and light inside. A legend under the image names
  each colour with its step's share, and says whether you see the result as
  processed or a preview of changes. Point at a pixel to read why it is in
  or out, for example "removed by ring comparison: 12.4 K colder than the foil
  at the same radius (limit 10 K)". The test colours are chosen to stay
  distinct with colour-vision deficiency.
- **Show map** shows what a step measured on its own scale. Heat lost and the
  difference from the ring are blue below zero, red above and grey near zero;
  a time or a depth is one blue, darker for more. The step's limits are
  dashed on the colour scale and written under the image, and the pixels it
  removes are outlined.
- **Changes wait for Apply.** Every change joins the run's changes above the
  tabs, and Apply there processes the run with them. **Undo this run's filter
  changes** drops them.

The preview needs the run's pixel temperatures, so process the run once
first.

## How a filter runs

Processing converts each pixel of the region to temperature twice a second,
at the camera's own resolution (160 × 120; the IR file's 320 × 240 image is an
upsample of it). The filter's steps run over those pictures, one after the
other. A **test** removes foil it judges not bonded; a **finishing step**
tidies what is left. What a step removes stays removed. One fixed region
serves the whole record. The back-face temperature, its uncertainty and its
spread are then computed over that region.

Each step records what it measured (a map in its own unit) and what it
removed. Both are kept with the result (`filter_region.npz`) and shown on the
IR tab. The result's summary gives each step's share of the region removed
and why a step did not apply.

## The steps

### `edge_trim`: trim the edge

Cuts the outer edge of the region. What remains is the region's **interior**,
which the tests judge. The smoothing in the heater-off step reaches this far.

| Setting | Default | Meaning |
|---|---|---|
| `edge_mm` | 2.0 mm | width cut from the region's edge |

### `heater_off_loss`: heat lost at heater-off (test)

When the heater moves away, a bonded column of char cannot react within
seconds: its diffusion time is minutes. Foil that loses heat of its own in
those seconds had a source of its own, such as heater light through the edge
gap or a crack. The test compares the heat the foil receives from above just
before heater-off and `after_s` later, from the thin-sheet energy balance of
the copper foil (radiation and gas gap below it, conduction along it, and
its own heat capacity). It removes foil that lost more than `loss_w_m2`.

It is read only when the heater moves at the end of the judged record, and
only when there are frames after heater-off. Otherwise it does not apply,
and the result says so.

| Setting | Default | Meaning |
|---|---|---|
| `loss_w_m2` | 250 W/m² | remove foil that lost more heat from above than this |
| `after_s` | 8 s | when after heater-off the step is read |
| `window_s` | 2 s | frames averaged at each end of the step |
| `smooth_px` | 2 px | Gaussian smoothing of the maps |
| `emissivity` | 0.917 | the painted foil's emissivity (integrating sphere) |
| `h_gap_w_m2k` | 5.22 W/m²/K | the gas gap's heat-transfer coefficient below the foil (CFD) |

The foil's own facts (12.7 µm of annealed C11000 copper, its density, specific
heat and conductivity against temperature) are in the instrument registry's
rig entry.

### `sudden_fall`: a sudden fall (test)

A bonded column cannot fall 1 K/s with the heater on; loose foil does it in
seconds. The test removes foil whose temperature fell more than `fall_k`
within `window_s` while the heater was on, after a three-frame running median
so one bad frame cannot trigger it. Only falls complete by the end of the
judged record count.

| Setting | Default | Meaning |
|---|---|---|
| `fall_k` | 5 K | remove foil that fell more than this |
| `window_s` | 5 s | the time the fall happens in |
| `start_s` | 30 s | falls before this are not looked at |

### `ring_deviation`: colder or hotter than its ring (test)

On the mean picture of the last `end_window_s` of the record, each pixel is
compared with the other foil at the same distance from the centre, in rings
`ring_mm` wide. Comparing at the same radius takes out the cavity's pattern
(the centre runs colder than the rim). The ring's reference is the median of
the foil the earlier tests kept, away from the interior's edge. It is taken
once, then again with foil more than `above_k` over the first value set aside,
so lit foil never sets it.

Foil more than `below_k` under its ring **falls behind**: a gap opening under
a coupon that is still heating slows the foil without it ever falling. Foil
more than `above_k` over its ring is **lit** by the heater. By default the hot
side is used only when the heater-off step was not read (`hot_side =
"unless_heater_off_read"`). The heater-off step finds lit foil itself when it
can.

| Setting | Default | Meaning |
|---|---|---|
| `below_k` | 10 K | remove foil this far below its ring |
| `above_k` | 10 K | remove foil this far above its ring (when the hot side applies) |
| `hot_side` | `unless_heater_off_read` | or `always`, `never` |
| `ring_mm` | 4 mm | width of each ring |
| `min_pixels` | 20 | a ring with fewer pixels sets no reference |
| `end_window_s` | 10 s | last seconds of the record averaged |
| `reference_edge_mm` | 3 mm | foil this near the interior's edge sets no reference |

### `margin`: a margin (finishing)

Removes everything within `guard_mm` of foil a test removed, and within
`guard_mm` of the interior's edge.

| Setting | Default | Meaning |
|---|---|---|
| `guard_mm` | 3 mm | width of the margin |

### `drop_small_pieces`: small pieces (finishing)

Drops pieces of the region too small to trust.

| Setting | Default | Meaning |
|---|---|---|
| `min_area_mm2` | 100 mm² | smaller pieces are dropped |

## When the region is judged

A bond that fails never re-forms, so the foil still bonded at the end of the
record was bonded throughout. The region is judged at heater-off by default
(`judge_at = "heater_off"` in the file).

When the coupon lifts off the foil before the heater moves (70 kW/m²), judge
the region earlier for that run with `ir.filter.judge_at_s`. The research
repo used 360 s for Douglas fir and 280 s for red oak. The record then ends
there: the back-face temperature and its σ are empty after it.

## The bonded region on air runs

The research repo built its bonded regions for the nitrogen runs. On the air
runs (all the run bundles so far) its rules removed nearly all the foil: the
heater-off step finds heat lost almost everywhere. Its notes call those
regions "sheets only, not adopted". A filter that leaves no pixel gives
`REGION_EMPTY` and no temperature. The run's frames are still made over the
whole region, without the uncertainty band, so the IR tab can show its
object temperature and preview the filter while you adjust its steps. Or
keep `whole_circle`.

## Filter files

A filter is a TOML file. The package's are in
`capa_analyze/pipeline/filter_files/`. A project's own go in its `filters/`
folder; one with the name of a package filter replaces it in that project.

```toml
name = "strict_bonded"
title = "Bonded region, strict falls"
description = "The bonded region with a 3 K sudden fall."
judge_at = "heater_off"            # or a number of seconds of exposure

[[step]]
kind = "edge_trim"
edge_mm = 2.0

[[step]]
kind = "sudden_fall"
fall_k = 3.0                       # settings not given take their defaults

[[step]]
kind = "ring_deviation"

[[step]]
kind = "margin"
```

Each step has an `id`, which is its `kind` unless given. Give two steps of
the same kind different ids. `enabled = false` keeps a step in the file but
skips it.

When a run is processed, its filter's whole definition is copied into the
run's recipe (`ir.filter.definition`). The recipe a result records holds every
step and number. Editing a filter file makes the runs that use it out of
date.
