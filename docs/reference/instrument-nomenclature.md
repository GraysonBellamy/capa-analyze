---
description: Standardized names for every physical part, cavity surface, edge, and optical component of the UMD CAPA instrument, with 1:1 cross-section drawings and legacy code-key mappings.
---

# Instrument nomenclature

This page defines the canonical names for the physical parts, cavity surfaces,
edges, and optical components of the UMD CAPA rig. Use these names in
documentation, run notes, reviews, and UI labels so every reference points to
one unambiguous feature.

## Naming rules

1. **Every physical solid gets one unique noun.**
   - **Sample cup** (thin-walled stainless steel cup, 25.0 mm internal depth)
     is never called "the holder."
   - **Pedestal** (black-painted machined base with an upper counterbore/socket
     that receives the sample cup) replaces "holder" in prose.
   - **Anchor ring** (removable copper clamping ring under a coupon's foil),
     **Upper insulation ring**, and **Lower insulation ring** (disposable
     Kaowool rings) are never shortened to bare "ring."
2. **Every surface or edge is `[Part] + [Feature]`.** Avoid bare "bore,"
   "wall," "underside," "opening," or "edge."
3. **Retire "aperture" in prose.** Use **Insulation bore top edge** at the top
   of the insulation bore (`r0`) and **Cavity exit** at the open bottom mouth
   of the water-cooled tube (whose legacy band-table key is `aperture`).

Existing machine keys in `rig.toml`, band tables (`holderbore_*`, `bore_*`,
`aperture`), and specimen workbooks (`specimen_holder`) remain unchanged for
backwards compatibility and are mapped in the tables below.

## Drawings

![Full 1:1 cavity cross-section with 3x wall detail](assets/capa-cross-section.svg)

![Full 1:1 optical path and IR camera concentric-ring view](assets/capa-optical-path.svg)

Vertical depth `z` is measured downward from the **cup top plane** (`z = 0.0 mm`,
where the top face of the sample sits flush). Pixel radii are for the UMD CAPA
setup (`camera_distance_mm = 393.4` to the 12 mm reference face, `405.4 mm` to
`z = 0`, `IFOV = 1.2486 mrad/px`).

## Solid parts

| Standard name | Description & calipered dimensions | Depth `z` (mm) | Code / registry keys | Retire in prose |
|---|---|---|---|---|
| **Sample** *(Coupon / Copper slug)* | Test coupon (~Ø 70 mm × ~7 mm wood/gypsum) or 12.0 mm copper calibration slug | `0.0 → t_sample` | specimen thickness; `pyrolysis_test` / `emissivity_slug` | specimen, disc |
| **Upper insulation ring** | Kaowool radial ring surrounding the coupon or copper slug inside the upper cup (~Ø 70 ID × 82 OD mm) | `0.0 → t_sample` | specimen DB: `insulation` (with lower ring) | side insulation, bare "insulation" |
| **Back layer** | Resbond 904 adhesive + 12.7 µm C11000 copper foil (`0.25 mm` total, coupon runs only); painted black underneath | `t_sample → t_sample + 0.25` | `image_scale.back_layer_mm` | foil layer |
| **Anchor ring** | Removable copper ring clamping the folded foil rim on coupon runs (Ø 64.6 ID × 74.9 OD × 0.66 mm, 6.39 g) | `z_face → z_face + 0.66` | `anchor_bore_mm`, `anchor_od_mm`, `anchor_thickness_mm` | copper ring, retainer ring, bare "ring" |
| **Retainer plates (×2)** | Two small mechanical plates holding the copper calibration slug / thermocouple slot (slug runs only) | At slug face (`z = 12.0`) | `SLUG-R1-RESULTS.md` | retainers (distinct from Anchor ring) |
| **Lower insulation ring** | Disposable Kaowool PM or M Board ring below the anchor ring or slug (nominal Ø 65.0 ID [fitted 64.7–66.0] × 82.0 OD mm) | `z_face [+ 0.66] → 25.0` | `ring_bore_nominal_mm`, `RING_OUTER_RADIUS` | lower ring, bare "ring", bare "insulation" |
| **Sample cup** | Stainless steel cup (25.0 mm internal depth, ~82 mm ID, 1.245 mm top flange, 0.889 mm floor) seated in the pedestal socket | `0.0 → 25.889` | `cup_depth_mm`, `cup_floor_thickness_mm`; specimen DB: `specimen_holder` | specimen holder, bare "cup" |
| **Pedestal** | Black-painted machined base (Ø 87.2 mm OD) with an upper counterbore/socket receiving the sample cup (ledge at `z = 25.889`) and a narrower lower bore (`Ø 71.8 × 14.75 mm`) | `~1.25 → 40.639` (bore `25.889 → 40.639`) | `holder_bore_mm`, `holder_bore_depth_mm`, `holder_od_mm` | holder, sample holder |
| **Support rods (×3)** | Three vertical stainless steel rods screwed into the pedestal underside at 120° spacing, transferring load to the balance | `≥ 40.639` | `camera_view.rod_sectors_deg` | legs, standoffs |
| **Water-cooled tube** *(short: Cooled tube)* | Fixed water-cooled cylindrical jacket (Ø 90.0 mm ID; top rim `~1.75 mm` below cup top) extending `44.0 mm` below the pedestal underside | `~1.75 → 84.639` | `tube_bore_mm`, `tube_length_mm` | main cylinder, bare "tube" |

## Cavity surfaces & boundaries

| Standard name | Geometry & depth `z` (mm) | IR camera view & radius | Painted-face view factor | Code / band-table keys | Retire in prose |
|---|---|---|---|---|---|
| **Painted face** *(or Back face)* | Downward-facing black-painted surface (`z = 7.25` typical coupon; `12.0` slug) | Face-on; `r < 65.1 px` (coupon) / `< 66.9 px` (slug) | Receiver | `image_model: face`; `ceiling_0..2` | foil, disc, ceiling |
| **Anchor underside** | Exposed copper strip inside the insulation bore (`Ø 64.6 → ~65.0 mm`, `z = 7.91`, coupon only) | Face-on; `65.1 → 66.1 px` | `0.000` | `image_model: anchor` | anchor band |
| **Insulation bore wall** | Vertical cylindrical inner wall of the lower insulation ring (`Ø ~65.0` fitted, `z = 7.91/12.0 → 25.0`) | Grazing `~85°`; `66.1/66.9 → 69.1 px` | `0.382` (DF-72) / `0.139` (slug spot) | `bore_0..19`, `image_model: bore`, `wall_one_level_k` | bare "bore", bare "wall", "bore wall", `Tube ext. wall` |
| **Insulation underside** | Exposed horizontal bottom of the lower insulation ring (`Ø ~65.0 → 71.9 mm`, `z = 25.0`) | Face-on; `69.1 → 75.7 px` | `0.000` | `ringunder_0..1`, `ring_underside_inner/outer_k` | ring underside, bare "underside", `Step 1 ring` |
| **Cup floor cutout** | Vertical inner lip of the hole in the cup floor (`Ø 71.9 mm`, `z = 25.0 → 25.889`) | Grazing; `~75.7 → 75.9 px` (grouped with pedestal bore in image model) | `~0.00` | `cup_floor_bore_mm`, `cupfloor_edge` | cup floor opening, cup floor bore |
| **Pedestal bore wall** | Vertical black-painted lower bore of the pedestal (`Ø 71.8 mm`, `z = 25.889 → 40.639`) | Grazing `~85°`; `75.7 → 79.5 px` | `0.173` (DF-72) / `0.250` (slug spot) | `holderbore_0..5`, `holder_bore_top/bottom_k` | holder bore, `Secondary ext. wall` |
| **Pedestal underside** | Flat bottom annular face of the pedestal (`Ø 71.8 → 87.2 mm`, `z = 40.639`) | Face-on; `79.5 → 95.6 px` (clean only in mirror side sectors) | `0.000` | `holderunder_0..2`, `holder_underside_inner/outer_k` | holder underside, `Step 2 ring` |
| **Pedestal–tube clearance gap** | `1.4 mm` radial air gap isolating the pedestal (`Ø 87.2`) from the cooled tube (`Ø 90.0`) | Inside `beyond` (`r > 95.6 px`) | Grouped with cooled tube | `gap_mouth`, `image_model: beyond` | gap mouth, air gap |
| **Cooled tube wall** | Inner wall of the water-cooled tube below the pedestal (`Ø 90.0 mm`, `z = 40.639 → 84.639`) | Outside pedestal edge (`r > 95.6 px`) | `0.213` (DF-72) / `0.334` (slug spot) | `cooledwall_0..5`, `T_wall_nominal` | `Main cyl. wall`, bare "inner wall" |
| **Cavity exit** *(or Tube open end)* | Open circular mouth at the bottom of the cooled tube (`Ø 90.0 mm`, `z = 84.639`) | Camera views upward through this mouth | `0.232` (DF-72) / `0.278` (slug spot) | `aperture` (legacy band key), `t_open_k` | aperture (in prose), bottom opening |

## Key edges & corners

| Standard name | Physical location | Expected IR radius | Role |
|---|---|---|---|
| **Anchor inner edge** | Lower inner corner of copper anchor ring (`Ø 64.6 mm`, `z = z_face + 0.66`, coupon only) | `65.08 px` (7 mm coupon) | Held fixed in image fit (`r_anchor`); painted face ends here |
| **Insulation bore top edge** | Upper rim of the lower insulation bore (`Ø ~65.0 mm` nominal, fitted per run) | `~66.1 px` (coupon) / `~66.9 px` (slug) | Fitted per run as `r0`; replaces "opening" and "aperture" |
| **Insulation bore bottom edge** | Lower corner where insulation bore wall meets insulation underside (`z = 25.0 mm`) | `~69.1 px` | Outer boundary of `bore` in IR image |
| **Pedestal inner corner** | Rounded `~0.3 mm` corner between pedestal bore wall and pedestal underside (`R = 36.2 mm` visible, `z = 40.639`) | `79.50 px` | Boundary between `holderbore` and `holderunder` |
| **Pedestal outer edge** | Top of the `~0.5 mm` outer chamfer on the pedestal bottom (`Ø 87.2 mm`, `z = 40.139`) | `95.60 px` | Per-run image-scale reference and alignment gate |

## Optics & heating

- **Cone heater:** Radiative heater slid over the cup top plane (`z < 0`) during exposure; gas purge flows across the top surface.
- **Fold mirror:** Gold first-surface mirror below the cooled tube (`~210 mm` below tube rim, tilted `~38°` from horizontal facing up-left), redirecting the vertical upward sightline toward the camera on the left. Clean unclipped mirror sectors for the pedestal underside are `145°–210°` and `335°–20°` (`side_sectors_deg`).
- **IR camera (FLIR E40):** Positioned on the left looking right and `~17°` downward at the fold mirror (`393.4 mm` total optical path to the 12 mm reference face, `405.4 mm` to `z = 0`, `IFOV = 1.2486 mrad/px`, `~1.2°` optical slant shifting deeper circles downward by `0.0456 px/mm` along image `y`).

## Quick disambiguation guide

| Instead of saying… | Say… |
|---|---|
| bare `bore` / `bore wall` | **Insulation bore wall**, **Cup floor cutout**, **Pedestal bore wall**, or **Cooled tube wall** |
| `holder` / `sample holder` | **Sample cup** (stainless cup) or **Pedestal** (black counterbored base) |
| bare `ring` | **Upper insulation ring**, **Anchor ring** (copper), or **Lower insulation ring** |
| `aperture` / `opening` | **Insulation bore top edge** (at `r0`) or **Cavity exit** (at `z = 84.64 mm`) |
| bare `wall` | **Insulation bore wall**, **Pedestal bore wall**, or **Cooled tube wall** |
| bare `underside` / `edge` | Always prefix with **Anchor**, **Insulation**, **Cup floor**, or **Pedestal** |
