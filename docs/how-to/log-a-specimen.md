---
description: How to log a specimen's weighings, dimensions and other steps, and its foil's, in the lab's specimen database, in CAPA Analyzer or on the command line.
---

# Log a specimen

The lab's specimen database holds what happened to each specimen, one entry at
a time. Processing takes each run's dry mass and diameter from it, so log a
specimen's weighings and dimensions before its test, or soon after.

## What to log, and when

| When | What | Quantity and item | Phase |
|---|---|---|---|
| When it arrives | Register the specimen. | | |
| After drying | Weigh the bare wood: this gives the dry mass. | mass, `wood` | preparation |
| After drying | Measure the diameter and thickness with a caliper. | diameter or thickness, `wood` | preparation |
| When it is glued | Log the mounting, with the number written on its foil. | | |
| Before the test | Weigh what goes on the rig. | mass, `mounted`, `insulation`, `specimen_holder`, `assembly` | before test |
| After the test | Weigh what is left. | mass, `mounted`, `residue`, … | after test |

The **dry mass** is the lowest bare-wood mass logged in preparation. The
**diameter** and **thickness** are the latest bare-wood measurement made
before the test. Several readings of one measurement go in one entry; their
mean counts. [Specimen database](../reference/specimen-database.md#entries)
lists every item and kind of entry.

## In CAPA Analyzer

1. Open the **Specimens** tab. If it shows no database, choose
   **Open database…** and pick the lab's folder. It then stays your default.
2. For a new specimen, choose **Register specimens…**. To register several
   alike, such as a batch of foils, give the first number and **How many**.
3. Select the specimen in the list, choose **Log measurement…**, and pick the
   quantity (mass, diameter, thickness or moisture content), the item and the
   phase. Type the readings with a point for
   decimals and a space between repeat readings; the form shows what it read,
   with the unit, before anything is saved. A diameter or thickness can be
   typed in mm or in inches: choose the one beside **Unit**. Inches are saved
   as millimetres (25.4 mm to the inch), and the form remembers your choice.
   **Instrument** lists the balances for a mass, and the caliper and micrometer
   for a diameter or thickness. For
   a quantity not in the list, type its name and give its unit.
4. To log for several specimens at once, select them in the list (Ctrl-click or
   Shift-click; Ctrl+A takes all that the filter shows) and choose the same
   button. **Log measurement…** gives one row of readings per specimen; a blank
   row is skipped. **Log conditioning…** logs the same step for each, and
   **Log mounting…** takes a foil for each.
5. To fix a wrong entry, select it in the history and choose
   **Correct selected entry…**. A measurement, a conditioning or oxidation
   step and a mounting are corrected in their own form. The old entry stays,
   struck through, and no longer counts. For another kind of entry, add a note
   saying what is wrong.

## Check the measurements on a chart

Under the history, the chart plots the selected specimen's measurements
against the date they were made. Use it to see whether a specimen has dried to
a steady mass, or to find a weighing that does not fit the ones around it.

- **Chart** chooses what to plot: the mass of the wood, its diameter, the mass
  of the foil, and so on. Your choice stays as you move from one specimen to
  the next.
- Each point is one entry, at the mean of its readings. An entry of several
  readings, such as three caliper readings, also shows each reading as a small
  ring. Dashed lines mark conditioning and oxidation steps.
- Hover over a point to see its readings, phase, instrument and note. Click it
  to select its entry in the history, then choose **Correct selected entry…**
  if it is wrong. Selecting an entry in the history rings its point.
- Corrected (struck-through) entries are not plotted. An entry with no date
  cannot be placed on the chart; the line under the chart counts them.
- Drag the bar between the history and the chart to give either more room, or
  drag it to the bottom to hide the chart.

## Foils

Each foil has its own record, under the number written on it: foil 12 is
`CU-12`. A foil is used once.

| When | What |
|---|---|
| When foils are cut | Register them: material **Copper foil**, the first number, and how many. |
| Before oxidation, if wanted | Weigh them: mass, item `foil`. |
| After oxidation | Select them, choose **Log oxidation…**, and weigh them again. |
| When a specimen is glued | Select the specimen, choose **Log mounting…**, and type the foil's number. |

- Registering fills in the form, the stock and its thickness, and the template
  diameter from the database's defaults for the material (see
  [Folder](../reference/specimen-database.md#folder)), so a foil needs no
  caliper reading. A foil that is measured takes the measurement instead.
- **Log oxidation…** starts with the temperature, time, atmosphere and furnace
  of the last oxidation logged.
- The foil's mass that counts is its latest before gluing: after oxidation,
  when it was weighed both times.
- The list shows a foil's mass, and in **Glued to** the specimen on it; a
  specimen's row shows its foil. Selecting a specimen shows its foil's mass,
  size and oxidation above the history.
- **Log mounting…** takes `12` or `CU-12`. It refuses a foil that is not
  registered or is already glued to another specimen. To change a specimen's
  foil, correct its mounting.

## On the command line

```sh
capa-analyze specimens log RO-70 mass 17.47692 --phase preparation --instrument analytical
capa-analyze specimens log RO-70 diameter 69.05 69.12 69.10 --phase preparation --instrument caliper
capa-analyze specimens log CU-12 mass 0.51234 --phase preparation --instrument analytical
capa-analyze specimens show RO-70
```

A measurement of a foil is of item `foil` unless `--item` says otherwise.

`--instrument` takes `analytical` for the semi-micro balance (0.01 mg) and
`high_capacity` for the precision balance (10 mg); see
[balances](../reference/specimen-database.md#balances).

For a caliper that reads inches, add `--unit in`; the entry is stored in mm.

`specimens show` prints the specimen's history and the dry mass and diameter
that processing will use, with the entries they came from, and its foil.
Registering specimens and foils, oxidation, mounting and correcting an entry
are done in CAPA Analyzer.

## Check a run

A run whose dry mass or diameter does not come from the database shows the
finding [`DRY_MASS_SOURCE`](../reference/qa-codes.md#dry_mass_source) or
[`DIAMETER_SOURCE`](../reference/qa-codes.md#diameter_source). Log the
measurement, then process the run again.
