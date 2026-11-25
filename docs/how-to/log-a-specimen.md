---
description: How to log a specimen's weighings, dimensions and other steps in the lab's specimen database, in CAPA Analyzer or on the command line.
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
2. For a new specimen, choose **Register specimen…**.
3. Select the specimen in the list, choose **Log measurement…**, and pick the
   quantity, the item and the phase. Type the readings with a point for
   decimals and a space between repeat readings; the form shows what it read,
   with the unit, before anything is saved. For a quantity not in the list,
   type its name and give its unit.
4. To weigh several specimens at once, choose **Weighing session…**.
5. To fix a wrong entry, select it in the history and choose
   **Correct selected entry…**. The old entry stays, struck through, and no
   longer counts.

## On the command line

```sh
capa-analyze specimens log RO-70 mass 17.47692 --phase preparation --instrument analytical
capa-analyze specimens log RO-70 diameter 69.05 69.12 69.10 --phase preparation --instrument caliper
capa-analyze specimens show RO-70
```

`specimens show` prints the specimen's history and the dry mass and diameter
that processing will use, with the entries they came from. Registering a new
specimen and correcting an entry are done in CAPA Analyzer.

## Check a run

A run whose dry mass or diameter does not come from the database shows the
finding [`DRY_MASS_SOURCE`](../reference/qa-codes.md#dry_mass_source) or
[`DIAMETER_SOURCE`](../reference/qa-codes.md#diameter_source). Log the
measurement, then process the run again.
