---
description: From a recorded run to its results in CAPA Analyzer, step by step, for a new lab member.
---

# Your first run

This page takes one recorded run from opening it to exporting its results.
It assumes CAPA Analyzer is installed ([Install](../installation.md)).

## Get a run

The rig records each test into a folder of its own, a **run**. The lab keeps
them on its shared Google Drive, under `CAPA/data`. To practise on your own
PC, download one run's whole folder and keep its name and everything in it.
Drive sends a large folder as several zip files; unzip them all into the same
place.

You can leave out `video/visible_cam0.mkv`, the visible camera's video. It is
large and processing does not need it. The run then reports the file as
missing, and everything except the visible video works.

## 1. Open the run

Start CAPA Analyzer from its desktop shortcut. The welcome screen says what a
run and a project are, and lists the ones you opened before.

![The welcome screen](images/welcome.png)

Choose **Open run…** and pick the run's folder: the folder the rig recorded
the test into, named like `2026-01-05_120000_RO-70`. You can also drop the
folder onto the window.

Opening a run changes nothing in it. The **Review** tab shows what was
recorded: the facts on the left, the balance record in the middle, and a
banner at the top if anything about the recording is unusual. A fact named in
blue explains itself when the pointer rests on it.

![Review, with a run open and not processed yet](images/review-new.png)

## 2. Process it

The bar above the tabs says **Not processed yet**. Choose
**Process this run** (or press Ctrl+Return).

The first time, CAPA Analyzer asks where results should go. Results are kept
in a **project** folder of your own, never in the run's folder. Pick a name
and a place, on your PC or on the lab share, and choose
**Create project folder**. Next time it offers the same project.

![Where should results go?](images/results-folder.png)

Processing runs in the background. The bar at the bottom of the window shows
how far it is, with Cancel. The Mass & MLR tab says before you start about
how long the IR part will take; it is the longest part of a long run.

## 3. Read the result

Review now shows the mass loss rate and the back-face temperature under the
mass record. The **Result** box on the right gives the peak mass loss rate,
the total mass loss, the highest back-face temperature and the worst
finding.

![Review, processed](images/review-processed.png)

**Findings** on the left lists everything the checks found, worst first.
Each one is a sentence; its code links to the
[findings page](../reference/qa-codes.md), which says what it means and what
to do. On a first run you will often see two warnings: the dry mass and the
diameter come from what was typed at the rig, not from the specimen database.
[Log a specimen](../how-to/log-a-specimen.md) says how to add them.

## 4. Check the region and the exposure window

The **IR** tab shows the camera's frames. The green outline is the **region**:
the part of the foil whose temperature is used. It was found for you. To
change it, drag the outline or its handles, or move it with Alt and the arrow
keys. The Filter side tab chooses which pixels inside it count. The Cavity side
tab shows the cavity under the foil through the run — each surface's
temperature, `T_surr`, the opening's residual scan, and the fit's checks — and
shows the fit image, model, residual and fitted rings on the main IR view
([Cavity bands](../reference/cavity-bands.md)).

![The IR tab](images/ir.png)

The **Mass & MLR** tab shows the smoothed mass and the mass loss rate. The
shaded band on the mass plot is the **exposure window**, found from the
contact switch. To change it, drag its edges or type the start and end.

On the right, **Smoothing** sets how the curve is fitted. **Smoothness chosen
by** picks the smoothing weight λ: the V-curve (the default), cross-validation
on blocks, or a λ set by hand. If the smoothed mass misses bends the record
plainly has (the residual plot drifts above and below zero for minutes at a
time), try cross-validation. The readout's **Fit** line gives λ and the ED,
the fit's effective number of free parameters.

![The Mass & MLR tab](images/mass.png)

A change is not applied at once. It is listed in the bar above the tabs, with
any others made on other tabs. **Apply** processes the run once with all of
them; **Discard** drops them. If you try to quit with changes not applied,
CAPA Analyzer asks first.

## 5. Export

Choose **Export…** on Review or Mass & MLR, or File, Export (Ctrl+E). The
Export tab opens with the run chosen. Tick the tables, formats and other
items you want. The list on the right shows every file before anything is
written. Choose **Export**, then **Show in folder** to see the files.

![The Export tab](images/export.png)

The columns are described in
[Output and uncertainty fields](../reference/uncertainty-fields.md); its first
section lists the ones most people need.

## 6. More runs

With a project open, the **Runs** list on the left holds its runs, grouped by
material and test condition. **Add runs…** searches a folder for runs and
shows what adding each would do before anything is written.
**Process N runs** processes every run that needs it and then averages each
group. The **Compare** tab overlays runs and group averages and shows the
replicate statistics.

## When something goes wrong

- A banner on Review says what is unusual about the recording.
- **View, Messages** lists everything CAPA Analyzer has said this session,
  errors marked ⚠.
- **Help, Report a problem** says who to tell and what to include.
  **Help, Copy diagnostics** puts the setup details a report needs on the
  clipboard.
- Help, About names the log file, where anything unexpected is written.

The [words used](words.md) page explains run, project, result, finding and the
other words on the screen.
