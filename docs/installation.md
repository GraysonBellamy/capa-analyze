---
description: How a lab member installs CAPA Analyzer on a lab PC, what success looks like, what to do if the install stops, and how to upgrade or uninstall.
---

# Install on a lab PC

CAPA Analyzer installs for you alone. It needs no administrator rights, puts
a shortcut on the desktop and in the Start menu, and works without a network
once installed. To install it from a copy of the code instead, see the
[developer guide](developer/index.md#install-from-a-checkout).

## What you need

- **The install folder.** Its name says the version, such as
  `capa-analyze-0.1.0-lab-install`. Ask whoever looks after CAPA Analyzer in
  your lab for the install folder.
- **Internet access the first time,** to fetch uv (the installer's helper) and
  Python. A PC without internet needs `uv.exe` (version 0.13.6) in the install
  folder and Python 3.13 already installed for you.

## Install

1. Copy the whole install folder to your computer, for example to
   Documents.
2. Open it and double-click **Install CAPA Analyzer.cmd**. Do not choose "Run
   as administrator".
3. A window shows each step. It takes a few minutes. When it says **Done**,
   press a key to close it.

## What success looks like

- The window ends with "Done … Start CAPA Analyzer from the desktop shortcut
  or the Start menu." in green.
- **CAPA Analyzer** is on the desktop and in the Start menu.
- The last check (`capa-analyze doctor`) lists the version and each optional
  feature. `jpegls` shows as not installed. That is expected: it is needed only
  to read IR files recorded with Atlas compression on. If you need it, ask for
  an install folder built with it.
- For the [command line](command-line/index.md), open a **new** PowerShell
  window (one opened before the install does not know the command yet) and
  type `capa-analyze --help`.

## If the install stops

The window says **STOPPED** and why, and gives the path of its log, a file in
`%LOCALAPPDATA%\capa-analyze`.

| The window says | Why | What to do |
|---|---|---|
| "… is missing. Copy the whole install folder again." | Only part of the folder was copied. | Copy the whole folder again and run the installer again. |
| "… wheel(s) are missing or damaged." | A file was damaged in the copy. | The same. |
| "This window runs with administrator rights." | The installer was started with "Run as administrator". | Press Enter to stop, then double-click **Install CAPA Analyzer.cmd** without it. |
| "uv could not be downloaded" | No internet, and the folder has no `uv.exe`. | Connect to the internet and run the installer again. |
| "Python 3.13 could not be installed." | No internet the first time. | Connect and run the installer again. |
| "CAPA Analyzer is open." | The program is running and holds its files. | Close it, then run the installer again. |
| "uv could not install capa-analyze." | Usually CAPA Analyzer was open. | Close it and run the installer again. If it stops again, see below. |
| "running scripts is disabled on this system" | The `.ps1` script was started directly. | Double-click **Install CAPA Analyzer.cmd** instead. |

For anything else, send the log to whoever looks after CAPA Analyzer in the
lab, or [open an issue](https://github.com/GraysonBellamy/capa-analyze/issues)
with the log attached.

## Upgrade

Run a newer install folder's **Install CAPA Analyzer.cmd** the same way. It
replaces the program only. Your projects, the specimen database, your settings
and the shortcuts are kept. Running an older folder's installer is also how to
go back to an earlier version.

## Uninstall

1. Close CAPA Analyzer.
2. Open PowerShell and type `uv tool uninstall capa-analyze`.
3. Delete the **CAPA Analyzer** shortcut from the desktop, and from
   `%APPDATA%\Microsoft\Windows\Start Menu\Programs`.
4. To remove your settings, caches and install logs as well, delete the folder
   `%LOCALAPPDATA%\capa-analyze`.

Projects and the specimen database are folders you chose. Uninstalling never
touches them. uv and Python stay, as other programs may use them.
