---
description: How to install CAPA Analyzer on your own PC or a lab PC, what success looks like, what to do if the install stops, and how to upgrade or uninstall.
---

# Install

CAPA Analyzer installs for you alone. It needs no administrator rights, and
it works without a network once installed. It runs on Windows, on macOS 15
or newer, and on Linux. The command line, `capa-analyze`, comes with it.

## On Windows

1. Open **PowerShell** from the Start menu. Do not choose "Run as
   administrator".
2. Paste this line and press Enter:

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/GraysonBellamy/capa-analyze/main/tools/installer/install-capa-analyze.ps1 | iex"
    ```

3. The window shows each step. It takes a few minutes. When it says **Done**,
   CAPA Analyzer is on the desktop and in the Start menu.

The line runs the
[install script](https://github.com/GraysonBellamy/capa-analyze/blob/main/tools/installer/install-capa-analyze.ps1).
It installs uv (the installer's helper) and Python 3.13 for you if they are
missing, then the newest CAPA Analyzer from
[PyPI](https://pypi.org/project/capa-analyze/), and adds the shortcuts.

## On macOS or Linux

In a terminal:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install --python 3.13 "capa-analyze[app]"
```

Then open a new terminal and type `capa-analyzer` to start the desktop
application, or `capa-analyze --help` for the command line. There is no
desktop shortcut on macOS or Linux.

## From an install folder

A lab PC without internet installs from an install folder instead: a folder
holding CAPA Analyzer and everything it needs, at fixed versions. Its name
says the version, such as `capa-analyze-0.1.0-lab-install`. Ask whoever looks
after CAPA Analyzer in your lab for it.

1. Copy the whole install folder to your computer, for example to
   Documents.
2. Open it and double-click **Install CAPA Analyzer.cmd**. Do not choose "Run
   as administrator".
3. A window shows each step. When it says **Done**, press a key to close it.

The first install needs internet access to fetch uv and Python, unless the
folder holds `uv.exe` (version 0.13.6) and Python 3.13 is already installed
for you.

## What success looks like

- On Windows, the window ends with "Done … Start CAPA Analyzer from the
  desktop shortcut or the Start menu." in green, and **CAPA Analyzer** is on
  the desktop and in the Start menu.
- The last check (`capa-analyze doctor`) lists the version and each optional
  feature. `jpegls` shows as not installed. That is expected: it is needed only
  to read IR files recorded with Atlas compression on. To add it, type
  `uv tool install --python 3.13 "capa-analyze[app,jpegls]"` in a new
  PowerShell window or terminal; from an install folder, ask for one built
  with it.
- For the [command line](command-line/index.md), open a **new** PowerShell
  window or terminal (one opened before the install does not know the command
  yet) and type `capa-analyze --help`.

Next: [your first run](using/first-run.md).

## If the install stops

The window says **STOPPED** and why, and gives the path of its log, a file in
`%LOCALAPPDATA%\capa-analyze`.

| The window says | Why | What to do |
|---|---|---|
| "This window runs with administrator rights." | PowerShell or the installer was started with "Run as administrator". | Press Enter to stop, then start it again without it. |
| "uv could not be downloaded" | No internet, and no `uv.exe` in an install folder. | Connect to the internet and run the installer again. |
| "Python 3.13 could not be installed." | No internet the first time. | Connect and run the installer again. |
| "CAPA Analyzer is open." | The program is running and holds its files. | Close it, then run the installer again. |
| "uv could not install capa-analyze." | Usually CAPA Analyzer was open, or the internet connection dropped. | Close it and run the installer again. If it stops again, see below. |
| "… is missing. Copy the whole install folder again." | Only part of the install folder was copied. | Copy the whole folder again and run the installer again. |
| "… wheel(s) are missing or damaged." | A file was damaged in the copy. | The same. |
| "running scripts is disabled on this system" | The `.ps1` script was started directly. | Paste the line above, or in an install folder double-click **Install CAPA Analyzer.cmd**. |

For anything else, send the log to whoever looks after CAPA Analyzer in the
lab, or [open an issue](https://github.com/GraysonBellamy/capa-analyze/issues)
with the log attached.

## Upgrade

- **Windows:** paste the same line again. It replaces the program with the
  newest release. Typing `uv tool upgrade capa-analyze` does the same without
  touching the shortcuts.
- **macOS or Linux:** `uv tool upgrade capa-analyze`.
- **From an install folder:** run a newer folder's **Install CAPA
  Analyzer.cmd** the same way. Running an older folder's installer is also how
  to go back to an earlier version.

Your projects, the specimen database, your settings and the shortcuts are
kept.

## Uninstall

1. Close CAPA Analyzer.
2. Open PowerShell or a terminal and type `uv tool uninstall capa-analyze`.
3. On Windows, delete the **CAPA Analyzer** shortcut from the desktop, and
   from `%APPDATA%\Microsoft\Windows\Start Menu\Programs`.
4. To remove your settings, caches and install logs as well, delete the folder
   `%LOCALAPPDATA%\capa-analyze` on Windows.

Projects and the specimen database are folders you chose. Uninstalling never
touches them. uv and Python stay, as other programs may use them.
