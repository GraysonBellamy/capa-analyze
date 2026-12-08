<#
.SYNOPSIS
    Install CAPA Analyzer for the current user, from an install folder of
    locked wheels or from PyPI.

.DESCRIPTION
    No administrator rights are needed and nothing is written outside the
    user's own folders. The script:

      1. in an install folder, checks every wheel against SHA256SUMS.txt;
      2. installs uv for this user if it is missing (pinned version);
      3. installs Python for this user through uv if it is missing;
      4. installs capa-analyze with the "app" extras: in an install folder
         from its wheels only (no index), with the extras named in
         extras.txt; run on its own, the newest release from PyPI;
      5. puts a "CAPA Analyzer" shortcut on the desktop and in the Start menu;
      6. runs "capa-analyze doctor" and writes a log.

    Running it again replaces the program: from PyPI that is how to upgrade,
    and with an older install folder how to go back to an earlier version.
    Projects, the specimen database and settings are not touched.

    In an install folder, start it with "Install CAPA Analyzer.cmd". On its
    own, from a PowerShell window opened as yourself:

        powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/GraysonBellamy/capa-analyze/main/tools/installer/install-capa-analyze.ps1 | iex"

    CAPA_ANALYZE_INSTALL_FROM, if set, names a wheel (as a file:// or https://
    URL) to install instead of the release on PyPI.

.PARAMETER Wheelhouse
    Folder with wheels\, SHA256SUMS.txt and constraints.txt. Defaults to the
    folder this script is in. When it holds none of them, the install is from
    PyPI.

.PARAMETER UvVersion
    uv version to install when uv is missing.
#>
[CmdletBinding()]
param(
    [string]$Wheelhouse = "",
    [string]$UvVersion = "0.13.6"
)

$ErrorActionPreference = "Stop"
$started = Get-Date
$logDir = Join-Path $env:LOCALAPPDATA "capa-analyze"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir ("install-{0:yyyyMMdd-HHmmss}.log" -f $started)
Start-Transcript -Path $log | Out-Null

function Step([string]$text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Fail([string]$text) {
    Write-Host ""
    Write-Host "STOPPED: $text" -ForegroundColor Red
    Write-Host "The log is at $log"
    Stop-Transcript | Out-Null
    exit 1
}

# An install folder holds these. Without any of them (the script downloaded or
# piped on its own) the install is from PyPI. With only some of them the
# folder was not copied whole, and the wheel check below says so.
# The folder this script is in, or nothing when it was piped in rather than
# run from a file.
if (-not $Wheelhouse) {
    $Wheelhouse = $PSScriptRoot
    if (-not $Wheelhouse -and $MyInvocation.MyCommand.Path) {
        $Wheelhouse = Split-Path -Parent $MyInvocation.MyCommand.Path
    }
}
$fromFolder = $false
if ($Wheelhouse) {
    foreach ($name in @("wheels", "SHA256SUMS.txt", "constraints.txt")) {
        if (Test-Path -LiteralPath (Join-Path $Wheelhouse $name)) { $fromFolder = $true }
    }
}

# The wheels are built for one Python version; the build writes it here.
function Read-FolderValue([string]$name, [string]$default) {
    if (-not $fromFolder) { return $default }
    $path = Join-Path $Wheelhouse $name
    if (Test-Path -LiteralPath $path) {
        $value = Get-Content -LiteralPath $path -TotalCount 1
        if ($value -and $value.Trim()) { return $value.Trim() }
    }
    return $default
}

try {
    $Python = Read-FolderValue "python-version.txt" "3.13"
    $extras = Read-FolderValue "extras.txt" "app"

    Step "Checking who is installing"
    $principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        Write-Host "This window runs with administrator rights. The install is for one person and does not need them." -ForegroundColor Yellow
        Write-Host "If an administrator account opened it, CAPA Analyzer would be installed for that account, not for you." -ForegroundColor Yellow
        $answer = Read-Host "Type yes to install for $env:USERNAME anyway, or press Enter to stop"
        if ($answer -ne "yes") {
            Fail "Stopped at your request. Double-click Install CAPA Analyzer.cmd without choosing Run as administrator."
        }
    }
    Write-Host "User: $env:USERNAME on $env:COMPUTERNAME"
    Write-Host "Windows: $([Environment]::OSVersion.VersionString)"
    if ($fromFolder) { Write-Host "Install folder: $Wheelhouse" }
    elseif ($Wheelhouse) { Write-Host "No install folder at $Wheelhouse; installing from the internet." }
    else { Write-Host "Installing from the internet." }

    if ($fromFolder) {
        Step "Checking the wheels"
        $wheels = Join-Path $Wheelhouse "wheels"
        $sums = Join-Path $Wheelhouse "SHA256SUMS.txt"
        $constraints = Join-Path $Wheelhouse "constraints.txt"
        foreach ($path in @($wheels, $sums, $constraints)) {
            if (-not (Test-Path -LiteralPath $path)) { Fail "$path is missing. Copy the whole install folder again." }
        }
        $bad = 0
        $listed = 0
        foreach ($line in Get-Content -LiteralPath $sums) {
            if (-not $line.Trim()) { continue }
            $expected, $name = $line -split "\s+", 2
            $name = $name.TrimStart("*")
            $file = Join-Path $wheels $name
            $listed++
            if (-not (Test-Path -LiteralPath $file)) { Write-Host "missing: $name"; $bad++; continue }
            $actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLower()
            if ($actual -ne $expected.ToLower()) { Write-Host "hash differs: $name"; $bad++ }
        }
        if ($bad -gt 0) { Fail "$bad wheel(s) are missing or damaged. Copy the whole install folder again." }
        Write-Host "$listed wheels match SHA256SUMS.txt"
    }

    Step "Finding or installing uv"
    $userBin = Join-Path $HOME ".local\bin"
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        $uvExe = $uv.Source
    } elseif (Test-Path -LiteralPath (Join-Path $userBin "uv.exe")) {
        $uvExe = Join-Path $userBin "uv.exe"
    } elseif ($fromFolder -and (Test-Path -LiteralPath (Join-Path $Wheelhouse "uv.exe"))) {
        New-Item -ItemType Directory -Force -Path $userBin | Out-Null
        Copy-Item -LiteralPath (Join-Path $Wheelhouse "uv.exe") -Destination $userBin
        $uvExe = Join-Path $userBin "uv.exe"
    } else {
        Write-Host "Downloading uv $UvVersion (per user)"
        $env:UV_INSTALL_DIR = $userBin
        try {
            Invoke-RestMethod "https://astral.sh/uv/$UvVersion/install.ps1" | Invoke-Expression
        } catch {
            $remedy = "Connect to the internet and run the installer again"
            if ($fromFolder) { $remedy += ", or put uv.exe (version $UvVersion) in the install folder" }
            Fail "uv could not be downloaded ($($_.Exception.Message)). This step needs internet access. $remedy."
        }
        $uvExe = Join-Path $userBin "uv.exe"
    }
    if (-not (Test-Path -LiteralPath $uvExe)) { Fail "uv could not be installed." }
    & $uvExe --version

    Step "Finding or installing Python $Python (per user)"
    # "uv python find" writes to stderr when there is no such Python. With
    # ErrorActionPreference "Stop", Windows PowerShell 5.1 turns a redirected
    # stderr line into an error that ends the script, so the probe runs under
    # "Continue" and only its exit code counts. A direct "uv python install"
    # would not do: it ignores a Python installed another way and needs
    # internet, which an offline PC with Python 3.13 already set up lacks.
    $ErrorActionPreference = "Continue"
    & $uvExe python find $Python 2>$null | Out-Null
    $found = $LASTEXITCODE -eq 0
    $ErrorActionPreference = "Stop"
    if (-not $found) {
        & $uvExe python install $Python
        if ($LASTEXITCODE -ne 0) {
            Fail "Python $Python could not be installed. This step needs internet access the first time. Connect and run the installer again."
        }
    }
    & $uvExe python find $Python

    if ($fromFolder) {
        Step "Installing capa-analyze[$extras] from the wheels folder"
    } elseif ($env:CAPA_ANALYZE_INSTALL_FROM) {
        Step "Installing capa-analyze[$extras] from $env:CAPA_ANALYZE_INSTALL_FROM"
    } else {
        Step "Installing capa-analyze[$extras] from PyPI"
    }
    # A running CAPA Analyzer holds its files open, and the install would then
    # stop half way with an "access denied" message.
    $running = Get-Process -Name "capa-analyzer", "capa-analyze" -ErrorAction SilentlyContinue
    if ($running) { Fail "CAPA Analyzer is open. Close it (and any capa-analyze command), then run the installer again." }
    # --reinstall: every package is laid down fresh, so a package that shares
    # files with one being removed (pyside6 and pyside6-essentials do) cannot
    # leave the install broken. From PyPI it also fetches the newest release.
    if ($fromFolder) {
        & $uvExe tool install --force --reinstall --python $Python --no-index --find-links $wheels `
            --constraints $constraints "capa-analyze[$extras]"
    } elseif ($env:CAPA_ANALYZE_INSTALL_FROM) {
        & $uvExe tool install --force --reinstall --python $Python "capa-analyze[$extras] @ $env:CAPA_ANALYZE_INSTALL_FROM"
    } else {
        & $uvExe tool install --force --reinstall --python $Python "capa-analyze[$extras]"
    }
    if ($LASTEXITCODE -ne 0) {
        $remedy = "If CAPA Analyzer was open, close it and run the installer again"
        if (-not $fromFolder) { $remedy += "; check the internet connection" }
        Fail "uv could not install capa-analyze. $remedy; otherwise send the log to whoever looks after CAPA Analyzer."
    }
    & $uvExe tool update-shell | Out-Null

    # --color never: the path is read back, and FORCE_COLOR would colour it.
    $binDir = (& $uvExe tool dir --bin --color never).Trim()
    $cli = Join-Path $binDir "capa-analyze.exe"
    $gui = Join-Path $binDir "capa-analyzer.exe"
    foreach ($exe in @($cli, $gui)) {
        if (-not (Test-Path -LiteralPath $exe)) { Fail "$exe was not created." }
    }

    Step "Creating the shortcuts"
    $shell = New-Object -ComObject WScript.Shell
    foreach ($folder in @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs"))) {
        $link = Join-Path $folder "CAPA Analyzer.lnk"
        $shortcut = $shell.CreateShortcut($link)
        $shortcut.TargetPath = $gui
        $shortcut.WorkingDirectory = $HOME
        $shortcut.Description = "CAPA Analyzer: review CAPA run bundles"
        $shortcut.IconLocation = "$gui,0"
        $shortcut.Save()
        Write-Host "Shortcut: $link"
    }

    Step "Checking the install"
    & $cli doctor
    if ($LASTEXITCODE -ne 0) { Fail "capa-analyze doctor failed." }
    if ($extras -notmatch "jpegls") {
        Write-Host ""
        Write-Host "doctor lists jpegls as not installed. That is expected: it is needed only to read IR files"
        if ($fromFolder) {
            Write-Host "recorded with Atlas compression on. If you need it, ask whoever looks after CAPA Analyzer"
            Write-Host "for an install folder built with it."
        } else {
            Write-Host "recorded with Atlas compression on. If you need it, type in a new PowerShell window:"
            Write-Host "    uv tool install --python $Python `"capa-analyze[$extras,jpegls]`""
        }
    }

    Write-Host ""
    Write-Host ("Done in {0:N0} s. Start CAPA Analyzer from the desktop shortcut or the Start menu." -f ((Get-Date) - $started).TotalSeconds) -ForegroundColor Green
    Write-Host "For the command line, open a new PowerShell window and type: capa-analyze --help"
    Write-Host "The log is at $log"
} catch {
    Fail "The install stopped unexpectedly: $($_.Exception.Message)"
}
Stop-Transcript | Out-Null
