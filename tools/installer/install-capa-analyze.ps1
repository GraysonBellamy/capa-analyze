<#
.SYNOPSIS
    Install CAPA Analyzer for the current user, from a locked set of wheels.

.DESCRIPTION
    No administrator rights are needed and nothing is written outside the
    user's own folders. The script:

      1. checks every wheel against SHA256SUMS.txt;
      2. installs uv for this user if it is missing (pinned version);
      3. installs Python for this user through uv if it is missing;
      4. installs capa-analyze[app] from the wheels folder only (no index);
      5. puts a "CAPA Analyzer" shortcut on the desktop;
      6. runs "capa-analyze doctor" and writes a log.

    Running it again with another wheels folder replaces the install: that is
    also how to roll back to the previous version.

    Run it from a PowerShell window opened as yourself:

        powershell -ExecutionPolicy Bypass -File .\install-capa-analyze.ps1

.PARAMETER Wheelhouse
    Folder with wheels\, SHA256SUMS.txt and constraints.txt. Defaults to the
    folder this script is in.

.PARAMETER Python
    Python version to use. Default 3.13.

.PARAMETER UvVersion
    uv version to install when uv is missing.
#>
[CmdletBinding()]
param(
    [string]$Wheelhouse = $PSScriptRoot,
    [string]$Python = "3.13",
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

try {
    Step "Checking who is installing"
    $principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        Write-Host "This window runs with administrator rights. The install is per user and does not need them;" -ForegroundColor Yellow
        Write-Host "close this window and run the script from a normal one." -ForegroundColor Yellow
    }
    Write-Host "User: $env:USERNAME on $env:COMPUTERNAME"
    Write-Host "Windows: $([Environment]::OSVersion.VersionString)"

    Step "Checking the wheels"
    $wheels = Join-Path $Wheelhouse "wheels"
    $sums = Join-Path $Wheelhouse "SHA256SUMS.txt"
    $constraints = Join-Path $Wheelhouse "constraints.txt"
    foreach ($path in @($wheels, $sums, $constraints)) {
        if (-not (Test-Path -LiteralPath $path)) { Fail "$path is missing. Copy the whole lab-install folder." }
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
    if ($bad -gt 0) { Fail "$bad wheel(s) are missing or damaged. Copy the folder again." }
    Write-Host "$listed wheels match SHA256SUMS.txt"

    Step "Finding or installing uv"
    $userBin = Join-Path $HOME ".local\bin"
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        $uvExe = $uv.Source
    } elseif (Test-Path -LiteralPath (Join-Path $userBin "uv.exe")) {
        $uvExe = Join-Path $userBin "uv.exe"
    } elseif (Test-Path -LiteralPath (Join-Path $Wheelhouse "uv.exe")) {
        New-Item -ItemType Directory -Force -Path $userBin | Out-Null
        Copy-Item -LiteralPath (Join-Path $Wheelhouse "uv.exe") -Destination $userBin
        $uvExe = Join-Path $userBin "uv.exe"
    } else {
        Write-Host "Downloading uv $UvVersion (per user)"
        $env:UV_INSTALL_DIR = $userBin
        Invoke-RestMethod "https://astral.sh/uv/$UvVersion/install.ps1" | Invoke-Expression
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
        if ($LASTEXITCODE -ne 0) { Fail "Python $Python could not be installed. This step needs internet access." }
    }
    & $uvExe python find $Python

    Step "Installing capa-analyze[app] from the wheels folder"
    $t0 = Get-Date
    # --reinstall: every package is laid down fresh from the wheels folder, so a
    # package that shares files with one being removed (pyside6 and
    # pyside6-essentials do) cannot leave the install broken.
    & $uvExe tool install --force --reinstall --python $Python --no-index --find-links $wheels `
        --constraints $constraints "capa-analyze[app]"
    if ($LASTEXITCODE -ne 0) { Fail "uv could not install capa-analyze." }
    Write-Host ("Install took {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds)
    & $uvExe tool update-shell | Out-Null

    $binDir = (& $uvExe tool dir --bin).Trim()
    $cli = Join-Path $binDir "capa-analyze.exe"
    $gui = Join-Path $binDir "capa-analyzer.exe"
    foreach ($exe in @($cli, $gui)) {
        if (-not (Test-Path -LiteralPath $exe)) { Fail "$exe was not created." }
    }

    Step "Creating the desktop shortcut"
    $desktop = [Environment]::GetFolderPath("Desktop")
    $link = Join-Path $desktop "CAPA Analyzer.lnk"
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($link)
    $shortcut.TargetPath = $gui
    $shortcut.WorkingDirectory = $HOME
    $shortcut.Description = "CAPA Analyzer: review CAPA run bundles"
    $shortcut.IconLocation = "$gui,0"
    $shortcut.Save()
    Write-Host "Shortcut: $link"

    Step "Checking the install"
    $t0 = Get-Date
    & $cli doctor
    if ($LASTEXITCODE -ne 0) { Fail "capa-analyze doctor failed." }
    Write-Host ("doctor took {0:N1} s (command-line start-up time)" -f ((Get-Date) - $t0).TotalSeconds)

    Write-Host ""
    Write-Host ("Done in {0:N0} s. Start CAPA Analyzer from the desktop shortcut." -f ((Get-Date) - $started).TotalSeconds) -ForegroundColor Green
    Write-Host "The log is at $log"
} catch {
    Fail $_.Exception.Message
}
Stop-Transcript | Out-Null
