# Build the installer: installer\build.ps1 [-Version 0.2.0]. Build-time tools only (the installed app needs none
# of them): Node + npm (UI build), Inno Setup 6 (ISCC.exe), uv and MSVC (once, for the meshoptimizer wheel).
param([string]$Version = "0.2.0")
$ErrorActionPreference = "Stop"
$Here = $PSScriptRoot
$Repo = Split-Path $Here -Parent

# meshoptimizer 0.2.30a0 has no Windows wheel on PyPI and would need a C++ compiler on the user's PC, so the
# installer ships one built here. installer\wheels is git-ignored; it is built once and then reused.
$MeshoptVer = "0.2.30a0"
$Wheels = "$Here\wheels"
if (-not (Get-ChildItem "$Wheels\meshoptimizer-$MeshoptVer-cp312-*-win_amd64.whl" -ErrorAction SilentlyContinue)) {
    New-Item -ItemType Directory -Force $Wheels | Out-Null
    $ErrorActionPreference = "Continue"   # pip prints progress to stderr
    & uvx --python 3.12 --from pip pip wheel "meshoptimizer==$MeshoptVer" --no-deps -w $Wheels
    if ($LASTEXITCODE) { throw "meshoptimizer wheel build failed (needs uv and MSVC Build Tools)" }
    $ErrorActionPreference = "Stop"
}
# The wheel carries no licence file (only the MIT classifier); i23d.iss ships installer\licenses\ beside it.

# npm writes warnings to stderr, which "Stop" would turn into an error: run it under "Continue", check exit codes.
# node_modules is installed only if missing (npm ci would delete and reinstall it every build).
Push-Location "$Repo\ui"
$ErrorActionPreference = "Continue"
if (-not (Test-Path "node_modules")) { npm ci; if ($LASTEXITCODE) { Pop-Location; throw "npm ci failed" } }
npm run build; if ($LASTEXITCODE) { Pop-Location; throw "UI build failed" }
$ErrorActionPreference = "Stop"
Pop-Location
$Stage = "$Here\stage"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }   # only the build's own staging folder
New-Item -ItemType Directory -Force "$Stage\engine", "$Stage\ui" | Out-Null
Copy-Item -Recurse "$Repo\engine\i23d" "$Stage\engine\i23d"
Get-ChildItem "$Stage\engine" -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Copy-Item -Recurse "$Repo\ui\dist\*" "$Stage\ui"
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found: winget install JRSoftware.InnoSetup" }
$ErrorActionPreference = "Continue"
& $iscc "/DAppVersion=$Version" "$Here\i23d.iss"
if ($LASTEXITCODE) { throw "ISCC failed (exit code $LASTEXITCODE)" }
Write-Host "installer: $Repo\dist\ImageTo3D-Setup-$Version.exe"
