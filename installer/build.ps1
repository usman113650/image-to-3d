# Build the installer: installer\build.ps1 [-Version 0.1.0]. Needs Node (UI build) and Inno Setup 6 (ISCC.exe).
param([string]$Version = "0.1.0")
$ErrorActionPreference = "Stop"
$Here = $PSScriptRoot
$Repo = Split-Path $Here -Parent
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
