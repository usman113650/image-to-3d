<#
Image to 3D: check this PC and set up what the app needs. The installer runs it once; you can run it again any
time from the Start menu ("Image to 3D - check setup").

  powershell -ExecutionPolicy Bypass -File setup.ps1            # check, then ask before each download
  powershell -ExecutionPolicy Bypass -File setup.ps1 -CheckOnly # only report what is there and what is missing

Everything heavy goes to C:\i23d (SSD): the Python env, the shape models, the tools. Nothing is downloaded
without a yes, and the size is shown first. Already-installed parts are left as they are (the PyTorch build is
pinned: CUDA 12.6, the last line for Pascal GPUs such as the GTX 1070).
#>
param([switch]$CheckOnly, [switch]$Yes)
# "Continue", not "Stop": Windows PowerShell 5.1 turns anything a program writes to stderr (git and uv progress,
# a Python traceback from a failed check) into a terminating error under "Stop". Each install checks its exit code.
$ErrorActionPreference = "Continue"
$App = $PSScriptRoot
$Root = if ($env:I23D_ROOT) { $env:I23D_ROOT } else { "C:\i23d" }
$Venv = "$Root\venv"
$Py = "$Venv\Scripts\python.exe"
$Third = "$Root\third_party"
$Models = "$Root\models"
$Tools = "$Root\tools"
$HyCommit = "f8db630"   # Hunyuan3D-2 code the engine was tested with
$TorchIndex = "https://download.pytorch.org/whl/cu126"
$missing = @()

function Say($ok, $what, $detail) {
    $mark = if ($ok) { "[ok]     " } else { "[missing]" }
    Write-Host ("{0} {1}  {2}" -f $mark, $what, $detail)
}

function Probe($code) {
    # Runs a Python check and returns what it prints (nothing if the import fails).
    try { return (& $Py -c $code 2>$null) } catch { return $null }
}

function Check($what) {
    # After an install command: say plainly if it failed, so the summary isn't the only clue.
    if ($LASTEXITCODE -ne 0) { Write-Host "  ! $what failed (exit code $LASTEXITCODE); run setup again or see above" }
}

function Ask($question) {
    if ($Yes) { return $true }
    if ($CheckOnly) { return $false }
    $a = Read-Host "$question [y/N]"
    return $a -match '^(y|yes)$'
}

function Find-Uv {
    $c = Get-Command uv -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    if (Test-Path "$Tools\uv\uv.exe") { return "$Tools\uv\uv.exe" }
    return $null
}

Write-Host "Image to 3D setup check ($Root)`n"

# 1. GPU (information only: the app needs an NVIDIA GPU with 6 GB or more)
$gpu = try { & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null } catch { $null }
Say ([bool]$gpu) "NVIDIA GPU" ($(if ($gpu) { $gpu } else { "not found; the shape models need one" }))

# 2. uv (installs Python and the packages)
$uv = Find-Uv
Say ([bool]$uv) "uv" ($uv)
if (-not $uv) {
    $missing += "uv"
    if (Ask "Download uv (about 20 MB, from GitHub, MIT/Apache licence)?") {
        New-Item -ItemType Directory -Force "$Tools\uv" | Out-Null
        $zip = "$env:TEMP\uv.zip"
        Invoke-WebRequest "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
        Expand-Archive $zip -DestinationPath "$Tools\uv" -Force
        $uv = "$Tools\uv\uv.exe"
    }
}

# 3. Python env with the pinned PyTorch
$torchOk = $false
if (Test-Path $Py) {
    $tv = Probe "import torch; print(torch.__version__, torch.cuda.is_available())"
    $torchOk = $tv -match '^2\.14\.\d\+cu126'
    Say $torchOk "Python env + PyTorch" "$Venv ($tv)"
} else {
    Say $false "Python env + PyTorch" "$Venv not found"
}
if (-not $torchOk) {
    $missing += "python env"
    if ($uv -and (Ask "Create $Venv with Python 3.12 and PyTorch 2.14.1 cu126 (about 2.5 GB download)?")) {
        if (-not (Test-Path $Py)) { & $uv venv --python 3.12 $Venv }
        Set-Content "$Root\constraints.txt" "torch==2.14.1+cu126`ntorchvision==0.29.1+cu126"
        & $uv pip install --python $Py --index-url $TorchIndex --extra-index-url https://pypi.org/simple "torch==2.14.1+cu126" "torchvision==0.29.1+cu126"
        Check "PyTorch install"
    }
}

# 4. The app's packages (exact versions from the tested env)
if (Test-Path $Py) {
    $pk = Probe "import fastapi, uvicorn, diffusers, transformers, trimesh, rembg, pymeshlab, embreex, meshoptimizer, igl, xatlas; print('ok')"
    Say ($pk -eq "ok") "App packages" ""
    if ($pk -ne "ok") {
        $missing += "packages"
        # meshoptimizer has no Windows wheel on PyPI: the installer ships one in $App\wheels, and setup takes
        # it only as a wheel, so it never needs a C++ compiler.
        $mw = Get-ChildItem "$App\wheels\meshoptimizer-*-cp312-*-win_amd64.whl" -ErrorAction SilentlyContinue
        if (-not $mw) {
            Write-Host "          the meshoptimizer wheel is missing from $App\wheels; reinstall Image to 3D"
        } elseif ($uv -and (Ask "Install the app's Python packages (about 600 MB)?")) {
            & $uv pip install --python $Py -c "$Root\constraints.txt" --extra-index-url $TorchIndex --find-links "$App\wheels" --only-binary meshoptimizer -r "$App\requirements.lock.txt"
            Check "package install"
        }
    }
}

# 4b. Native app window: pywebview on Microsoft's WebView2 runtime (part of Windows 11, even without Edge)
if (Test-Path $Py) {
    $wv = Probe "import webview; print('ok')"
    $rt = Get-ItemProperty "HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" -ErrorAction SilentlyContinue
    if (-not $rt) { $rt = Get-ItemProperty "HKCU:\Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" -ErrorAction SilentlyContinue }
    Say ([bool]$rt) "WebView2 runtime" ($(if ($rt) { $rt.pv } else { "not found: the app opens in a browser instead" }))
    Say ($wv -eq "ok") "App window (pywebview)" ""
    if ($wv -ne "ok") { $missing += "pywebview" }
    if ($wv -ne "ok" -and $uv -and (Ask "Install pywebview for the app's own window (about 5 MB)?")) {
        & $uv pip install --python $Py -c "$Root\constraints.txt" pywebview
        Check "pywebview install"
    }
}

# 5. Hunyuan3D-2 code (shape models' code; Tencent Hunyuan Community Licence)
$hyOk = Test-Path "$Third\Hunyuan3D-2\hy3dgen"
Say $hyOk "Hunyuan3D-2 code" "$Third\Hunyuan3D-2"
if (-not $hyOk) {
    $missing += "hunyuan code"
    $git = Get-Command git -ErrorAction SilentlyContinue
    if ($git -and (Ask "Download the Hunyuan3D-2 code (about 60 MB, GitHub)?")) {
        New-Item -ItemType Directory -Force $Third | Out-Null
        & git clone --filter=blob:none https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git "$Third\Hunyuan3D-2"
        Check "Hunyuan3D-2 download"
        & git -C "$Third\Hunyuan3D-2" checkout $HyCommit
        Check "Hunyuan3D-2 checkout"
    } elseif (-not $git) { Write-Host "          needs git: winget install Git.Git" }
}

# 6. Shape model weights (Hunyuan3D-2mv for 2-4 photos, Hunyuan3D-2mini for one)
$mvOk = Test-Path "$Models\tencent\Hunyuan3D-2mv\hunyuan3d-dit-v2-mv-turbo"
$miniOk = Test-Path "$Models\tencent\Hunyuan3D-2mini\hunyuan3d-dit-v2-mini-turbo"
$vaeOk = Test-Path "$Models\tencent\Hunyuan3D-2\hunyuan3d-vae-v2-0-turbo"
Say ($mvOk -and $vaeOk) "Model: Hunyuan3D-2mv (2-4 photos)" "$Models\tencent"
Say $miniOk "Model: Hunyuan3D-2mini (1 photo)" "$Models\tencent"
if (-not ($mvOk -and $vaeOk -and $miniOk)) {
    $missing += "models"
    if ((Test-Path $Py) -and (Ask "Download the missing shape models (several GB from Hugging Face; sizes are printed first)?")) {
        $env:I23D_MODELS = $Models
        $sets = @()
        if (-not ($mvOk -and $vaeOk)) { $sets += "hy-mv" }
        if (-not $miniOk) { $sets += "hy-mini" }
        & $Py "$App\download_models.py" @sets
        Check "model download"
    }
}

# Blender and Node.js aren't needed: since R4 the app does UVs, baking, .fbx and the file checks itself.

# 7. AutoRemesher (quad retopology, MIT)
$ar = Get-ChildItem "$Tools\autoremesher" -Recurse -Filter "autoremesher*.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
Say ([bool]$ar) "AutoRemesher" ($(if ($ar) { $ar.FullName } else { "$Tools\autoremesher" }))
if (-not $ar) {
    $missing += "autoremesher"
    if (Ask "Download AutoRemesher 1.2.0 (about 30 MB, GitHub, MIT)?") {
        New-Item -ItemType Directory -Force "$Tools\autoremesher" | Out-Null
        $zip = "$env:TEMP\autoremesher.zip"
        Invoke-WebRequest "https://github.com/huxingyi/autoremesher/releases/download/1.2.0/autoremesher-1.2.0-win32-x86_64.zip" -OutFile $zip
        Expand-Archive $zip -DestinationPath "$Tools\autoremesher" -Force
    }
}

# 8. Khronos glTF Validator, native build (checks every exported .glb; Apache-2.0). Without it the app
# falls back to its own checks and says so.
$gv = "$Tools\gltf_validator\gltf_validator.exe"
Say (Test-Path $gv) "glTF Validator" $gv
if (-not (Test-Path $gv)) {
    $missing += "gltf_validator"
    if (Ask "Download the Khronos glTF Validator 2.0.0-dev.3.10 (about 2.3 MB, GitHub, Apache-2.0)?") {
        New-Item -ItemType Directory -Force "$Tools\gltf_validator" | Out-Null
        $zip = "$env:TEMP\gltf_validator.zip"
        Invoke-WebRequest "https://github.com/KhronosGroup/glTF-Validator/releases/download/2.0.0-dev.3.10/gltf_validator-2.0.0-dev.3.10-win64.zip" -OutFile $zip
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -eq "C5068F51205DEEDC28ACC3529EE7E11EE60E853454F673093398EBA80142202C") {
            Expand-Archive $zip -DestinationPath "$Tools\gltf_validator" -Force
        } else {
            Write-Host "  the download doesn't match the expected file; not installed"
        }
    }
}

Write-Host ""
if ($missing.Count -eq 0) {
    Write-Host "Everything is in place. Start Image to 3D from the Start menu or the desktop."
} else {
    Write-Host ("Was missing at the start: " + ($missing -join ", ") + ". Run this again to check.")
}
if (-not $Yes -and -not $CheckOnly) { Read-Host "Press Enter to close" | Out-Null }
