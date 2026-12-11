# Release: window and installer (M10)

**What.** `i23d app --window` opens the app in its own window and stops the server (and the worker) when the
window closes; a second click on the icon only opens another window. `installer/` builds a per-user setup
`.exe` (Inno Setup) with Start menu and desktop icons.

**Window, in order of preference.**
1. A native window: pywebview (BSD) on Microsoft's WebView2 runtime, which Windows 11 ships even where the Edge
   browser was removed (the dev PC has no Edge or Chrome).
2. The app mode (`--app`, no browser bar) of Edge, Chrome, Brave, Vivaldi or Chromium, with its own profile.
3. The default browser; then the server runs until the process is ended.

**Installer.** `installer\build.ps1` builds the UI, stages `engine/i23d` and `ui/dist`, and runs ISCC
(`winget install JRSoftware.InnoSetup`). It installs to `%LOCALAPPDATA%\Programs\Image to 3D`: the engine and UI,
`launch.pyw` (runs them with `C:\i23d\venv\Scripts\pythonw.exe`, log in `%LOCALAPPDATA%\Image to 3D\app.log`)
and `setup.ps1`. The heavy parts are not in the installer: `setup.ps1` checks, and with a yes for each, sets
up under `C:\i23d`: uv, Python 3.12 with PyTorch 2.14.1 cu126 (pinned, last for Pascal), the packages in
`requirements.lock.txt` (the tested env), pywebview, the Hunyuan3D-2 code at f8db630, the two shape models,
AutoRemesher 1.2.0 and the Khronos glTF Validator (native build, 2.3 MB). Each download shows its size first.
Since R4 neither Blender nor Node.js is installed or needed.
Uninstall keeps `C:\i23d`, projects and exports.

**Current state** (2026-12-06, PC, `docs/m10/installer_test.md`): the setup .exe (2.55 MB) builds, installs per
user, starts from the Start menu (server up in 4 s), runs an object to Export (barrel, 323 s, 0 glTF errors) and
uninstalls, keeping C:\i23d, projects and exports. `setup.ps1 -CheckOnly` finds all 12 parts. Fixed on the way:
the worker re-ran `launch.pyw` (no `__main__` guard), silent install waited for Enter, setup crashed on
Windows PowerShell 5.1 stderr, the window was larger than a 1280x720 (150 %) screen.
Unverified: the fresh-machine path of `setup.ps1` (downloads), and Uninstall clicked inside Settings > Apps
(the same registered uninstaller was run directly).
