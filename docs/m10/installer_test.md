# Window and installer test (M10)

The app window and the installer on the target PC (GTX 1070, Windows 11), 2026-12-06, from b1b4e04 plus the
two fixes below.

| step | result |
|-|-|
| `pywebview` into the venv (uv, with `C:\i23d\constraints.txt`) | ok: 6.2.1; torch stays 2.14.1+cu126 |
| Inno Setup (`winget install JRSoftware.InnoSetup`, user scope) | ok: 6.7.3 |
| `i23d app --window` from the dev checkout | ok: native window (WebView2), UI loads; closing it frees port 8723 and leaves no python process |
| `installer\build.ps1` | ok: `dist\ImageTo3D-Setup-0.1.0.exe`, **2.55 MB** (2,668,769 bytes) |
| `installer\setup.ps1 -CheckOnly` | ok: 12 checks `[ok]`, downloads nothing (output below) |
| Install for the current user | ok: `%LOCALAPPDATA%\Programs\Image to 3D`, Start menu: app, check setup, uninstall |
| Start from the Start menu | ok: native window, server up in 4 s |
| Images step | ok: 1 photo shows the one-photo warning, 4 photos say Hunyuan3D-2mv |
| Barrel, 4 photos, about 88 cm tall, PC, hard surface, to Export | **failed first** (fix 1), then ok: 323 s, Review 6,765 quads, 22 files saved |
| `%LOCALAPPDATA%\Image to 3D\app.log` | no errors: model load lines, sampling progress, one PyTorch deprecation warning |
| Uninstall | ok: app folder, Start menu, Apps entry gone; venv, models, projects, exports and app.log kept |

## Fixes made during the test

1. **Installed app: every run failed at once with "worker process ended (exit code 0)".** General failure: the
   shape worker is a `spawn` child process, and spawn re-runs the parent's main file as `__mp_main__`.
   `launch.pyw` started the app at module level with no `if __name__ == "__main__"` guard, so each worker
   started the app again, found it already running on 8723, opened another window (the stray minimized
   `--app` windows on the app's own browser profile `D:\i23d_out\window`) and exited 0 before taking a job.
   The dev `i23d app --window` runs from a console-script entry and was not affected. Fix: the guard in
   `installer/launch.pyw`. After it: the run went through, no extra windows.
2. **Silent install hung.** `/VERYSILENT` ran the postinstall `setup.ps1`, which waits on "Press Enter to
   close" with no one to press it. Fix: `skipifsilent` on that `[Run]` entry in `installer/i23d.iss` (a silent
   install is scripted; the script can run `setup.ps1 -CheckOnly` itself). After it: the silent reinstall
   ended by itself, exit 0, in a few seconds.

## Not fixed (for the coordinator)

* The window opens larger than the screen on 1920x1080 at 150 % scaling (1280x720 logical; it came up about
  1946x1106 physical): the top bar and the Generate button are off screen until you maximize it. Suggest sizing the
  window to the work area, or opening maximized below a size.
  **Fixed in 7e9a9fd, checked:** `i23d app --window` from the dev checkout now opens maximised on this
  1280x720 work area, title bar visible; Images' "Next" button is on screen, Size & target's Generate is
  reached by scrolling the page (07, 08). Closing it freed port 8723 and the process exited.
* Settings > Apps did not draw its content for my screen control (it stayed on the blue splash), so I ran the
  uninstaller that Settings runs (the `UninstallString` in the HKCU Uninstall key, `unins000.exe`, silent).
  The entry was listed as "Image to 3D version 0.1.0". Unverified: clicking Uninstall in Settings itself.
* app.log is appended to forever; fine for now, worth a size cap later.

## setup.ps1 -CheckOnly

```
[ok]      NVIDIA GPU  NVIDIA GeForce GTX 1070, 8192 MiB
[ok]      uv
[ok]      Python env + PyTorch  C:\i23d\venv (2.14.1+cu126 True)
[ok]      App packages
[ok]      WebView2 runtime  158.0.4370.61
[ok]      App window (pywebview)
[ok]      Hunyuan3D-2 code
[ok]      Model: Hunyuan3D-2mv (2-4 photos)
[ok]      Model: Hunyuan3D-2mini (1 photo)
[ok]      Blender 4.5
[ok]      Node.js
[ok]      AutoRemesher
Everything is in place.
```

## Screenshots (`installer/`)

* `01_window_dev.png`: `i23d app --window` from the dev checkout
* `02_one_photo_warning.jpg`: Images step with one photo, installed app
* `04_worker_exit0.jpg`: the failure before fix 1
* `03_run_after_fix.jpg`: the same project running after fix 1
* `05_review_installed.jpg`: Review of the barrel (6,765 quads, shape fit 0.2 %, UV fill 61 %)
* `06_export_saved.jpg`: Export, 22 files saved to `D:\i23d_exports\Barrel installer test`
* `07_window_fits_images.jpg`, `08_window_fits_generate.jpg`: dev window after 7e9a9fd, opened maximised

The installed app shares `D:\i23d_out` with the dev checkout. The test left three projects there
(`object-9abe65` "Barrel installer test", `installer-test-barrel-1-photo-00f19c`, `installer-test-barrel-b1e8c0`)
and the export folder above; nothing was deleted.
