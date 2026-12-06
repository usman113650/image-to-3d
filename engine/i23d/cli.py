"""Command line.

  i23d run <images or folder...> --size "90 cm tall" [--generator auto|hy-mv|hy-mini|placeholder]
           [--format glb,obj] [--out DIR] [--set stage.param=value ...] [--stop-after STAGE]
           [--no-cache] [--in-process] [--json]
  i23d stages        the stages, their versions and settings
  i23d generators    the shape models and what they need
  i23d app [--port 8723] [--no-browser]   the app: local server + web UI in the browser
  i23d app --window                        the same in its own window; closing it stops the app
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .job import Job


def _parse_set(items: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for it in items:
        if "=" not in it or "." not in it.split("=", 1)[0]:
            raise SystemExit(f"--set wants stage.param=value, got {it!r}")
        k, v = it.split("=", 1)
        stage, param = k.split(".", 1)
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v
        out.setdefault(stage, {})[param] = val
    return out


def _human(ev: dict) -> None:
    t = ev["type"]
    if t == "stage_start":
        print(f"[{ev['index'] + 1}/{ev['total']}] {ev['stage']} ...", flush=True)
    elif t == "progress" and ev.get("message"):
        print(f"      {ev['message']}", flush=True)
    elif t == "stage_done":
        m = "  ".join(f"{k}={v}" for k, v in ev["metrics"].items())
        print(f"      {'cached' if ev['cached'] else 'done'} in {ev['seconds']} s  {m}", flush=True)
        for w in ev["warnings"]:
            print(f"      warning ({w['code']}): {w['message']}" + (f"\n        fix: {w['fix']}" if w["fix"] else ""))
    elif t == "job_done":
        print(f"done -> {ev['out']}")
        for f in ev["files"]:
            print(f"  {f}")
        if ev.get("quality"):
            print(f"quality: {len(ev['quality'])} compromise(s), see quality.md")
            for q in ev["quality"]:
                print(f"  {'fallback' if q['kind'] == 'fallback' else 'check missed'}: {q['message']}")
    elif t == "fallback":
        print(f"      {ev['failed']} failed: {ev['error']}; trying {ev['next']}", flush=True)
    elif t == "job_failed":
        print(f"failed at {ev['stage']}: {ev['error']}", file=sys.stderr)
        if ev.get("fix"):
            print(f"  fix: {ev['fix']}", file=sys.stderr)
        if ev.get("trace"):
            print(ev["trace"], file=sys.stderr)


def cmd_run(a) -> int:
    params = _parse_set(a.set)
    if a.generator:
        params.setdefault("generate", {})["model"] = a.generator
    job = Job(images=[Path(p) for p in a.images], size=a.size, params=params,
              formats=[f.strip().lstrip(".").lower() for f in a.format.split(",") if f.strip()],
              out=Path(a.out) if a.out else None, cache=Path(a.cache) if a.cache else None,
              use_cache=not a.no_cache, stop_after=a.stop_after, name=a.name, strict=a.strict)
    show = (lambda ev: print(json.dumps(ev), flush=True)) if a.json else _human
    last: dict = {}
    if a.in_process:
        from .pipeline import Pipeline

        last = Pipeline().run(job, emit=show)
    else:
        from .worker import Worker

        w = Worker()
        try:
            for ev in w.run(job):
                show(ev)
                last = ev
        except KeyboardInterrupt:
            w.kill()
            print("cancelled", file=sys.stderr)
            return 130
        finally:
            w.close()
    return 0 if last.get("type") == "job_done" else 1


def cmd_stages(a) -> int:
    from .pipeline import default_stages

    for s in default_stages():
        print(f"{s.id} v{s.version}  {s.title}  (needs: {', '.join(s.needs) or '-'})")
        for name, f in s.Params.model_fields.items():
            print(f"    {s.id}.{name} = {f.default!r}")
    return 0


def cmd_generators(a) -> int:
    from . import generators as G

    for key, g in G.available().items():
        print(f"{key:12s} {g.title}: {g.min_views}-{g.max_views} view(s), "
              f"{'GPU' if g.needs_gpu else 'CPU'}; licence: {g.licence}")
    print("auto         hy-mv for 2-4 views, hy-mini for one image")
    return 0


def _app_running(url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(url + "api/info", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


# Chromium browsers that have an --app mode (a plain window with no browser bar), most likely first
APP_BROWSERS = [("Microsoft", "Edge", "msedge.exe"), ("Google", "Chrome", "chrome.exe"),
                ("BraveSoftware", "Brave-Browser", "brave.exe"), ("Vivaldi", None, "vivaldi.exe"),
                ("Chromium", None, "chrome.exe")]


def find_app_browser() -> str | None:
    """Edge, Chrome, Brave, Vivaldi or Chromium, wherever Windows installs them (I23D_BROWSER overrides)."""
    import shutil

    env = os.environ.get("I23D_BROWSER")
    if env:
        return env if Path(env).exists() else None
    bases = [os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    for vendor, product, exe in APP_BROWSERS:
        for base in filter(None, bases):
            p = Path(base, vendor, *([product] if product else []), "Application", exe)
            if p.exists():
                return str(p)
    for name in ("msedge", "chrome", "brave", "chromium", "chromium-browser", "google-chrome"):
        if shutil.which(name):
            return shutil.which(name)
    return None


def window_size(webview, want=(1440, 920)) -> tuple[int, int, bool]:
    """The window's size in the screen's own units (pywebview's): the wanted size if the screen has room for
    it with a margin for the taskbar, else 90 % of the screen, opened maximised (a 1920x1080 screen at 150 %
    scaling is 1280x720, smaller than the wanted size: the title bar and buttons were off screen)."""
    try:
        sc = webview.screens[0]
        sw, sh = int(sc.width), int(sc.height)
    except Exception:
        return want[0], want[1], True
    big = sw >= want[0] + 40 and sh >= want[1] + 80
    if big:
        return want[0], want[1], True
    return int(sw * 0.9), int(sh * 0.85), False


def native_window(url: str) -> bool:
    """A native window through pywebview (BSD) on Microsoft's WebView2 runtime, which Windows 11 ships even
    where the Edge browser was removed. Blocks until the window is closed. False if either is missing."""
    try:
        import webview
    except ImportError:
        return False
    try:
        w, h, big = window_size(webview)
        webview.create_window("Image to 3D", url, width=w, height=h, min_size=(900, 600), maximized=not big)
        webview.start(gui="edgechromium" if sys.platform == "win32" else None, private_mode=False)
        return True
    except Exception as e:  # no WebView2 runtime (pywebview would fall back to the old IE engine): don't use it
        print(f"native window unavailable ({type(e).__name__}: {e}); trying a browser window", flush=True)
        return False


def open_window(url: str, profile: Path) -> "subprocess.Popen | None":
    """The app in its own window (a Chromium browser's app mode with its own profile, so the process lives as
    long as the window). None when no such browser is installed."""
    import subprocess

    exe = find_app_browser()
    if exe is None:
        return None
    profile.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run",
                             "--no-default-browser-check", "--window-size=1440,920"])


def cmd_app(a) -> int:
    try:
        import uvicorn

        from .server import create_app
    except ImportError as e:
        print(f"the app needs its extra packages ({e.name}): pip install -e engine[app]", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{a.port}/"
    if a.window:
        from .job import default_home

        profile = default_home() / "window"
        if _app_running(url):  # started already (second click on the icon): just show another window
            if open_window(url, profile) is None:
                import webbrowser

                webbrowser.open(url)
            return 0
        import threading
        import time

        server = uvicorn.Server(uvicorn.Config(create_app(in_process=a.in_process), host="127.0.0.1", port=a.port,
                                               log_level="warning"))
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        while not server.started and t.is_alive():
            time.sleep(0.1)
        if not t.is_alive():
            return 1
        if native_window(url):  # pywebview on WebView2: returns when the window is closed
            server.should_exit = True
            t.join(timeout=30)
            return 0
        win = open_window(url, profile)
        if win is None:  # no Chromium browser: the default one, and the server runs until this process ends
            import webbrowser

            webbrowser.open(url)
            t.join()
            return 0
        started = time.monotonic()
        win.wait()
        if time.monotonic() - started < 3:  # the browser handed the window to a process we don't own
            while _app_window_open(profile):
                time.sleep(2)
        server.should_exit = True  # window closed: stop the server; the worker exits with its parent
        t.join(timeout=30)
        return 0
    app = create_app(in_process=a.in_process)
    if not a.no_browser:
        import threading
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Image to 3D is running at {url}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0


def _app_window_open(profile: Path) -> bool:
    """Whether a browser process still uses the app's own profile (Chromium keeps its lock file open meanwhile)."""
    lock = profile / "lockfile"
    if not lock.exists():
        return False
    try:
        lock.unlink()  # the browser holds it open while running, so deleting fails then
        return False
    except OSError:
        return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="i23d", description="images of an object -> 3D asset")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pipeline on 1-4 images")
    r.add_argument("images", nargs="+", help="image files, or a folder of them (front/right/back/left in the names)")
    r.add_argument("--size", help='real size in words, e.g. "90 cm tall", "60 cm wide", "3 ft long"')
    r.add_argument("--generator", help="auto (default), hy-mv, hy-mini or placeholder")
    r.add_argument("--format", default="glb", help="comma list: glb, obj")
    r.add_argument("--out", help="folder for the results (default <I23D_HOME>/runs/<name>)")
    r.add_argument("--cache", help="cache folder (default <I23D_HOME>/cache)")
    r.add_argument("--name", help="run name (default: first image's name)")
    r.add_argument("--set", action="append", default=[], metavar="STAGE.PARAM=VALUE")
    r.add_argument("--stop-after", metavar="STAGE")
    r.add_argument("--no-cache", action="store_true", help="re-run every stage")
    r.add_argument("--strict", action="store_true", help="stop at the first failure or missed check (no fallbacks)")
    r.add_argument("--in-process", action="store_true", help="no worker process (debugging)")
    r.add_argument("--json", action="store_true", help="print events as JSON lines")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("stages", help="list stages and settings").set_defaults(fn=cmd_stages)
    sub.add_parser("generators", help="list shape models").set_defaults(fn=cmd_generators)
    ap_app = sub.add_parser("app", help="start the app (local server + web UI)")
    ap_app.add_argument("--port", type=int, default=8723)
    ap_app.add_argument("--no-browser", action="store_true", help="don't open the browser")
    ap_app.add_argument("--in-process", action="store_true", help="no worker process (debugging)")
    ap_app.add_argument("--window", action="store_true",
                        help="open in its own window (Edge/Chrome app mode) and stop when it is closed")
    ap_app.set_defaults(fn=cmd_app)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
