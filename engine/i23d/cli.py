"""Command line.

  i23d run <images or folder...> --size "90 cm tall" [--generator auto|hy-mv|hy-mini|placeholder]
           [--format glb,obj] [--out DIR] [--set stage.param=value ...] [--stop-after STAGE]
           [--no-cache] [--in-process] [--json]
  i23d stages        the stages, their versions and settings
  i23d generators    the shape models and what they need
  i23d app [--port 8723] [--no-browser]   the app: local server + web UI in the browser
"""
from __future__ import annotations

import argparse
import json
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
              use_cache=not a.no_cache, stop_after=a.stop_after, name=a.name)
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


def cmd_app(a) -> int:
    try:
        import uvicorn

        from .server import create_app
    except ImportError as e:
        print(f"the app needs its extra packages ({e.name}): pip install -e engine[app]", file=sys.stderr)
        return 1
    app = create_app(in_process=a.in_process)
    url = f"http://127.0.0.1:{a.port}/"
    if not a.no_browser:
        import threading
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Image to 3D is running at {url}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0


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
    r.add_argument("--in-process", action="store_true", help="no worker process (debugging)")
    r.add_argument("--json", action="store_true", help="print events as JSON lines")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("stages", help="list stages and settings").set_defaults(fn=cmd_stages)
    sub.add_parser("generators", help="list shape models").set_defaults(fn=cmd_generators)
    ap_app = sub.add_parser("app", help="start the app (local server + web UI)")
    ap_app.add_argument("--port", type=int, default=8723)
    ap_app.add_argument("--no-browser", action="store_true", help="don't open the browser")
    ap_app.add_argument("--in-process", action="store_true", help="no worker process (debugging)")
    ap_app.set_defaults(fn=cmd_app)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
