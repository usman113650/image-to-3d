"""The app's local server (M8): the web UI talks to the engine through it, on 127.0.0.1 only.

A project is a folder `<I23D_HOME>/projects/<id>/` holding the input images (`inputs/`, named by view so
the ingest stage knows which is which), `project.json` (name, size, settings, last run) and the exported
files (`out/`). Runs go through one `Worker` process, so a crash in the model code can't take the server
down, and the model stays loaded between runs. One run at a time, like the GPU.

  GET  /api/info                              stages, models, choices for the UI
  GET  /api/size?text=90 cm tall              reads a size in words
  GET  /api/projects                          recent projects
  POST /api/projects                          new project from 1-4 images (multipart: files, views)
  GET/PATCH /api/projects/{id}                read / change name, size and settings
  POST /api/projects/{id}/images              replace the images
  POST /api/projects/{id}/run                 start a run (body: {"stop_after": stage|null})
  GET  /api/projects/{id}/events              the current run's events (server-sent events)
  POST /api/cancel                            stop the current run (a second call ends the worker)
  GET  /api/projects/{id}/result              what the last run made (files, maps, metrics, warnings), or null
  GET  /api/projects/{id}/file/{stage}/{name} a file a stage wrote ("out" for the exported files)
  GET  /api/projects/{id}/preview             the current run's rough shape, before the final one (404 until then)
  GET  /api/projects/{id}/quads               the quad edges, for the wireframe view
  POST /api/projects/{id}/save                copy the exported files to a folder
  POST /api/projects/{id}/open                open a folder in Explorer

Start it with `i23d app` (cli.py), which also opens the browser.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .job import Job, default_home
from .size import SizeError, parse_size
from .stage import finite
from .stages.ingest import IMAGE_EXT

VIEWS = ("front", "right", "back", "left")
FORMATS = ("glb", "fbx", "obj")


class Settings(BaseModel):
    """What the guided flow asks for. `params` holds Advanced overrides as stage -> {param: value}."""
    model_config = ConfigDict(extra="forbid")

    platform: Literal["mobile", "pc", "hero"] = "pc"
    kind: Literal["hard-surface", "organic"] = "hard-surface"
    preset: str | None = None  # materials preset; None = the plain roughness/metallic values
    generator: str = "auto"
    formats: list[str] = Field(default_factory=lambda: list(FORMATS))  # the Export step picks what to save
    lods: bool = True
    collision: bool = True
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)


class Project(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    created: float
    images: dict[str, str] = Field(default_factory=dict)  # view -> file name in inputs/
    size: str = ""
    settings: Settings = Field(default_factory=Settings)
    run: dict[str, Any] | None = None  # last run: status, stage, error, fix, started, finished, seconds


class Patch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    size: str | None = None
    settings: Settings | None = None


class RunBody(BaseModel):
    stop_after: str | None = None


class SaveBody(BaseModel):
    folder: str | None = None
    formats: list[str] | None = None  # None: every exported file


class OpenBody(BaseModel):
    folder: str



def job_for(p: Project, root: Path, stop_after: str | None = None, cache: Path | None = None) -> Job:
    s = p.settings
    params: dict[str, dict[str, Any]] = {k: dict(v) for k, v in s.params.items()}
    params.setdefault("generate", {}).setdefault("model", s.generator)
    params.setdefault("retopo", {}).update(platform=s.platform, kind=s.kind)
    if s.preset:
        params.setdefault("materials", {})["preset"] = s.preset
    params.setdefault("export", {}).update(lods=s.lods, collision=s.collision)
    images = [root / "inputs" / p.images[v] for v in VIEWS if v in p.images]
    fmts = [f for f in s.formats if f in FORMATS] or ["glb"]
    if "glb" not in fmts:
        fmts = ["glb", *fmts]  # the viewer shows the .glb
    return Job(images=images, size=p.size or None, params=params, formats=fmts, out=root / "out",
               cache=cache, stop_after=stop_after, name=p.name)


class _Run:
    def __init__(self, project: str):
        self.id = uuid.uuid4().hex[:12]
        self.project = project
        self.events: list[dict] = []
        self.done = False
        self.cancels = 0


class Engine:
    """Projects on disk plus the one worker. Thread-safe: the worker runs in a background thread."""

    def __init__(self, home: Path | None = None, in_process: bool = False):
        self.home = Path(home) if home else default_home()
        self.projects_dir = self.home / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.in_process = in_process
        self._worker = None
        self._lock = threading.Lock()
        self.current: _Run | None = None
        self.last: dict[str, _Run] = {}  # project id -> its latest run

    # projects ------------------------------------------------------------------------------------------
    def root(self, pid: str) -> Path:
        if not re.fullmatch(r"[a-z0-9-]{1,64}", pid):
            raise HTTPException(404, "no such project")
        d = self.projects_dir / pid
        if not (d / "project.json").is_file():
            raise HTTPException(404, "no such project")
        return d

    def load(self, pid: str) -> Project:
        return Project.model_validate_json((self.root(pid) / "project.json").read_text(encoding="utf-8"))

    def save(self, p: Project) -> None:
        d = self.projects_dir / p.id
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "project.json.tmp"
        tmp.write_text(p.model_dump_json(indent=1), encoding="utf-8")
        os.replace(tmp, d / "project.json")

    def list(self) -> list[Project]:
        out = []
        for f in self.projects_dir.glob("*/project.json"):
            try:
                out.append(Project.model_validate_json(f.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return sorted(out, key=lambda p: -p.created)

    def new_id(self, name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "object"
        return f"{slug}-{uuid.uuid4().hex[:6]}"

    # runs ------------------------------------------------------------------------------------------------
    def busy(self) -> bool:
        return self.current is not None and not self.current.done

    def start(self, p: Project, stop_after: str | None) -> _Run:
        with self._lock:
            if self.busy():
                raise HTTPException(409, "a run is already going; wait for it or cancel it")
            run = _Run(p.id)
            self.current = run
            self.last[p.id] = run
        root = self.root(p.id)
        job = job_for(p, root, stop_after, self.home / "cache")
        p.run = {"id": run.id, "status": "running", "stage": None, "started": time.time(), "stop_after": stop_after}
        self.save(p)
        threading.Thread(target=self._go, args=(run, job), daemon=True, name="i23d-run").start()
        return run

    def _go(self, run: _Run, job: Job) -> None:
        last: dict = {}
        try:
            if self.in_process:
                from .pipeline import Pipeline

                cancel = lambda: run.cancels > 0  # noqa: E731
                last = Pipeline().run(job, emit=run.events.append, cancelled=cancel)
            else:
                from .worker import Worker

                with self._lock:
                    if self._worker is None:
                        self._worker = Worker()
                for ev in self._worker.run(job):
                    run.events.append(ev)
                    last = ev
        except Exception as e:  # never leave the UI waiting
            last = {"type": "job_failed", "stage": None, "error": f"server: {type(e).__name__}: {e}", "fix": ""}
            run.events.append(last)
        finally:
            try:
                p = self.load(run.project)
                ok = last.get("type") == "job_done"
                status = "done" if ok else ("cancelled" if last.get("error") == "cancelled" else "failed")
                started = (p.run or {}).get("started", time.time())
                p.run = {**(p.run or {}), "status": status, "stage": last.get("stage"), "error": last.get("error"),
                         "fix": last.get("fix"), "finished": time.time(), "seconds": round(time.time() - started, 1)}
                self.save(p)
            except Exception:
                pass
            run.done = True

    def cancel(self) -> str:
        run = self.current
        if run is None or run.done:
            return "nothing running"
        run.cancels += 1
        if self._worker is None:
            return "stopping"
        if run.cancels == 1:
            self._worker.cancel()
            return "stopping after the current step"
        self._worker.kill()  # model inference can't be interrupted; the next run starts a fresh worker
        return "stopped"

    def live_dir(self, pid: str, stage: str) -> Path | None:
        """The folder of `stage` from the project's latest run, once that stage is done, even mid-run."""
        run = self.last.get(pid)
        if run is None:
            return None
        for ev in reversed(list(run.events)):
            if ev.get("type") == "stage_done" and ev.get("stage") == stage and ev.get("dir"):
                return Path(ev["dir"])
        return None

    def live_preview(self, pid: str) -> Path | None:
        """The latest rough-result file the project's current run announced (generate's early shape)."""
        run = self.last.get(pid)
        if run is None:
            return None
        for ev in reversed(list(run.events)):
            if ev.get("type") == "preview" and ev.get("file"):
                return Path(ev["file"])
        return None

    def warm(self, n_views: int | None = None, generator: str = "auto") -> str | None:
        """Start loading the shape model that a run with n_views images will use (None: the multi-view default),
        so the first run doesn't wait for it. Off in-process (tests) and with I23D_PRELOAD=0."""
        if self.in_process or os.environ.get("I23D_PRELOAD", "1") == "0":
            return None
        from . import generators as G

        key = G.choose(generator, n_views if n_views is not None else 4)
        if key not in G.available() or not G.available()[key].needs_gpu:
            return None
        with self._lock:
            if self.busy():
                return None  # the run loads what it needs
            if self._worker is None:
                from .worker import Worker

                self._worker = Worker()
            self._worker.preload(key)
        return key

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()


# results ---------------------------------------------------------------------------------------------------
def _report(root: Path) -> dict | None:
    f = root / "out" / "report.json"
    if not f.is_file():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def _stage_files(d: Path) -> tuple[dict[str, str], str | None, dict]:
    f = d / "result.json"
    if not f.is_file():
        return {}, None, {}
    r = json.loads(f.read_text(encoding="utf-8")).get("result", {})
    return r.get("files", {}), r.get("preview"), r.get("data", {})


def result_of(pid: str, root: Path) -> dict | None:
    rep = _report(root)
    if rep is None:
        return None
    rep = finite(rep)  # a report written before R1 can hold NaN, which the JSON response can't carry
    base = f"/api/projects/{pid}/file"
    stages = {}
    regions: list = []
    for sid, s in rep["stages"].items():
        files, preview, data = _stage_files(Path(s["dir"]))
        if sid == "materials":
            regions = data.get("regions", [])  # colour regions, each with its roughness/metal preset (R3)
        stages[sid] = {**{k: s[k] for k in ("seconds", "cached", "metrics", "warnings")}, "rung": s.get("rung"),
                       "files": {k: f"{base}/{sid}/{v}" for k, v in files.items()},
                       "preview": f"{base}/{sid}/{preview}" if preview else None}
    out = {Path(f).name: f"{base}/out/{Path(f).name}" for f in rep.get("files", [])}
    model = next((u for n, u in out.items() if n.endswith(".glb") and "_LOD" not in n and "_collision" not in n), None)
    lods = sorted((n, u) for n, u in out.items() if n.endswith(".glb") and "_LOD" in n)
    collision = next((u for n, u in out.items() if n.endswith("_collision.glb")), None)
    maps: dict[str, str] = {}
    for k in ("basecolor", "normal", "orm", "roughness", "metallic", "ao"):
        u = next((u for n, u in out.items() if n.endswith(f"_{k}.png")), None)
        if u:
            maps[k] = u
    if stages.get("uv", {}).get("preview"):
        maps["uv_layout"] = stages["uv"]["preview"]
    return {"stages": stages, "files": out, "model": model, "lods": [u for _, u in lods], "collision": collision,
            "maps": maps, "job": rep.get("job", {}), "quality": rep.get("quality", []), "regions": regions}


def quad_edges(obj: Path) -> dict:
    """Unique edges of an .obj's faces (quads stay quads), as flat lists for a three.js LineSegments."""
    verts: list[list[float]] = []
    edges: set[tuple[int, int]] = set()
    quads = tris = 0
    with obj.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([round(float(x), 5) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                quads += len(idx) == 4
                tris += len(idx) == 3
                for a, b in zip(idx, idx[1:] + idx[:1]):
                    edges.add((a, b) if a < b else (b, a))
    return {"positions": [c for v in verts for c in v], "edges": [i for e in sorted(edges) for i in e],
            "quads": quads, "tris": tris}


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.\- ]+", "_", Path(name).name)[:80] or "image"


def _open_folder(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def default_export_dir(name: str) -> Path:
    base = Path("D:/i23d_exports") if sys.platform == "win32" and Path("D:/").exists() else Path.home() / "i23d_exports"
    return base / (re.sub(r'[<>:"/\\|?*]+', "_", name).strip() or "asset")


# app ---------------------------------------------------------------------------------------------------------
def create_app(home: Path | None = None, ui_dir: Path | None = None, in_process: bool = False) -> FastAPI:
    eng = Engine(home, in_process=in_process)

    @asynccontextmanager
    async def lifespan(app):
        eng.warm()  # most runs use the multi-view model; adding images switches if they need the other one
        yield
        eng.close()

    app = FastAPI(title="Image to 3D", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=lifespan)
    app.state.engine = eng

    @app.get("/api/info")
    def info() -> dict:
        from . import generators as G
        from .pipeline import default_stages
        from .stages.materials import PRESETS

        stages = []
        for s in default_stages():
            stages.append({"id": s.id, "title": s.title, "version": s.version,
                           "params": {n: f.default for n, f in s.Params.model_fields.items()}})
        gens = {k: {"title": g.title, "min_views": g.min_views, "max_views": g.max_views, "gpu": g.needs_gpu,
                    "licence": g.licence} for k, g in G.available().items()}
        return {"stages": stages, "generators": gens, "presets": {k: {"roughness": r, "metallic": m}
                                                                    for k, (r, m) in PRESETS.items()},
                "views": VIEWS, "formats": FORMATS, "home": str(eng.home), "busy": eng.busy(),
                "running": eng.current.project if eng.busy() else None}

    @app.get("/api/size")
    def size(text: str = "") -> dict:
        try:
            s = parse_size(text)
        except SizeError as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "metres": s.metres, "axis": s.axis, "describe": s.describe()}

    @app.get("/api/projects")
    def projects() -> list[dict]:
        out = []
        for p in eng.list()[:50]:
            d = eng.projects_dir / p.id
            thumb = None
            if p.images:
                v = "front" if "front" in p.images else next(iter(p.images))
                thumb = f"/api/projects/{p.id}/file/inputs/{p.images[v]}"
            out.append({**p.model_dump(), "thumb": thumb, "has_result": (d / "out" / "report.json").is_file()})
        return out

    async def _store_images(root: Path, files: list[UploadFile], views: list[str]) -> dict[str, str]:
        if not 1 <= len(files) <= 4:
            raise HTTPException(400, "give 1 to 4 images")
        if len(views) != len(files) or any(v not in VIEWS for v in views) or len(set(views)) != len(views):
            raise HTTPException(400, f"each image needs its own view, one of {', '.join(VIEWS)}")
        if len(files) > 1 and "front" not in views:
            raise HTTPException(400, "one image must be the front")
        inp = root / "inputs"
        new = root / "inputs.new"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        out = {}
        for f, v in zip(files, views):
            ext = Path(f.filename or "").suffix.lower()
            if ext not in IMAGE_EXT:
                shutil.rmtree(new, ignore_errors=True)
                raise HTTPException(400, f"{f.filename}: use PNG, JPEG, WebP, BMP or TIFF")
            name = f"{v}{ext}"  # the view in the file name tells the ingest stage which view it is
            (new / name).write_bytes(await f.read())
            out[v] = name
        shutil.rmtree(inp, ignore_errors=True)
        new.rename(inp)
        return out

    @app.post("/api/projects")
    async def create(files: list[UploadFile] = File(...), views: list[str] = Form(...),
                     name: str = Form("")) -> dict:
        nm = name.strip() or "Object"
        pid = eng.new_id(nm)
        root = eng.projects_dir / pid
        root.mkdir(parents=True)
        try:
            imgs = await _store_images(root, files, views)
        except HTTPException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        p = Project(id=pid, name=nm, created=time.time(), images=imgs)
        eng.save(p)
        eng.warm(len(imgs), p.settings.generator)
        return p.model_dump()

    @app.get("/api/projects/{pid}")
    def get(pid: str) -> dict:
        p = eng.load(pid)
        run = eng.last.get(pid)
        return {**p.model_dump(), "running": bool(run and not run.done)}

    @app.patch("/api/projects/{pid}")
    def patch(pid: str, body: Patch) -> dict:
        p = eng.load(pid)
        if body.name is not None and body.name.strip():
            p.name = body.name.strip()[:80]
        if body.size is not None:
            p.size = body.size.strip()
        if body.settings is not None:
            p.settings = body.settings
        eng.save(p)
        return p.model_dump()

    @app.post("/api/projects/{pid}/images")
    async def images(pid: str, files: list[UploadFile] = File(...), views: list[str] = Form(...)) -> dict:
        p = eng.load(pid)
        if eng.busy() and eng.current and eng.current.project == pid:
            raise HTTPException(409, "this project is running")
        p.images = await _store_images(eng.root(pid), files, views)
        eng.save(p)
        eng.warm(len(p.images), p.settings.generator)
        return p.model_dump()

    @app.post("/api/projects/{pid}/run")
    def run(pid: str, body: RunBody = Body(default_factory=RunBody)) -> dict:
        p = eng.load(pid)
        if not p.images:
            raise HTTPException(400, "add images first")
        if not p.size:
            raise HTTPException(400, "say how big the object is, e.g. '90 cm tall'")
        try:
            parse_size(p.size)
        except SizeError as e:
            raise HTTPException(400, str(e)) from None
        r = eng.start(p, body.stop_after)
        return {"run": r.id}

    @app.post("/api/cancel")
    def cancel() -> dict:
        return {"message": eng.cancel()}

    @app.get("/api/projects/{pid}/events")
    async def events(pid: str, since: int = 0) -> StreamingResponse:
        eng.root(pid)

        async def gen():
            i = since
            idle = 0.0
            while True:
                run = eng.last.get(pid)
                if run is None:
                    yield f"event: idle\ndata: {{}}\n\n"
                    return
                while i < len(run.events):
                    yield f"id: {i + 1}\ndata: {json.dumps(run.events[i])}\n\n"
                    i += 1
                    idle = 0.0
                if run.done and i >= len(run.events):
                    yield "event: end\ndata: {}\n\n"
                    return
                await asyncio.sleep(0.25)
                idle += 0.25
                if idle >= 15:
                    yield ": keep-alive\n\n"
                    idle = 0.0

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/projects/{pid}/result")
    def result(pid: str) -> JSONResponse:
        return JSONResponse(result_of(pid, eng.root(pid)))  # null until a run has finished

    @app.get("/api/projects/{pid}/file/{stage}/{name}")
    def file(pid: str, stage: str, name: str) -> FileResponse:
        root = eng.root(pid)
        if stage in ("inputs", "out"):
            d = root / stage
        else:
            d = eng.live_dir(pid, stage)  # a stage the current run already finished (the shape preview)
            if d is None:
                rep = _report(root)
                s = (rep or {}).get("stages", {}).get(stage)
                if not s:
                    raise HTTPException(404, "no such stage result")
                d = Path(s["dir"])
        f = (d / name).resolve()
        if f.parent != d.resolve() or not f.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(f, headers={"Cache-Control": "no-cache"})

    @app.get("/api/projects/{pid}/preview")
    def preview(pid: str) -> FileResponse:
        f = eng.live_preview(pid)
        if f is None or not f.is_file():
            raise HTTPException(404, "no preview yet")
        return FileResponse(f, media_type="model/gltf-binary", headers={"Cache-Control": "no-cache"})

    @app.get("/api/projects/{pid}/quads")
    def quads(pid: str) -> JSONResponse:
        rep = _report(eng.root(pid)) or {}
        s = rep.get("stages", {}).get("retopo")
        if not s:
            raise HTTPException(404, "no quad mesh yet")
        files, _, _ = _stage_files(Path(s["dir"]))
        f = Path(s["dir"]) / files.get("mesh", "quads.obj")
        if not f.is_file():
            raise HTTPException(404, "no quad mesh yet")
        return JSONResponse(quad_edges(f))

    @app.post("/api/projects/{pid}/save")
    def save(pid: str, body: SaveBody) -> dict:
        p = eng.load(pid)
        root = eng.root(pid)
        rep = _report(root)
        if not rep or not rep.get("files"):
            raise HTTPException(400, "nothing exported yet; generate first")
        dest = Path(body.folder).expanduser() if body.folder else default_export_dir(p.name)
        if not dest.is_absolute():
            raise HTTPException(400, "give a full folder path, e.g. D:\\Exports\\chair")
        try:
            dest.mkdir(parents=True, exist_ok=True)
            saved = []
            for f in rep["files"]:
                src = root / "out" / Path(f).name
                ext = src.suffix.lower().lstrip(".")
                fmt = "obj" if ext == "mtl" else ext
                if body.formats is not None and fmt in FORMATS and fmt not in body.formats:
                    continue
                if src.is_file():
                    shutil.copy2(src, dest / src.name)
                    saved.append(str(dest / src.name))
        except OSError as e:
            raise HTTPException(400, f"can't write to {dest}: {e.strerror or e}") from None
        return {"folder": str(dest), "files": saved}

    @app.post("/api/projects/{pid}/open")
    def open_folder(pid: str, body: OpenBody) -> dict:
        eng.root(pid)
        d = Path(body.folder)
        if not d.is_dir():
            raise HTTPException(404, "folder not found")
        _open_folder(d)
        return {"ok": True}

    @app.get("/api/default-folder/{pid}")
    def default_folder(pid: str) -> dict:
        return {"folder": str(default_export_dir(eng.load(pid).name))}

    # The built UI (ui/dist). During development `npm run dev` serves it instead and proxies /api here.
    ui = ui_dir or _find_ui()
    if ui is not None:
        from fastapi.staticfiles import StaticFiles

        app.mount("/assets", StaticFiles(directory=ui / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path == "api" or path.startswith("api/"):
                raise HTTPException(404, "no such API route")
            f = (ui / path).resolve()
            if path and f.is_file() and ui.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(ui / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def _find_ui() -> Path | None:
    env = os.environ.get("I23D_UI")
    cands = [Path(env)] if env else []
    cands.append(Path(__file__).resolve().parents[2] / "ui" / "dist")  # repo checkout
    for c in cands:
        if (c / "index.html").is_file():
            return c
    return None
