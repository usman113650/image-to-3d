# App (M8)

**What.** A local web app over the engine. `i23d app` starts a server on `127.0.0.1:8723` (`engine/i23d/server.py`,
FastAPI) and opens the browser. The UI (`ui/`, React + three.js) is a guided flow:

1. **Images**: drop 1 to 4 photos; each goes to a view slot (front, right, back, left) by its file name or in order.
2. **Size & target**: real size in words, target (mobile / PC / hero), surface (hard / organic), material preset.
   Advanced: shape model, seed, quad count, texel density, de-lighting, LODs, collision.
3. **Generate**: every stage live, with progress, time and a one-line result; cancel (a second click ends the worker).
4. **Review**: 3D view in Textured / Clay (with the baked normal map) / Wireframe (the real quads) / UV checker, LOD0–3,
   collision overlay, a grid in 10 cm cells, the numbers that matter, the engine's warnings with fixes, every map.
5. **Export**: pick GLB / FBX / OBJ, LODs, collision; save to a folder and open it.

**Why this way.** The engine already runs every job in a worker process with JSON events (M3), so the server only
keeps projects on disk and streams those events (server-sent events). One run at a time, like the GPU. The viewer
renders only when something changes, so it leaves the GPU to the engine. A web UI is quick to build and Claude can
check every screen with Playwright (`ui/scripts/screens.cjs`).

**Where things are.** Projects: `<I23D_HOME>/projects/<id>/` (`inputs/`, `project.json`, `out/`); the stage cache is
shared with the CLI. Saved files go to `D:\i23d_exports\<name>` by default.

**Run it.**
```
uv pip install -c C:\i23d\constraints.txt -e engine[app]   # fastapi, uvicorn, python-multipart
cd ui && npm ci && npm run build && cd ..                     # once, and after UI changes
i23d app                                                      # or: npm run dev in ui/ with `i23d app --no-browser`
```

**Current number.** On the PC (2026-12-04) the whole flow ran in the browser with no console errors:
armchair, 4 photos, 738 s wall time; bust, 1 photo, 375 s. Model loading is about 60 % of the generate
stage, and collision is the next slowest (143 s on the armchair), both M9 targets; M9 brought the mean to 264 s per asset ([speed](speed.md)). Screens: `docs/app/armchair/`,
`docs/app/bust/` (made by `ui/scripts/screens.cjs`).
