import { useEffect, useRef, useState } from "react";
import { api, Project, QualityFlag, Result } from "../api";
import { Icon } from "../icons";
import { Mode, ViewerCore } from "../viewer3d";

const MODES: { id: Mode; label: string; tip: string }[] = [
  { id: "textured", label: "Textured", tip: "PBR textures as a game engine shows them" },
  { id: "clay", label: "Clay", tip: "Grey with the baked normal map: shows the shape and the bake" },
  { id: "quads", label: "Wireframe", tip: "The quad topology (LOD0) or triangles (LOD1+)" },
  { id: "uv", label: "UV checker", tip: "Even, square checks mean even texel density and little stretch" },
];

const MAP_NAMES: Record<string, string> = {
  basecolor: "Base colour", normal: "Normal", orm: "ORM", roughness: "Roughness", metallic: "Metallic", ao: "AO", uv_layout: "UV layout",
};

const STAGE_NAMES: Record<string, string> = {
  ingest: "Images", prepare: "Cut-out", generate: "Shape", scale: "Size", retopo: "Quads", uv: "UVs", bake: "Bake",
  materials: "Textures", lods: "LODs", collision: "Collision", export: "Export",
};

type M = Record<string, number | string | boolean | null>;
const num = (v: unknown, d = 0) => (typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: d }) : "–");

export default function ReviewStep({ project, result, presets, onNext, onSettings, onRerun, onError }: {
  project: Project;
  result: Result;
  presets: string[];
  onNext: () => void;
  onSettings: () => void;
  onRerun: (p: Project) => void;
  onError: (e: string) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const core = useRef<ViewerCore | null>(null);
  const [mode, setMode] = useState<Mode>("textured");
  const [lod, setLod] = useState(0);
  const [tris, setTris] = useState<number | null>(null);
  const [coll, setColl] = useState(false);
  const [grid, setGrid] = useState(true);
  const [msg, setMsg] = useState<string | null>("Loading model…");
  const [zoom, setZoom] = useState<[string, string] | null>(null);
  const [cell, setCell] = useState(0.1);
  const [allNotes, setAllNotes] = useState(false);
  const [accepted, setAccepted] = useState<Set<number>>(new Set());
  const [busy, setBusy] = useState(false);
  const regions = result.regions ?? [];
  const [parts, setParts] = useState<(string | null)[]>(regions.map((r) => r.preset));
  useEffect(() => setParts((result.regions ?? []).map((r) => r.preset)), [result.regions]);
  const partsChanged = parts.some((p, i) => p !== (regions[i]?.preset ?? null));

  const urls = [result.model, ...result.lods].filter(Boolean) as string[];

  useEffect(() => {
    const c = new ViewerCore(host.current!);
    core.current = c;
    (window as unknown as { i23dViewer: ViewerCore }).i23dViewer = c; // for screenshots and debugging
    return () => {
      c.dispose();
      core.current = null;
    };
  }, []);

  useEffect(() => {
    const c = core.current;
    if (!c || !urls[0]) return;
    setMsg("Loading model…");
    c.show(urls[0], true)
      .then((t) => {
        setTris(t);
        setMsg(null);
        c.setGrid(grid);
        setCell(c.gridCell());
        document.body.dataset.viewerReady = "1";
      })
      .catch((e) => setMsg(`Couldn't load the model: ${e.message ?? e}`));
    api.quads(project.id).then((q) => c.setQuads(q.positions, q.edges)).catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result.model, project.id]);

  useEffect(() => {
    const c = core.current;
    if (!c || !urls[lod]) return;
    c.show(urls[lod], false).then(setTris).catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lod]);

  useEffect(() => core.current?.setMode(mode, lod > 0), [mode, lod]);
  useEffect(() => { core.current?.setCollision(coll ? result.collision : null); }, [coll, result.collision]);
  useEffect(() => core.current?.setGrid(grid), [grid]);

  const st = result.stages;
  const m = (s: string): M => (st[s]?.metrics ?? {}) as M;
  const sc = m("scale"), rt = m("retopo"), uv = m("uv"), bk = m("bake"), ex = m("export"), mt = m("materials");
  const lodTris = [ex.lod0_tris, m("lods").lod1_tris, m("lods").lod2_tris, m("lods").lod3_tris];
  const flags = (result.quality ?? []).map((f, i) => ({ ...f, i })).filter((f) => !accepted.has(f.i));
  // a fallback's own warning is already a quality flag; don't list it twice
  const warnings = Object.entries(st).flatMap(([sid, s]) => s.warnings.filter((w) => !w.code.startsWith("fallback_")).map((w) => ({ ...w, sid })));

  // Parts: each colour region's material preset becomes params.materials.region_presets and the job runs
  // again (only the textures and later steps are redone).
  const applyParts = async () => {
    setBusy(true);
    try {
      const s = project.settings;
      const params = { ...s.params, materials: { ...(s.params.materials ?? {}), region_presets: parts } };
      const p = await api.patch(project.id, { settings: { ...s, params } });
      await api.run(p.id);
      onRerun(await api.project(p.id));
    } catch (e) {
      onError(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  };

  // "Retry with ...": the stage's next rung becomes this project's setting for it, and the job runs again
  // (earlier steps come from the cache).
  const retry = async (f: QualityFlag) => {
    if (!f.retry) return;
    setBusy(true);
    try {
      const s = project.settings;
      const params = { ...s.params, [f.stage]: { ...(s.params[f.stage] ?? {}), ...f.retry.params } };
      const p = await api.patch(project.id, { settings: { ...s, params } });
      await api.run(p.id);
      onRerun(await api.project(p.id));
    } catch (e) {
      onError(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  };
  const total = Object.values(st).reduce((a, s) => a + (s.seconds ?? 0), 0);
  const cm = (v: unknown) => num(Number(v) * 100, 1);

  return (
    <div className="review">
      <div className="viewer-wrap">
        <div className="viewer-canvas" ref={host} />
        {msg && <div className="viewer-msg">{msg}</div>}

        <div className="toolbar">
          {MODES.map((x) => (
            <button key={x.id} className={`tool ${mode === x.id ? "on" : ""}`} title={x.tip} onClick={() => setMode(x.id)}>{x.label}</button>
          ))}
          <span className="toolbar-sep" />
          <button className="tool" title="Reset the camera" onClick={() => core.current?.fit()}><Icon name="reset" size={15} /></button>
        </div>

        <div className="viewer-corner">
          {urls.length > 1 && (
            <div className="seg" title="Level of detail">
              {urls.map((_, i) => (
                <button key={i} className={lod === i ? "on" : ""} onClick={() => setLod(i)}>LOD{i}</button>
              ))}
            </div>
          )}
          <div className="pill">
            <b>{num(tris)}</b> triangles{lod === 0 && ex.lod0_quads ? <> · <b>{num(ex.lod0_quads)}</b> quads</> : null}
          </div>
        </div>

        <div className="viewer-corner-r">
          <div className="seg">
            {result.collision && <button className={coll ? "on" : ""} onClick={() => setColl(!coll)}>Collision</button>}
            <button className={grid ? "on" : ""} onClick={() => setGrid(!grid)}>Grid {cell >= 1 ? "1 m" : cell >= 0.1 ? "10 cm" : "1 cm"}</button>
          </div>
        </div>
      </div>

      <aside className="side">
        <div className="col" style={{ gap: 4 }}>
          <h2>{project.name}</h2>
          <span className="muted small">
            {cm(sc.width_m)} × {cm(sc.height_m)} × {cm(sc.depth_m)} cm (w × h × d) · {Math.round(total)} s of engine time
          </span>
        </div>

        <div className="stats">
          <div className="stat"><div className="k">Quads</div><div className="v">{num(rt.faces)}</div><div className="s">{num(rt.quad_pct, 1)}% quads · {num(rt.irregular_pct, 1)}% irregular</div></div>
          <div className="stat"><div className="k">Shape fit</div><div className="v">{num(rt.dist_p99_pct, 2)}%</div><div className="s">p99 distance to the scan</div></div>
          <div className="stat"><div className="k">Texture</div><div className="v">{num(uv.res)} px</div><div className="s">{num(uv.px_per_m)} px/m</div></div>
          <div className="stat"><div className="k">UV fill</div><div className="v">{num(Number(uv.coverage) * 100)}%</div><div className="s">{num(uv.islands)} islands · {num(uv.flipped)} flipped</div></div>
          <div className="stat"><div className="k">Bake</div><div className="v">{num(bk.shading_err, 2)}%</div><div className="s">shading error</div></div>
          <div className="stat"><div className="k">Colour</div><div className="v">{num(Number(mt.colour_err) * 100, 2)}%</div><div className="s">error vs photos</div></div>
          <div className="stat" style={{ gridColumn: "span 2" }}>
            <div className="k">LODs (triangles)</div>
            <div className="v" style={{ fontSize: 13.5 }}>{lodTris.filter((x) => x != null).map((x) => num(x)).join(" → ")}</div>
            <div className="s">{result.collision ? `${num(m("collision").hulls)} collision pieces` : "no collision"} · {num(ex.validator_errors)} glTF validator errors</div>
          </div>
        </div>

        {flags.length > 0 && (
          <div className="col quality" style={{ gap: 8 }}>
            <h3>Quality ({flags.length})</h3>
            <span className="muted small">The asset was made, with these compromises. They are listed in quality.md next to the exported files.</span>
            {flags.map((f) => (
              <div key={f.i} className={`quality-item ${f.kind}`}>
                <div className="row" style={{ gap: 6, alignItems: "baseline" }}>
                  <span className={`badge ${f.kind === "gate" ? "warn" : "accent"}`}>{f.kind === "gate" ? "Check missed" : "Fallback"}</span>
                  <b>{STAGE_NAMES[f.stage] ?? f.stage}</b>
                </div>
                <span>{f.message.replace(/^[^:]*: /, "")}</span>
                {f.fix && <span className="fix">Try: {f.fix}</span>}
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <button className="btn sm" onClick={() => setAccepted(new Set([...accepted, f.i]))} title="Keep the asset as it is">Continue anyway</button>
                  {f.retry && (
                    <button className="btn sm primary" disabled={busy} onClick={() => retry(f)}
                      title={`Run again with ${JSON.stringify(f.retry.params)}`}>Retry with {f.retry.name}</button>
                  )}
                  <button className="btn sm ghost" onClick={onSettings}>Change settings</button>
                </div>
              </div>
            ))}
          </div>
        )}

        {warnings.length > 0 && (
          <div className="col" style={{ gap: 8 }}>
            <h3>Notes ({warnings.length})</h3>
            {(allNotes ? warnings : warnings.slice(0, 3)).map((w, i) => (
              <div key={i} className="warn-item">
                <span><b>{st[w.sid] ? STAGE_NAMES[w.sid] ?? w.sid : w.sid}:</b> {w.message}</span>
                {w.fix && <span className="fix">Fix: {w.fix}</span>}
              </div>
            ))}
            {warnings.length > 3 && (
              <button className="btn ghost sm" onClick={() => setAllNotes(!allNotes)}>
                {allNotes ? "Show fewer" : `Show all ${warnings.length}`}
              </button>
            )}
          </div>
        )}

        {regions.length > 1 && (
          <div className="col" style={{ gap: 8 }}>
            <h3>Parts ({regions.length})</h3>
            <span className="muted small">
              Found by colour. Give a part its own material; the others keep {project.settings.preset ?? "the object's roughness and metal"}.
            </span>
            {st.materials?.files.regions && (
              <button className="map" style={{ width: 96 }} onClick={() => setZoom(["Parts", st.materials.files.regions])}>
                <img src={st.materials.files.regions} alt="parts" loading="lazy" />
              </button>
            )}
            {regions.map((r, i) => (
              <div key={i} className="row" style={{ gap: 8, alignItems: "center" }}>
                <span title="Colour in the parts map" style={{ width: 14, height: 14, borderRadius: 3, background: r.swatch, flex: "none" }} />
                <span title={`Part colour ${r.colour}`} style={{ width: 14, height: 14, borderRadius: 3, background: r.colour, border: "1px solid var(--line, #8884)", flex: "none" }} />
                <span className="small" style={{ width: 44 }}>{Math.round(r.share * 100)}%</span>
                <select className="input" value={parts[i] ?? ""} disabled={busy} style={{ flex: 1, padding: "4px 8px" }}
                  onChange={(e) => setParts(parts.map((p, j) => (j === i ? e.target.value || null : p)))}>
                  <option value="">Same as object</option>
                  {presets.map((p) => <option key={p} value={p}>{p}</option>)}
                </select>
              </div>
            ))}
            {partsChanged && (
              <button className="btn sm primary" disabled={busy} onClick={applyParts}
                title="Redo the textures with these materials (the shape is reused)">Apply materials</button>
            )}
          </div>
        )}

        <div className="col" style={{ gap: 8 }}>
          <h3>Maps</h3>
          <div className="maps">
            {Object.entries(result.maps).filter(([k]) => k !== "orm").map(([k, u]) => (
              <button key={k} className="map" onClick={() => setZoom([MAP_NAMES[k] ?? k, u])}>
                <img src={u} alt={k} loading="lazy" />
                <span>{MAP_NAMES[k] ?? k}</span>
              </button>
            ))}
          </div>
        </div>

        <details className="advanced">
          <summary><span className="caret"><Icon name="chevron" size={14} /></span> Every step's numbers</summary>
          <table className="metrics-table" style={{ marginTop: 10 }}>
            <tbody>
              {Object.entries(st).map(([sid, s]) => (
                <tr key={sid}>
                  <td>{sid}<div className="faint">{s.cached ? "reused" : `${num(s.seconds, 1)} s`}</div></td>
                  <td className="mono">{Object.entries(s.metrics).map(([k, v]) => `${k}=${v}`).join("  ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>

        <button className="btn primary big" onClick={onNext} style={{ marginTop: "auto" }}>
          Export <Icon name="chevron" />
        </button>
      </aside>

      {zoom && (
        <div className="lightbox" onClick={() => setZoom(null)}>
          <div className="cap">{zoom[0]} · click to close</div>
          <img src={zoom[1]} alt={zoom[0]} />
        </div>
      )}
    </div>
  );
}
