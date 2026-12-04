import { useEffect, useState } from "react";
import { api, Info, Project, Settings } from "../api";
import { Icon, Spinner } from "../icons";

const TARGETS: { id: Settings["platform"]; title: string; sub: string; meta: string }[] = [
  { id: "mobile", title: "Mobile", sub: "Light: phones, VR, many copies on screen", meta: "up to 2,500 quads · 256 px/m" },
  { id: "pc", title: "PC / console", sub: "The usual game prop seen from a few metres", meta: "up to 10,000 quads · 512 px/m" },
  { id: "hero", title: "Hero / film", sub: "Seen up close: dense mesh, sharp textures", meta: "up to 30,000 quads · 1024 px/m" },
];

const KINDS: { id: Settings["kind"]; title: string; sub: string }[] = [
  { id: "hard-surface", title: "Hard surface", sub: "Furniture, tools, devices, containers: larger, even quads" },
  { id: "organic", title: "Organic", sub: "Characters, busts, plants, food: smaller quads for curves" },
];

const EXAMPLES = ["90 cm tall", "30 cm wide", "1.2 m long", "8 in tall"];

export default function SizeStep({ info, project, hasResult, onBack, onSaved, onStart, onError }: {
  info: Info;
  project: Project;
  hasResult: boolean;
  onBack: () => void;
  onSaved: (p: Project) => void;
  onStart: (p: Project) => void;
  onError: (e: string) => void;
}) {
  const [name, setName] = useState(project.name);
  const [size, setSize] = useState(project.size);
  const [s, setS] = useState<Settings>(project.settings);
  const [parsed, setParsed] = useState<{ ok: boolean; error?: string; describe?: string } | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!size.trim()) return setParsed(null);
    const t = window.setTimeout(() => api.size(size).then(setParsed).catch(() => setParsed(null)), 250);
    return () => window.clearTimeout(t);
  }, [size]);

  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => setS((o) => ({ ...o, [k]: v }));
  const param = (stage: string, key: string) => s.params[stage]?.[key] as string | number | undefined;
  const setParam = (stage: string, key: string, v: unknown) =>
    setS((o) => {
      const st = { ...(o.params[stage] ?? {}) };
      if (v === "" || v === null || v === undefined) delete st[key];
      else st[key] = v;
      const params = { ...o.params, [stage]: st };
      if (!Object.keys(st).length) delete params[stage];
      return { ...o, params };
    });

  const save = async () => {
    const p = await api.patch(project.id, { name, size, settings: s });
    onSaved(p);
    return p;
  };

  const start = async () => {
    setBusy(true);
    try {
      const p = await save();
      await api.run(p.id);
      onStart(await api.project(p.id));
    } catch (e) {
      onError(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  };

  const nViews = Object.keys(project.images).length;
  const gens = Object.entries(info.generators).filter(([, g]) => nViews >= g.min_views);
  const presets = Object.keys(info.presets);
  const ok = parsed?.ok === true;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Size and target</h1>
          <p className="muted">The real size sets the polygon count and texture resolution, so a toy and a real car don't get the same mesh.</p>
        </div>
      </div>

      <div className="card col" style={{ gap: 18 }}>
        <div className="row wrap" style={{ alignItems: "flex-start", gap: 20 }}>
          <div className="field" style={{ flex: "2 1 320px" }}>
            <label htmlFor="size">How big is it in real life?</label>
            <input id="size" className="input big" placeholder="e.g. about 90 cm tall" value={size} autoFocus
              onChange={(e) => setSize(e.target.value)} onKeyDown={(e) => e.key === "Enter" && ok && start()} />
            <div className="row wrap" style={{ gap: 6, minHeight: 24 }}>
              {parsed === null && EXAMPLES.map((x) => (
                <button key={x} className="chip" style={{ height: 26, textTransform: "none" }} onClick={() => setSize(x)}>{x}</button>
              ))}
              {parsed?.ok && <span className="badge ok"><Icon name="check" size={12} stroke={2.6} />&nbsp;{parsed.describe}</span>}
              {parsed && !parsed.ok && <span className="small" style={{ color: "var(--warn)" }}>{parsed.error}</span>}
            </div>
          </div>
          <div className="field" style={{ flex: "1 1 200px" }}>
            <label htmlFor="name">Name</label>
            <input id="name" className="input big" value={name} onChange={(e) => setName(e.target.value)} />
            <span className="faint small">Used for the folder; the files are named asset.*</span>
          </div>
        </div>
      </div>

      <section className="col">
        <h3>Target</h3>
        <div className="options three">
          {TARGETS.map((t) => (
            <button key={t.id} className={`option ${s.platform === t.id ? "on" : ""}`} onClick={() => set("platform", t.id)}>
              <span className="option-title">{t.title}{t.id === "pc" && <span className="badge">default</span>}</span>
              <span className="option-sub">{t.sub}</span>
              <span className="option-meta">{t.meta}</span>
            </button>
          ))}
        </div>
      </section>

      <section className="col">
        <h3>Surface</h3>
        <div className="options two">
          {KINDS.map((k) => (
            <button key={k.id} className={`option ${s.kind === k.id ? "on" : ""}`} onClick={() => set("kind", k.id)}>
              <span className="option-title">{k.title}</span>
              <span className="option-sub">{k.sub}</span>
            </button>
          ))}
        </div>
      </section>

      <section className="col">
        <h3>Material</h3>
        <div className="chips">
          <button className={`chip ${!s.preset ? "on" : ""}`} onClick={() => set("preset", null)}>Plain (matte)</button>
          {presets.map((p) => (
            <button key={p} className={`chip ${s.preset === p ? "on" : ""}`} onClick={() => set("preset", p)}>{p}</button>
          ))}
        </div>
        <span className="faint small">Sets roughness and metalness. Colour always comes from your photos.</span>
      </section>

      <details className="card advanced">
        <summary><span className="caret"><Icon name="chevron" size={16} /></span> Advanced</summary>
        <div className="adv-grid">
          <div className="field">
            <label>Shape model</label>
            <select className="input" value={s.generator} onChange={(e) => set("generator", e.target.value)}>
              <option value="auto">Automatic (by number of images)</option>
              {gens.map(([k, g]) => <option key={k} value={k}>{g.title}</option>)}
            </select>
          </div>
          <div className="field">
            <label>Seed</label>
            <input className="input" type="number" min={0} value={param("generate", "seed") ?? 0}
              onChange={(e) => setParam("generate", "seed", e.target.value === "" ? "" : Number(e.target.value))} />
          </div>
          <div className="field">
            <label>Quads (blank = from size)</label>
            <input className="input" type="number" min={300} step={100} placeholder="auto" value={param("retopo", "target_quads") ?? ""}
              onChange={(e) => setParam("retopo", "target_quads", e.target.value === "" ? "" : Number(e.target.value))} />
          </div>
          <div className="field">
            <label>Texel density, px/m (blank = target)</label>
            <input className="input" type="number" min={64} step={64} placeholder="auto" value={param("uv", "px_per_m") ?? ""}
              onChange={(e) => setParam("uv", "px_per_m", e.target.value === "" ? "" : Number(e.target.value))} />
          </div>
          <div className="field">
            <label>Remove lighting from photos</label>
            <select className="input" value={(param("materials", "delight") as string) ?? "soft"}
              onChange={(e) => setParam("materials", "delight", e.target.value === "soft" ? "" : e.target.value)}>
              <option value="off">Off</option>
              <option value="soft">Soft (default)</option>
              <option value="full">Strong</option>
            </select>
          </div>
          <div className="field">
            <label>Extras</label>
            <label className="check"><input type="checkbox" checked={s.lods} onChange={(e) => set("lods", e.target.checked)} /> Levels of detail (LOD1–3)</label>
            <label className="check"><input type="checkbox" checked={s.collision} onChange={(e) => set("collision", e.target.checked)} /> Collision shapes</label>
          </div>
        </div>
      </details>

      <div className="footer-bar">
        <button className="btn ghost" onClick={async () => { await save().catch(() => {}); onBack(); }}>
          <Icon name="back" /> Images
        </button>
        <div className="row">
          {hasResult && <span className="faint small">Only the steps your changes affect run again.</span>}
          <button className="btn primary big" disabled={!ok || busy} onClick={start}>
            {busy ? <Spinner /> : <Icon name="bolt" />} {hasResult ? "Generate again" : "Generate"}
          </button>
        </div>
      </div>
    </div>
  );
}
