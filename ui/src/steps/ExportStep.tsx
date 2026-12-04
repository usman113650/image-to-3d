import { useEffect, useState } from "react";
import { api, Info, Project, Result } from "../api";
import { Icon, Spinner } from "../icons";

const FORMATS: { id: string; title: string; sub: string }[] = [
  { id: "glb", title: "GLB", sub: "glTF binary, textures inside. Godot, Unity (glTFast), web, Blender" },
  { id: "fbx", title: "FBX", sub: "Unreal, Unity, Maya, 3ds Max. Textures next to it" },
  { id: "obj", title: "OBJ", sub: "Any 3D program; keeps the quads. Material in .mtl" },
];

function group(name: string) {
  if (name.includes("_collision")) return "Collision";
  if (/_LOD\d/.test(name)) return "Levels of detail";
  if (/\.(png|jpg)$/.test(name)) return "Textures";
  return "Model";
}

export default function ExportStep({ info: _info, project, result, notify, onRerun, onBack, onError }: {
  info: Info;
  project: Project;
  result: Result;
  notify: (m: string) => void;
  onRerun: (p: Project) => void;
  onBack: () => void;
  onError: (e: string) => void;
}) {
  const made = new Set(Object.keys(result.files).map((n) => n.split(".").pop()!).filter((x) => ["glb", "fbx", "obj"].includes(x)));
  const [formats, setFormats] = useState<string[]>(() => {
    const want = project.settings.formats.filter((f) => made.has(f));
    return want.length ? want : [...made];
  });
  const [lods, setLods] = useState(project.settings.lods);
  const [coll, setColl] = useState(project.settings.collision);
  const [folder, setFolder] = useState("");
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState<{ folder: string; files: string[] } | null>(null);

  useEffect(() => {
    api.defaultFolder(project.id).then((r) => setFolder((f) => f || r.folder)).catch(() => {});
  }, [project.id]);

  const toggle = (f: string) => setFormats((o) => (o.includes(f) ? o.filter((x) => x !== f) : [...o, f]));
  const needRun = formats.some((f) => !made.has(f)) || lods !== project.settings.lods || coll !== project.settings.collision;
  const shown = Object.keys(result.files).filter((n) => {
    const ext = n.split(".").pop()!;
    if (["glb", "fbx", "obj", "mtl"].includes(ext) && !formats.includes(ext === "mtl" ? "obj" : ext)) return false;
    return true;
  });
  const groups = ["Model", "Levels of detail", "Collision", "Textures"].map((g) => [g, shown.filter((n) => group(n) === g)] as const)
    .filter(([, l]) => l.length);

  const go = async () => {
    setBusy(true);
    setSaved(null);
    try {
      if (needRun) {
        const p = await api.patch(project.id, { settings: { ...project.settings, formats, lods, collision: coll } });
        await api.run(p.id);
        onRerun(await api.project(p.id));
        return;
      }
      const r = await api.save(project.id, folder, formats);
      setSaved(r);
      notify(`Saved ${r.files.length} files`);
    } catch (e) {
      onError(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Export</h1>
          <p className="muted">Every file was checked: the .glb with the Khronos glTF validator, and each file re-imported in Blender.</p>
        </div>
      </div>

      <section className="col">
        <h3>Formats</h3>
        <div className="options three">
          {FORMATS.map((f) => (
            <button key={f.id} className={`option ${formats.includes(f.id) ? "on" : ""}`} onClick={() => toggle(f.id)}>
              <span className="option-title">
                <input type="checkbox" readOnly checked={formats.includes(f.id)} style={{ accentColor: "var(--accent)" }} />
                {f.title}
                {made.has(f.id) ? <span className="badge ok">ready</span> : <span className="badge">will be made</span>}
              </span>
              <span className="option-sub">{f.sub}</span>
            </button>
          ))}
        </div>
        <div className="row" style={{ gap: 24 }}>
          <label className="check"><input type="checkbox" checked={lods} onChange={(e) => setLods(e.target.checked)} /> Levels of detail (LOD1–3)</label>
          <label className="check"><input type="checkbox" checked={coll} onChange={(e) => setColl(e.target.checked)} /> Collision shapes (UCX_)</label>
        </div>
      </section>

      <section className="card col">
        <div className="field">
          <label htmlFor="folder">Save to folder</label>
          <div className="row">
            <input id="folder" className="input grow mono" value={folder} onChange={(e) => setFolder(e.target.value)} spellCheck={false} />
            <button className="btn primary" style={{ height: 40 }} disabled={busy || !formats.length || (!needRun && !folder.trim())} onClick={go}>
              {busy ? <Spinner /> : <Icon name={needRun ? "bolt" : "download"} />} {needRun ? "Make the files" : "Save files"}
            </button>
          </div>
          <span className="faint small">Existing files with the same names are replaced.</span>
        </div>
        {saved && (
          <div className="note ok">
            <span className="icon"><Icon name="check" /></span>
            <span className="grow">Saved {saved.files.length} files to <span className="mono">{saved.folder}</span></span>
            <button className="btn sm" onClick={() => api.open(project.id, saved.folder).catch((e) => onError(String(e)))}>
              <Icon name="folder" size={15} /> Open folder
            </button>
          </div>
        )}
      </section>

      {needRun ? (
        <div className="note">
          <span className="icon"><Icon name="info" /></span>
          The files for your new choices are made first (about a minute, the rest is reused), then you come back here to save.
        </div>
      ) : (
        <section className="col">
          <h3>Files ({shown.length})</h3>
          <div className="files">
            {groups.map(([g, list]) => (
              <div key={g}>
                <div className="file-group">{g}</div>
                {list.map((n) => (
                  <div key={n} className="file-row">
                    <span className="mono">{n}</span>
                    <a href={result.files[n]} download={n}>Download</a>
                  </div>
                ))}
              </div>
            ))}
          </div>
        </section>
      )}

      <div className="footer-bar">
        <button className="btn ghost" onClick={onBack}><Icon name="back" /> Review</button>
      </div>
    </div>
  );
}
