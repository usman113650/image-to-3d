import { useEffect, useState } from "react";
import { api, Project } from "../api";
import { Icon } from "../icons";

const FLOW = ["Images", "Size & target", "Generate", "Review", "Export"];

function ago(t: number) {
  const s = Date.now() / 1000 - t;
  if (s < 90) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(t * 1000).toLocaleDateString();
}

export function StatusBadge({ p }: { p: Project }) {
  const st = p.run?.status;
  if (st === "done") return <span className="badge ok">Ready</span>;
  if (st === "running") return <span className="badge accent">Generating</span>;
  if (st === "failed") return <span className="badge bad">Failed</span>;
  if (st === "cancelled") return <span className="badge">Stopped</span>;
  return <span className="badge">Draft</span>;
}

export default function Home({ onNew, onOpen }: { onNew: () => void; onOpen: (p: Project) => void }) {
  const [projects, setProjects] = useState<Project[] | null>(null);

  useEffect(() => {
    api.projects().then(setProjects).catch(() => setProjects([]));
  }, []);

  return (
    <div className="page">
      <section className="hero">
        <div>
          <h1>Turn photos of an object into a game-ready 3D asset</h1>
          <p className="muted">
            Clean quads sized to the real object, packed UVs, baked normal and AO maps and PBR textures, exported
            as GLB, FBX or OBJ with LODs and collision. Everything runs on this PC.
          </p>
          <div className="flow">
            {FLOW.map((f, i) => (
              <span key={f} className="badge">{i + 1}. {f}</span>
            ))}
          </div>
        </div>
        <button className="btn primary big" onClick={onNew}>
          <Icon name="plus" /> New object
        </button>
      </section>

      <section className="col">
        <h3>Recent</h3>
        {projects === null && <p className="muted">Loading…</p>}
        {projects?.length === 0 && (
          <div className="note">
            <span className="icon"><Icon name="info" /></span>
            Nothing yet. Start with “New object” and drop in one to four photos.
          </div>
        )}
        <div className="recent">
          {projects?.map((p) => (
            <button key={p.id} className="recent-card" onClick={() => onOpen(p)}>
              {p.thumb ? <img src={p.thumb} alt="" /> : <div className="ph" />}
              <div className="body">
                <div className="grow">
                  <div className="name">{p.name}</div>
                  <div className="faint small">{p.size || "no size"} · {ago(p.created)}</div>
                </div>
                <StatusBadge p={p} />
              </div>
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
