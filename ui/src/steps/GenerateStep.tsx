import { useEffect, useRef, useState } from "react";
import { api, EngineEvent, follow, Info, Project } from "../api";
import { Icon, Spinner } from "../icons";
import ShapePreview from "./ShapePreview";

type Status = "pending" | "running" | "done" | "failed";
interface Row {
  status: Status;
  cached?: boolean;
  seconds?: number;
  message?: string;
  fraction?: number;
  summary?: string;
  flagged?: boolean; // fell back, or missed a check (shown in the review)
}

// Rough share of the total time each stage takes on the GTX 1070, for the overall bar only.
const WEIGHT: Record<string, number> = {
  ingest: 1, prepare: 3, generate: 30, scale: 1, retopo: 15, uv: 8, bake: 15, materials: 10, lods: 4, collision: 6, export: 10,
};

function summary(stage: string, m: Record<string, unknown> = {}): string {
  const n = (v: unknown, d = 0) => (typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: d }) : "–");
  switch (stage) {
    case "ingest": return `${n(m.images)} image(s), ${n(m.min_side_px)} px`;
    case "generate": return `${n(m.faces)} triangles from ${m.model}`;
    case "scale": return `${n(Number(m.width_m) * 100, 1)} × ${n(Number(m.height_m) * 100, 1)} × ${n(Number(m.depth_m) * 100, 1)} cm`;
    case "retopo": return `${n(m.faces)} quads, ${n(m.quad_pct, 1)}% quads, fit ${n(m.dist_p99_pct, 2)}%`;
    case "uv": return `${n(m.islands)} islands, ${n(m.res)} px, ${n(Number(m.coverage) * 100)}% fill`;
    case "bake": return `${n(m.res)} px maps, shading error ${n(m.shading_err, 2)}%`;
    case "materials": return `colour error ${n(Number(m.colour_err) * 100, 2)}%`;
    case "lods": return `${n(m.lods)} LODs`;
    case "collision": return `${n(m.hulls)} convex pieces`;
    case "export": return `${n(m.files)} files, ${n(m.validator_errors)} validator errors`;
    default: return "";
  }
}

function fmt(s: number) {
  const m = Math.floor(s / 60);
  return m ? `${m} min ${Math.round(s % 60)} s` : `${s.toFixed(s < 10 ? 1 : 0)} s`;
}

export default function GenerateStep({ info, project, onDone, onRefresh, onBack, onError }: {
  info: Info;
  project: Project;
  onDone: () => void;
  onRefresh: () => void;
  onBack: () => void;
  onError: (e: string) => void;
}) {
  const allStages = info.stages.map((s) => s.id);
  const [order, setOrder] = useState<string[]>(allStages);
  const [rows, setRows] = useState<Record<string, Row>>({});
  const [final, setFinal] = useState<EngineEvent | null>(null);
  const [now, setNow] = useState(Date.now() / 1000);
  const [stopping, setStopping] = useState(false);
  const [rough, setRough] = useState(0); // count of rough-shape previews received this run
  const doneRef = useRef(onDone);
  doneRef.current = onDone;

  const runId = project.run?.id;
  useEffect(() => {
    setRows({});
    setFinal(null);
    setStopping(false);
    setRough(0);
    const f = follow(project.id, (e) => {
      if (e.type === "job_start") {
        setOrder(e.stages ?? allStages);
        setRows({});
      } else if (e.type === "stage_start" && e.stage) {
        setRows((r) => ({ ...r, [e.stage!]: { status: "running", fraction: 0 } }));
      } else if (e.type === "progress" && e.stage) {
        // a progress event can arrive after the stage finished (seen in the R1 runs): ignore it then
        setRows((r) => (r[e.stage!]?.status === "done" ? r
          : { ...r, [e.stage!]: { ...r[e.stage!], status: "running", fraction: e.fraction, message: e.message } }));
      } else if (e.type === "preview") {
        setRough((n) => n + 1);
      } else if (e.type === "fallback" && e.stage) {
        setRows((r) => ({ ...r, [e.stage!]: { ...r[e.stage!], status: "running", fraction: 0, message: `${e.error}; trying ${e.next} instead` } }));
      } else if (e.type === "stage_done" && e.stage) {
        const s = summary(e.stage!, e.metrics);
        setRows((r) => ({ ...r, [e.stage!]: { status: "done", cached: e.cached, seconds: e.seconds,
          summary: e.rung ? `Used the fallback: ${e.rung}${s ? ` · ${s}` : ""}` : s } }));
      } else if (e.type === "quality" && e.stage) {
        setRows((r) => ({ ...r, [e.stage!]: { ...r[e.stage!], flagged: true } }));
      } else if (e.type === "job_failed") {
        if (e.stage) setRows((r) => ({ ...r, [e.stage!]: { ...r[e.stage!], status: "failed" } }));
        setFinal(e);
      } else if (e.type === "job_done") {
        setFinal(e);
      }
    });
    f.done.then(() => {
      onRefresh();
    });
    return f.close;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.id, runId]);

  useEffect(() => {
    if (final?.type === "job_done") {
      const t = window.setTimeout(() => doneRef.current(), 900);
      return () => window.clearTimeout(t);
    }
  }, [final]);

  const running = !final && project.run?.status === "running";
  useEffect(() => {
    if (!running) return;
    const t = window.setInterval(() => setNow(Date.now() / 1000), 500);
    return () => window.clearInterval(t);
  }, [running]);

  const title = (id: string) => info.stages.find((s) => s.id === id)?.title ?? id;
  const total = order.reduce((a, s) => a + (WEIGHT[s] ?? 5), 0);
  const doneW = order.reduce((a, s) => {
    const r = rows[s];
    if (!r) return a;
    if (r.status === "done") return a + (WEIGHT[s] ?? 5);
    return a + (WEIGHT[s] ?? 5) * (r.fraction ?? 0);
  }, 0);
  const pct = final?.type === "job_done" ? 100 : Math.round((100 * doneW) / Math.max(total, 1));
  const started = project.run?.started ?? now;
  const elapsed = running ? now - started : project.run?.seconds ?? 0;
  const current = order.find((s) => rows[s]?.status === "running");
  const failed = final?.type === "job_failed" || (!running && !final && project.run?.status === "failed");
  const cancelled = (final?.error ?? project.run?.error) === "cancelled";
  const noLog = !running && !final && Object.keys(rows).length === 0;

  const cancel = async () => {
    setStopping(true);
    try {
      await api.cancel();
    } catch (e) {
      onError(String(e));
    }
  };
  const retry = async () => {
    try {
      await api.run(project.id);
      onRefresh();
    } catch (e) {
      onError(String((e as Error).message ?? e));
    }
  };

  const R = 26, C = 2 * Math.PI * R;
  return (
    <div className="page">
      <div className="card run-head">
        <svg className="ring" viewBox="0 0 64 64">
          <circle cx="32" cy="32" r={R} fill="none" stroke="var(--raise)" strokeWidth="6" />
          <circle cx="32" cy="32" r={R} fill="none" stroke={failed ? "var(--bad)" : pct === 100 ? "var(--ok)" : "var(--accent)"}
            strokeWidth="6" strokeLinecap="round" strokeDasharray={`${(C * pct) / 100} ${C}`} transform="rotate(-90 32 32)"
            style={{ transition: "stroke-dasharray .3s" }} />
          <text x="32" y="37" textAnchor="middle" fontSize="15" fontWeight="650" fill="var(--text)">{pct}%</text>
        </svg>
        <div className="grow col" style={{ gap: 4 }}>
          <h2>
            {final?.type === "job_done" ? "Done. Opening the review…"
              : cancelled ? "Stopped"
              : failed ? "Something went wrong"
              : noLog && project.run?.status === "done" ? "Finished"
              : current ? `${title(current)}…` : "Starting…"}
          </h2>
          <div className="muted small">
            {current && rows[current]?.message ? rows[current].message : `Elapsed ${fmt(elapsed)}`}
            {current && rows[current]?.message ? ` · ${fmt(elapsed)}` : ""}
          </div>
        </div>
        {running && (
          <button className="btn danger" onClick={cancel} title={stopping ? "Click again to stop at once" : "Stop after the current step"}>
            <Icon name="stop" size={16} /> {stopping ? "Stop now" : "Cancel"}
          </button>
        )}
        {!running && (failed || cancelled) && (
          <div className="row">
            <button className="btn" onClick={onBack}><Icon name="back" /> Settings</button>
            <button className="btn primary" onClick={retry}><Icon name="reset" size={16} /> Try again</button>
          </div>
        )}
        {!running && !failed && !cancelled && noLog && project.run?.status === "done" && (
          <button className="btn primary" onClick={onDone}>Review <Icon name="chevron" /></button>
        )}
      </div>

      {(failed && !cancelled) && (final?.error || project.run?.error) && (
        <div className="note bad">
          <span className="icon"><Icon name="warn" /></span>
          <div className="col" style={{ gap: 4 }}>
            <b>{title(final?.stage ?? project.run?.stage ?? "") || "Run"}: {final?.error ?? project.run?.error}</b>
            {(final?.fix ?? project.run?.fix) && <span className="muted">Fix: {final?.fix ?? project.run?.fix}</span>}
          </div>
        </div>
      )}

      {rows.scale?.status === "done" && !failed ? (
        <ShapePreview key={`${runId}-final`} url={`/api/projects/${project.id}/file/scale/scaled.glb?run=${runId}`} />
      ) : rough > 0 && !failed ? (
        <ShapePreview key={`${runId}-rough`} rough url={`/api/projects/${project.id}/preview?run=${runId}&n=${rough}`} />
      ) : null}

      <div className="card" style={{ padding: "6px 18px" }}>
        <div className="stage-list">
          {order.map((s) => {
            const r = rows[s] ?? { status: "pending" as Status };
            return (
              <div key={s} className={`stage-row ${r.status} ${r.flagged ? "flagged" : ""}`}>
                <span className={`dot ${r.status === "running" ? "" : r.status}`} style={r.status === "running" ? { color: "var(--accent)" } : undefined}>
                  {r.status === "running" ? <Spinner size={20} /> : r.status === "done" ? <Icon name="check" size={14} stroke={2.6} />
                    : r.status === "failed" ? <Icon name="x" size={13} stroke={2.6} /> : null}
                </span>
                <div style={{ minWidth: 0 }}>
                  <div className="title">{title(s)}{r.flagged && <span className="badge warn" style={{ marginLeft: 8 }}>check in review</span>}</div>
                  {r.status === "running" && (
                    <div className="col" style={{ gap: 6, marginTop: 4 }}>
                      {r.message && <div className="msg">{r.message}</div>}
                      <div className="bar" style={{ maxWidth: 360 }}><div style={{ width: `${Math.round(100 * (r.fraction ?? 0))}%` }} /></div>
                    </div>
                  )}
                  {r.status === "done" && r.summary && <div className="msg">{r.summary}</div>}
                </div>
                <span className="time">
                  {r.status === "done" ? (r.cached ? "reused" : fmt(r.seconds ?? 0)) : ""}
                </span>
              </div>
            );
          })}
        </div>
      </div>
      {running && (
        <p className="faint small">
          You can leave this page; the run keeps going. Reused steps come from earlier runs with the same inputs.
        </p>
      )}
    </div>
  );
}
