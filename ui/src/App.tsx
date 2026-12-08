import { useCallback, useEffect, useRef, useState } from "react";
import { api, Info, Project, Result } from "./api";
import { Icon } from "./icons";
import Home from "./steps/Home";
import ImagesStep from "./steps/ImagesStep";
import SizeStep from "./steps/SizeStep";
import GenerateStep from "./steps/GenerateStep";
import ReviewStep from "./steps/ReviewStep";
import ExportStep from "./steps/ExportStep";

export type Step = "images" | "size" | "generate" | "review" | "export";

const STEPS: { id: Step; label: string; hint: string }[] = [
  { id: "images", label: "Images", hint: "1 to 4 views of the object" },
  { id: "size", label: "Size & target", hint: "Real size, detail level" },
  { id: "generate", label: "Generate", hint: "Shape, quads, UVs, maps" },
  { id: "review", label: "Review", hint: "Topology, UVs, textures" },
  { id: "export", label: "Export", hint: "GLB, FBX, OBJ" },
];

// The address bar holds where you are (#/p/<project>/<step>), so a reload or a bookmark comes back to it.
function readHash(): { pid: string | null; step: Step | null } {
  const m = location.hash.match(/^#\/p\/([a-z0-9-]+)(?:\/(\w+))?/);
  if (!m) return { pid: null, step: location.hash === "#/new" ? "images" : null };
  return { pid: m[1], step: (STEPS.find((s) => s.id === m[2])?.id ?? null) as Step | null };
}

export default function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [project, setProject] = useState<Project | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [step, setStep] = useState<Step | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const afterRun = useRef<Step>("review"); // where a finished run goes: review, or back to export

  const notify = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((t) => (t === msg ? null : t)), 3500);
  }, []);

  const loadResult = useCallback(async (pid: string) => {
    try {
      setResult(await api.result(pid));
    } catch {
      setResult(null);
    }
  }, []);

  // Follow the address bar.
  useEffect(() => {
    const sync = async () => {
      const { pid, step: s } = readHash();
      if (!pid) {
        setProject(null);
        setResult(null);
        setStep(s);
        return;
      }
      try {
        const p = await api.project(pid);
        setProject(p);
        await loadResult(pid);
        const fallback: Step = p.run?.status === "running" ? "generate" : p.run?.status === "done" ? "review" : "size";
        setStep(s ?? fallback);
      } catch (e) {
        setError(String(e));
        location.hash = "";
      }
    };
    sync();
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, [loadResult]);

  useEffect(() => {
    api.info().then(setInfo).catch((e) => setError(`Can't reach the engine: ${e.message}`));
  }, []);

  const go = (s: Step | null, p: Project | null = project) => {
    if (s === null) location.hash = "";
    else if (!p) location.hash = "#/new";
    else location.hash = `#/p/${p.id}/${s}`;
  };

  const hasResult = !!result?.model;
  const running = project?.run?.status === "running";
  const enabled = (s: Step) => {
    if (s === "images") return !running;
    if (!project) return false;
    if (s === "size") return !running;
    if (s === "generate") return !!project.size || running || !!project.run;
    return hasResult && !running;
  };
  const doneStep = (s: Step) => {
    if (!project) return false;
    if (s === "images") return Object.keys(project.images).length > 0;
    if (s === "size") return !!project.size;
    if (s === "generate") return hasResult;
    if (s === "review") return hasResult && step === "export";
    return false;
  };

  const thumb = project
    ? api.inputUrl(project, project.images.front ? "front" : (Object.keys(project.images)[0] as never))
    : null;

  return (
    <div className="app">
      <aside className="sidebar">
        <button className="brand" onClick={() => go(null)} title="All projects">
          <div className="brand-mark">
            <Icon name="cube" size={18} stroke={2} />
          </div>
          <div>
            <div className="brand-name">Image to 3D</div>
            <div className="brand-sub">Photos to game-ready assets</div>
          </div>
        </button>

        {project && (
          <div className="project-chip">
            {thumb && <img src={thumb} alt="" />}
            <div className="grow">
              <div className="name">{project.name}</div>
              <div className="faint small">{project.size || "size not set"}</div>
            </div>
          </div>
        )}

        {step !== null && (
          <nav className="steps">
            {STEPS.map((s, i) => (
              <button key={s.id} className={`step ${step === s.id ? "active" : ""} ${doneStep(s.id) ? "done" : ""}`}
                disabled={!enabled(s.id)} onClick={() => go(s.id)}>
                <span className="step-num">{doneStep(s.id) && step !== s.id ? <Icon name="check" size={13} stroke={2.6} /> : i + 1}</span>
                <span>
                  <div className="step-label">{s.label}</div>
                  <div className="step-hint">{s.hint}</div>
                </span>
              </button>
            ))}
          </nav>
        )}

        <div className="sidebar-foot">
          {info?.busy && info.running !== project?.id ? "Another object is generating" : "Runs on this PC · offline"}
        </div>
      </aside>

      <main className="main">
        {error && (
          <div className="page" style={{ paddingBottom: 0 }}>
            <div className="note bad">
              <span className="icon"><Icon name="warn" /></span>
              <span className="grow">{error}</span>
              <button className="btn ghost sm" onClick={() => setError(null)}>Dismiss</button>
            </div>
          </div>
        )}
        {step === null && <Home onNew={() => go("images", null)} onOpen={(p) => (location.hash = `#/p/${p.id}`)} />}
        {step === "images" && (
          <ImagesStep info={info} project={project} onDone={(p) => { setProject(p); go("size", p); }} onError={setError} />
        )}
        {step === "size" && project && info && (
          <SizeStep info={info} project={project} hasResult={hasResult}
            onBack={() => go("images")}
            onSaved={setProject}
            onStart={(p) => { afterRun.current = "review"; setProject(p); go("generate", p); }} onError={setError} />
        )}
        {step === "generate" && project && info && (
          <GenerateStep info={info} project={project}
            onDone={async () => {
              const p = await api.project(project.id);
              setProject(p);
              await loadResult(project.id);
              if (p.run?.status === "done") go(afterRun.current, p);
              afterRun.current = "review";
            }}
            onRefresh={async () => setProject(await api.project(project.id))}
            onBack={() => go("size")} onError={setError} />
        )}
        {step === "review" && project && result && (
          <ReviewStep project={project} result={result} presets={Object.keys(info?.presets ?? {})} onNext={() => go("export")} onError={setError}
            onSettings={() => go("size")}
            onRerun={(p) => { afterRun.current = "review"; setProject(p); go("generate", p); }} />
        )}
        {step === "export" && project && result && info && (
          <ExportStep info={info} project={project} result={result} notify={notify}
            onRerun={(p) => { afterRun.current = "export"; setProject(p); go("generate", p); }}
            onBack={() => go("review")} onError={setError} />
        )}
      </main>
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
