import { useEffect, useRef, useState } from "react";
import { ViewerCore } from "../viewer3d";

/** The generated shape, at real size, as soon as the run has it, before quads, UVs and maps. Before that, a
 * `rough` one (the shape model's early guess, not to scale) arrives under a minute in. If it's wrong (a missing
 * handle, a merged gap), cancel and change the photos instead of waiting. */
export default function ShapePreview({ url, rough = false }: { url: string; rough?: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  const [msg, setMsg] = useState<string | null>("Loading the shape…");

  useEffect(() => {
    const c = new ViewerCore(host.current!);
    c.setMode("clay", false);
    c.show(url, true)
      .then(() => {
        setMsg(null);
        c.setGrid(!rough); // the rough shape isn't at real size yet
      })
      .catch((e) => setMsg(`Couldn't load the shape: ${e.message ?? e}`));
    return () => c.dispose();
  }, [url, rough]);

  return (
    <div className="card col" style={{ gap: 10 }}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h3 style={{ margin: 0 }}>Shape preview{rough && <span className="faint small"> · rough, refining…</span>}</h3>
        <span className="faint small">Drag to turn. Wrong shape? Cancel and change the photos.</span>
      </div>
      <div className="viewer-wrap" style={{ height: 300, borderRadius: 10, overflow: "hidden" }}>
        <div className="viewer-canvas" ref={host} />
        {msg && <div className="viewer-msg">{msg}</div>}
      </div>
    </div>
  );
}
