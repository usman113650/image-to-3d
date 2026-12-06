import { useEffect, useRef, useState } from "react";
import { api, Info, Project, View, VIEWS, viewFromName } from "../api";
import { Icon, Spinner } from "../icons";

interface Slot {
  url: string; // what the thumbnail shows
  name: string;
  file?: File; // set when picked here; else the image is already on the server
}

const ACCEPT = "image/png,image/jpeg,image/webp,image/bmp,image/tiff";

export default function ImagesStep({ info, project, onDone, onError }: {
  info: Info | null;
  project: Project | null;
  onDone: (p: Project) => void;
  onError: (e: string) => void;
}) {
  const [slots, setSlots] = useState<Partial<Record<View, Slot>>>({});
  const [changed, setChanged] = useState(false);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const pickAll = useRef<HTMLInputElement>(null);
  const pickOne = useRef<HTMLInputElement>(null);
  const pickFor = useRef<View>("front");

  useEffect(() => {
    if (!project) return;
    const s: Partial<Record<View, Slot>> = {};
    for (const v of VIEWS) {
      const u = api.inputUrl(project, v);
      if (u) s[v] = { url: u, name: project.images[v]! };
    }
    setSlots(s);
    setChanged(false);
  }, [project]);

  const add = (files: File[], target?: View) => {
    const imgs = files.filter((f) => /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(f.name));
    if (!imgs.length) return onError("Use PNG, JPEG, WebP, BMP or TIFF images.");
    setSlots((old) => {
      const next = { ...old };
      if (target && imgs.length === 1) {
        next[target] = { url: URL.createObjectURL(imgs[0]), name: imgs[0].name, file: imgs[0] };
        return next;
      }
      const rest: File[] = [];
      for (const f of imgs) {
        const v = viewFromName(f.name);
        if (v && !imgs.some((g) => g !== f && viewFromName(g.name) === v)) {
          next[v] = { url: URL.createObjectURL(f), name: f.name, file: f };
        } else rest.push(f);
      }
      for (const f of rest) {
        const free = VIEWS.find((v) => !next[v]);
        if (!free) {
          onError("At most 4 images: one each of front, right, back and left.");
          break;
        }
        next[free] = { url: URL.createObjectURL(f), name: f.name, file: f };
      }
      return next;
    });
    setChanged(true);
  };

  const remove = (v: View) => {
    setSlots((old) => {
      const next = { ...old };
      delete next[v];
      return next;
    });
    setChanged(true);
  };

  const move = (from: View, to: View) => {
    setSlots((old) => {
      const next = { ...old };
      const a = next[from], b = next[to];
      if (a) next[to] = a; else delete next[to];
      if (b) next[from] = b; else delete next[from];
      return next;
    });
    setChanged(true);
  };

  const filled = VIEWS.filter((v) => slots[v]);
  const n = filled.length;
  const problem = n === 0 ? "Add at least one image." : n > 1 && !slots.front ? "With several images, one must be the front." : null;
  const gen = info?.generators;
  const model = n >= 2 ? gen?.["hy-mv"]?.title ?? "Hunyuan3D-2mv" : gen?.["hy-mini"]?.title ?? "Hunyuan3D-2mini";

  const next = async () => {
    if (problem) return;
    if (project && !changed) return onDone(project);
    setBusy(true);
    try {
      const blobs: Partial<Record<View, Blob>> = {};
      const names: Partial<Record<View, string>> = {};
      for (const v of filled) {
        const s = slots[v]!;
        blobs[v] = s.file ?? (await (await fetch(s.url)).blob());
        names[v] = s.name;
      }
      const stem = (slots.front ?? slots[filled[0]])!.name.replace(/\.[^.]+$/, "");
      // "chair_front.jpg" -> "chair"; "00_front.png" or "IMG_2041.jpg" -> "Object"
      const name = stem.replace(/[ _-]*(?<![a-z])(front|back|left|right|rear)(?![a-z])[ _-]*/gi, " ").replace(/^\d+[ _-]*/, "").trim();
      const nice = name && !/^(img|dsc|pxl|photo|image)?[ _-]*\d*$/i.test(name) ? name : "Object";
      const p = project ? await api.setImages(project.id, blobs, names) : await api.create(blobs, names, nice);
      onDone(p);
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
          <h1>Images of the object</h1>
          <p className="muted">Two to four photos from different sides work best. One photo works, but the depth is a guess.</p>
        </div>
      </div>

      <div className={`drop ${over ? "over" : ""}`}
        onClick={() => pickAll.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); add([...e.dataTransfer.files]); }}>
        <div className="drop-icon"><Icon name="upload" size={22} /></div>
        <div className="grow">
          <div style={{ fontWeight: 600 }}>Drop images here, or click to choose</div>
          <div className="muted small">
            Files named with front, right, back or left go to that view. A plain background and even light work best.
          </div>
        </div>
        <input ref={pickAll} type="file" accept={ACCEPT} multiple hidden
          onChange={(e) => { add([...(e.target.files ?? [])]); e.target.value = ""; }} />
      </div>

      <div className="slots">
        {VIEWS.map((v) => {
          const s = slots[v];
          return (
            <div key={v} className={`slot ${s ? "filled" : ""}`}
              onClick={() => { if (!s) { pickFor.current = v; pickOne.current?.click(); } }}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => { e.preventDefault(); e.stopPropagation(); add([...e.dataTransfer.files], v); }}>
              {s ? (
                <>
                  <img src={s.url} alt={v} />
                  <button className="slot-x" title="Remove" onClick={(e) => { e.stopPropagation(); remove(v); }}>
                    <Icon name="x" size={14} />
                  </button>
                  <div className="slot-view" onClick={(e) => e.stopPropagation()}>
                    <select className="input" value={v} onChange={(e) => move(v, e.target.value as View)}>
                      {VIEWS.map((w) => <option key={w} value={w}>{w[0].toUpperCase() + w.slice(1)} view</option>)}
                    </select>
                  </div>
                </>
              ) : (
                <div className="slot-empty">
                  <Icon name="image" size={26} stroke={1.5} />
                  Add {v} view
                </div>
              )}
              <span className={`slot-label ${v === "front" ? "req" : ""}`}>{v}</span>
            </div>
          );
        })}
        <input ref={pickOne} type="file" accept={ACCEPT} hidden
          onChange={(e) => { add([...(e.target.files ?? [])], pickFor.current); e.target.value = ""; }} />
      </div>

      <div className={`note ${problem ? "" : n === 1 ? "warn" : "ok"}`}>
        <span className="icon"><Icon name={problem || n === 1 ? "info" : "check"} /></span>
        <span>
          {problem ?? (
            <>
              {n} image{n > 1 ? "s" : ""}: the shape comes from <b>{model}</b>
              {n === 1
                ? ". With one photo the model guesses the depth, and in our tests more than 1 in 4 objects came out with a side 15 % or more off. Add a side view for a reliable size."
                : "."}
            </>
          )}
        </span>
      </div>

      <div className="footer-bar">
        <span className="faint small">Right is the side on your right when you stand facing the object's front.</span>
        <button className="btn primary big" disabled={!!problem || busy} onClick={next}>
          {busy ? <Spinner /> : null} Next: size & target <Icon name="chevron" />
        </button>
      </div>
    </div>
  );
}
