// Talks to the engine's local server (engine/i23d/server.py).

export type View = "front" | "right" | "back" | "left";
export const VIEWS: View[] = ["front", "right", "back", "left"];

export interface Settings {
  platform: "mobile" | "pc" | "hero";
  kind: "hard-surface" | "organic";
  preset: string | null;
  generator: string;
  formats: string[];
  lods: boolean;
  collision: boolean;
  params: Record<string, Record<string, unknown>>;
}

export interface RunInfo {
  id: string;
  status: "running" | "done" | "failed" | "cancelled";
  stage: string | null;
  error?: string | null;
  fix?: string | null;
  started: number;
  finished?: number;
  seconds?: number;
}

export interface Project {
  id: string;
  name: string;
  created: number;
  images: Partial<Record<View, string>>;
  size: string;
  settings: Settings;
  run: RunInfo | null;
  running?: boolean;
  thumb?: string | null;
  has_result?: boolean;
}

export interface StageInfo {
  id: string;
  title: string;
  version: number;
  params: Record<string, unknown>;
}

export interface Info {
  stages: StageInfo[];
  generators: Record<string, { title: string; min_views: number; max_views: number; gpu: boolean; licence: string }>;
  presets: Record<string, { roughness: number; metallic: number }>;
  views: View[];
  formats: string[];
  home: string;
  busy: boolean;
  running: string | null;
}

export interface Warning {
  code: string;
  message: string;
  fix: string;
}

/** Something the asset is worse for: a fallback the engine took, or a check it missed (PLAN2 R1). */
export interface QualityFlag {
  stage: string;
  kind: "fallback" | "gate";
  rung: string | null;
  message: string;
  fix: string;
  retry: { name: string; params: Record<string, unknown> } | null;
}

export interface StageResult {
  rung?: string | null;
  seconds: number;
  cached: boolean;
  metrics: Record<string, number | string | boolean | null>;
  warnings: Warning[];
  files: Record<string, string>;
  preview: string | null;
}

export interface Result {
  stages: Record<string, StageResult>;
  files: Record<string, string>;
  model: string | null;
  lods: string[];
  collision: string | null;
  maps: Record<string, string>;
  job: { formats?: string[] };
  quality: QualityFlag[];
  regions?: Region[];
}

/** A part of the texture found by colour (R3), with the roughness/metal preset it uses (null = the object's). */
export interface Region {
  share: number;
  colour: string;
  swatch: string;
  preset: string | null;
}

export interface EngineEvent {
  type: "job_start" | "stage_start" | "progress" | "preview" | "fallback" | "stage_done" | "quality" | "job_done" | "job_failed";
  stage?: string | null;
  stages?: string[];
  index?: number;
  total?: number;
  fraction?: number;
  message?: string;
  cached?: boolean;
  seconds?: number;
  metrics?: Record<string, unknown>;
  warnings?: Warning[];
  error?: string;
  fix?: string;
  failed?: string;
  next?: string;
  rung?: string | null;
  kind?: "fallback" | "gate";
  quality?: QualityFlag[];
  files?: string[];
  out?: string;
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

function imageForm(slots: Partial<Record<View, Blob>>, names: Partial<Record<View, string>>, name?: string) {
  const fd = new FormData();
  for (const v of VIEWS) {
    const b = slots[v];
    if (!b) continue;
    fd.append("files", b, names[v] ?? `${v}.png`);
    fd.append("views", v);
  }
  if (name !== undefined) fd.append("name", name);
  return fd;
}

export const api = {
  info: () => call<Info>("/api/info"),
  size: (text: string) =>
    call<{ ok: boolean; error?: string; metres?: number; axis?: string; describe?: string }>(
      `/api/size?text=${encodeURIComponent(text)}`,
    ),
  projects: () => call<Project[]>("/api/projects"),
  project: (id: string) => call<Project>(`/api/projects/${id}`),
  create: (slots: Partial<Record<View, Blob>>, names: Partial<Record<View, string>>, name: string) =>
    call<Project>("/api/projects", { method: "POST", body: imageForm(slots, names, name) }),
  setImages: (id: string, slots: Partial<Record<View, Blob>>, names: Partial<Record<View, string>>) =>
    call<Project>(`/api/projects/${id}/images`, { method: "POST", body: imageForm(slots, names) }),
  patch: (id: string, body: { name?: string; size?: string; settings?: Settings }) =>
    call<Project>(`/api/projects/${id}`, json("PATCH", body)),
  run: (id: string, stopAfter: string | null = null) =>
    call<{ run: string }>(`/api/projects/${id}/run`, json("POST", { stop_after: stopAfter })),
  cancel: () => call<{ message: string }>("/api/cancel", { method: "POST" }),
  result: (id: string) => call<Result | null>(`/api/projects/${id}/result`),
  quads: (id: string) =>
    call<{ positions: number[]; edges: number[]; quads: number; tris: number }>(`/api/projects/${id}/quads`),
  defaultFolder: (id: string) => call<{ folder: string }>(`/api/default-folder/${id}`),
  save: (id: string, folder: string, formats: string[]) =>
    call<{ folder: string; files: string[] }>(`/api/projects/${id}/save`, json("POST", { folder, formats })),
  open: (id: string, folder: string) => call<{ ok: boolean }>(`/api/projects/${id}/open`, json("POST", { folder })),
  inputUrl: (p: Project, v: View) => (p.images[v] ? `/api/projects/${p.id}/file/inputs/${p.images[v]}` : null),
};

/** Follow a project's run. Calls `onEvent` for each event; resolves when the run ends. */
export function follow(id: string, onEvent: (e: EngineEvent) => void): { done: Promise<void>; close: () => void } {
  const es = new EventSource(`/api/projects/${id}/events`);
  let finish: () => void = () => {};
  const done = new Promise<void>((res) => (finish = res));
  es.onmessage = (m) => onEvent(JSON.parse(m.data));
  const end = () => {
    es.close();
    finish();
  };
  es.addEventListener("end", end);
  es.addEventListener("idle", end);
  es.onerror = () => {
    // The server closes the stream when the run ends; reconnects are handled by the browser otherwise.
    if (es.readyState === EventSource.CLOSED) end();
  };
  return { done, close: end };
}

export function viewFromName(name: string): View | null {
  const words = name.toLowerCase().split(/[^a-z]+/);
  const hits = new Set<View>();
  for (const w of words) {
    if (w === "rear") hits.add("back");
    else if ((VIEWS as string[]).includes(w)) hits.add(w as View);
  }
  return hits.size === 1 ? [...hits][0] : null;
}
