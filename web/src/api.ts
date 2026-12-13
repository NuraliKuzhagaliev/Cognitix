import type {
  AgentKind,
  AgentRun,
  AgentRunDetail,
  BudgetStatus,
  CopilotAction,
  CvEvent,
  Dataset,
  Estimate,
  Finding,
  Frame,
  Job,
  LabelObject,
  LabelTilesMode,
  LabelTilesPlan,
  MediaKind,
  PhotosInfo,
  PipelineStatus,
  PlanSettings,
  Project,
  RuleDef,
  Spec,
  TrainPlan,
  TrainStatus,
  DatasetHealth,
  ValueMetrics,
  VideoClip,
  VideoInfo,
  VideoState,
} from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    public code: string,
    public status: number,
  ) {
    super(message);
  }
}

async function request<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new ApiError("Cannot reach the Cognitix server. Make sure the backend (window 1) is running.", "network", 0);
  }
  if (!res.ok) {
    let message = `Ошибка ${res.status}`;
    let code = "http";
    try {
      const data = await res.json();
      if (typeof data.message === "string") message = data.message;
      else if (Array.isArray(data.detail)) message = "Некорректные данные запроса.";
      if (typeof data.error === "string") code = data.error;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(message, code, res.status);
  }
  return (await res.json()) as T;
}

type Mutation = { frame: Frame; counts: Project["counts"]; object?: LabelObject | null };

export const api = {
  devices: (pid: string) => request<DevicesInfo>("GET", `/api/projects/${pid}/devices`),
  addDevice: (pid: string, name: string) =>
    request<{ device: DeviceInfo; token: string }>("POST", `/api/projects/${pid}/devices`, { name }),
  removeDevice: (pid: string, did: string) => request<DeviceInfo>("DELETE", `/api/projects/${pid}/devices/${did}`),
  registry: (pid: string) => request<RegistryInfo>("GET", `/api/projects/${pid}/registry`),
  releasePackage: (pid: string, version: string) =>
    request<{ version: string; gate: PackageGate }>("POST", `/api/projects/${pid}/packages/${version}/release`),
  drift: (pid: string, days: number) => request<DriftInfo>("GET", `/api/projects/${pid}/drift?days=${days}`),
  deviceTarget: (pid: string, version: string | null) =>
    request<DevicesInfo>("PUT", `/api/projects/${pid}/devices/target`, { version }),
  projects: () => request<Project[]>("GET", "/api/projects"),
  createProject: (name: string, prompt: string) => request<Project>("POST", "/api/projects", { name, prompt }),
  project: (pid: string) => request<Project>("GET", `/api/projects/${pid}`),
  patchProject: (pid: string, body: Partial<{ name: string; prompt: string; stage: string; budget_limit_usd: number; clear_budget: boolean }>) =>
    request<Project>("PATCH", `/api/projects/${pid}`, body),
  deleteProject: (pid: string) => request<{ ok: boolean }>("DELETE", `/api/projects/${pid}`),
  plan: (pid: string) => request<{ project: Project; cost_usd: number }>("POST", `/api/projects/${pid}/plan`),
  putSpec: (pid: string, spec: Spec) => request<Project>("PUT", `/api/projects/${pid}/spec`, spec),
  uploadVideo: (pid: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<Job>("POST", `/api/projects/${pid}/video`, fd);
  },
  /** Several clips joined into one project video, or with `append` more clips for the current one. */
  uploadVideos: (pid: string, files: File[], append: boolean) => {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    fd.append("append", String(append));
    return request<Job>("POST", `/api/projects/${pid}/videos`, fd);
  },
  uploadPhotos: (pid: string, files: File[], labelsReviewed: boolean) => {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    fd.append("labels_reviewed", String(labelsReviewed));
    return request<Job>("POST", `/api/projects/${pid}/photos`, fd);
  },
  demoVideo: (pid: string) => request<Job>("POST", `/api/projects/${pid}/demo-video`),
  putCuts: (pid: string, cuts: number[]) => request<Project>("PUT", `/api/projects/${pid}/cuts`, { cuts }),
  putSource: (pid: string, source: string) => request<Project>("PUT", `/api/projects/${pid}/video/source`, { source }),
  reselectKeyframes: (pid: string, count: number) => request<Job>("POST", `/api/projects/${pid}/keyframes`, { count }),
  jobs: (pid: string) => request<Job[]>("GET", `/api/projects/${pid}/jobs`),
  cancelJob: (id: string) => request<{ ok: boolean }>("POST", `/api/jobs/${id}/cancel`),
  resumeJob: (id: string) => request<Job>("POST", `/api/jobs/${id}/resume`),
  estimate: (pid: string) => request<Estimate>("GET", `/api/projects/${pid}/labeling/estimate`),
  setLabelTiles: (pid: string, mode: LabelTilesMode) =>
    request<LabelTilesPlan>("PUT", `/api/projects/${pid}/labeling/tiles`, { mode }),
  prelabel: (pid: string) => request<Job>("POST", `/api/projects/${pid}/prelabel`),
  startLabeling: (pid: string) => request<Job>("POST", `/api/projects/${pid}/labeling`),
  frames: (pid: string) => request<{ frames: Frame[]; queue: string[] }>("GET", `/api/projects/${pid}/frames`),
  frame: (pid: string, fid: string) => request<Frame>("GET", `/api/projects/${pid}/frames/${fid}`),
  objectAction: (pid: string, oid: string, action: "accept" | "correct" | "reject", body?: { box?: number[]; cls?: string }) =>
    request<Mutation>("POST", `/api/projects/${pid}/objects/${oid}/${action}`, body ?? {}),
  addObject: (pid: string, fid: string, cls: string, box: number[]) =>
    request<Mutation>("POST", `/api/projects/${pid}/frames/${fid}/objects`, { cls, box }),
  markReviewed: (pid: string, fid: string) => request<Mutation>("POST", `/api/projects/${pid}/frames/${fid}/reviewed`),
  /** Masks from the boxes of one frame (local segmenter on the CPU). */
  frameMasks: (pid: string, fid: string, body: { object_ids?: string[]; redo?: boolean } = {}) =>
    request<Mutation & { masks: number; model_ms: number; model: string }>("POST", `/api/projects/${pid}/frames/${fid}/masks`, body),
  /** A mask edited by hand: PNG (base64) of the box region; `box` is the box the editor was opened on. */
  saveMask: (pid: string, oid: string, box: number[], pngBase64: string, updatedAt: number) =>
    request<Mutation>("PUT", `/api/projects/${pid}/objects/${oid}/mask`, { box, png_base64: pngBase64, updated_at: updatedAt }),
  /** Background job: masks for every reviewed box without one. */
  startMasks: (pid: string) => request<Job>("POST", `/api/projects/${pid}/masks`),
  /** Classification: set the frame's one class (and mark it reviewed). */
  setFrameClass: (pid: string, fid: string, cls: string) => request<Mutation>("POST", `/api/projects/${pid}/frames/${fid}/class`, { cls }),
  undo: (pid: string) => request<Mutation & { undone: string }>("POST", `/api/projects/${pid}/undo`),
  datasets: (pid: string) => request<Dataset[]>("GET", `/api/projects/${pid}/datasets`),
  createDataset: (pid: string) => request<Dataset>("POST", `/api/projects/${pid}/datasets`),
  putZone: (pid: string, points: [number, number][], name?: string) =>
    request<{ project: Project; recheck: Record<string, unknown> }>("PUT", `/api/projects/${pid}/zone`, { points, name }),
  putRules: (pid: string, rules: RuleDef[]) =>
    request<{ project: Project; recheck: Record<string, unknown> }>("PUT", `/api/projects/${pid}/rules`, { rules }),
  startTracks: (pid: string) => request<Job>("POST", `/api/projects/${pid}/tracks`),
  events: (pid: string) => request<CvEvent[]>("GET", `/api/projects/${pid}/events`),
  verdict: (pid: string, eid: string, verdict: string | null, reason?: string) =>
    request<{ event: CvEvent; queued_frame: Frame | null }>("POST", `/api/projects/${pid}/events/${eid}/verdict`, { verdict, reason }),
  missed: (pid: string, t: number) =>
    request<{ events: CvEvent[]; queued_frame: Frame | null }>("POST", `/api/projects/${pid}/events/missed`, { t }),
  copilot: (pid: string, question: string, frame_id?: string | null, object_id?: string | null) =>
    request<{ answer: string; actions: CopilotAction[]; cost_usd: number }>("POST", `/api/projects/${pid}/copilot`, {
      question,
      frame_id,
      object_id,
    }),
  datasetHealth: (pid: string, version?: number) =>
    request<DatasetHealth>("GET", `/api/projects/${pid}/dataset-health${version ? `?version=${version}` : ""}`),
  trainStatus: (pid: string) => request<TrainStatus>("GET", `/api/projects/${pid}/train`),
  startTrain: (pid: string, body: { epochs?: number; patience?: number; max_hours?: number; tiling?: "auto" | "on" | "off" }) =>
    request<Job>("POST", `/api/projects/${pid}/train`, body),
  proposeTrainPlan: (pid: string) => request<TrainPlan>("POST", `/api/projects/${pid}/train/plan`),
  decideTrainPlan: (pid: string, planId: string, body: { approved: boolean } & Partial<PlanSettings>) =>
    request<{ plan: TrainPlan; job: Job | null }>("POST", `/api/projects/${pid}/train/plan/${planId}/decision`, body),
  startPackage: (pid: string, trainRun?: string) =>
    request<Job>("POST", `/api/projects/${pid}/package`, trainRun ? { train_run: trainRun } : undefined),
  pipeline: (pid: string) => request<PipelineStatus>("GET", `/api/projects/${pid}/pipeline`),
  runPipeline: (pid: string, body: { approved_usd?: number; max_train_hours?: number }) =>
    request<Job>("POST", `/api/projects/${pid}/pipeline`, body),
  budget: () => request<BudgetStatus>("GET", "/api/settings/budget"),
  putRoles: (roles: Record<string, number>) => request<BudgetStatus>("PUT", "/api/settings/roles", { roles }),
  putBilling: (shared_billing: boolean, shared_pool_usd: number) =>
    request<BudgetStatus>("PUT", "/api/settings/billing", { shared_billing, shared_pool_usd }),
  agentRuns: (pid: string) => request<AgentRun[]>("GET", `/api/projects/${pid}/agents/runs`),
  agentRun: (rid: string, after?: number) =>
    request<AgentRunDetail>("GET", `/api/agents/runs/${rid}${after === undefined ? "" : `?after=${after}`}`),
  startAgent: (pid: string, agent: AgentKind) => request<AgentRun>("POST", `/api/projects/${pid}/agents/${agent}/start`, {}),
  cancelAgent: (rid: string) => request<AgentRun>("POST", `/api/agents/runs/${rid}/cancel`),
  resumeAgent: (rid: string) => request<AgentRun>("POST", `/api/agents/runs/${rid}/resume`),
  agentDecision: (rid: string, approved: boolean, note: string) =>
    request<AgentRun>("POST", `/api/agents/runs/${rid}/decision`, { approved, note }),
  findings: (pid: string) => request<Finding[]>("GET", `/api/projects/${pid}/agents/findings`),
  resolveFinding: (fid: string, action: "apply" | "dismiss") =>
    request<Finding>("POST", `/api/agents/findings/${fid}/resolve`, { action }),
  value: (pid: string) => request<ValueMetrics>("GET", `/api/projects/${pid}/value`),
  manualTrial: (pid: string, body: { frames: number; seconds_per_frame: number; mean_iou: number | null; missed: number; extra: number }) =>
    request<ValueMetrics>("POST", `/api/projects/${pid}/manual-trial`, body),
};

export function timecode(t: number): string {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
}

/** Where a frame sits: a timecode in a video, the original file name in a photo project. */
/** The clip of a joined project video that holds this frame. */
export function clipAt(frameNo: number, clips: VideoClip[] | undefined): VideoClip | null {
  if (!clips || clips.length < 2) return null;
  return clips.find((c) => frameNo >= c.start_frame && frameNo < c.start_frame + c.frames) ?? null;
}

function shortName(name: string): string {
  const base = name.replace(/\.[^.]+$/, "");
  return base.length > 18 ? `${base.slice(0, 17)}…` : base;
}

/** Frame caption: timecode, or clip name + time inside the clip, or the photo's file name. */
export function frameLabel(
  f: { t: number; frame_no: number; note: string | null; origin?: { camera: string; time: string } },
  kind: MediaKind,
  clips?: VideoClip[],
): string {
  if (f.origin) {
    const when = new Date(f.origin.time);
    const stamp = Number.isNaN(when.getTime())
      ? f.origin.time
      : `${when.toLocaleDateString(undefined, { day: "2-digit", month: "2-digit" })} ${when.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`;
    return `${f.origin.camera} · ${stamp}`;
  }
  const clip = kind !== "images" ? clipAt(f.frame_no, clips) : null;
  if (clip) return `${shortName(clip.name)} · ${timecode(f.t - clip.start_s)}`;
  if (kind !== "images") return timecode(f.t);
  const name = (f.note ?? "").split("/").pop();
  return name || `#${f.frame_no + 1}`;
}

export function videoInfo(v: VideoState | null): VideoInfo | null {
  return v?.info && "duration_s" in v.info ? v.info : null;
}

export function photosInfo(v: VideoState | null): PhotosInfo | null {
  return v?.info && "images" in v.info ? v.info : null;
}

/** Videos per project (the server joins them into one timeline). */
export const MAX_CLIPS = 20;

/** The server's form parser takes at most this many files per request; a .zip has no such limit. */
export const MAX_LOOSE_PHOTOS = 1000;

/** Video files go to the video path; images and .zip archives become a photo project. */
export function isVideoFile(f: File): boolean {
  return f.type.startsWith("video/") || /\.(mp4|mov|avi|mkv|webm|m4v)$/i.test(f.name);
}

export function usd(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  return v < 1 ? `$${v.toFixed(3)}` : `$${v.toFixed(2)}`;
}

/** A device in the field (device.py on a camera box) and what it last reported. */
export interface DeviceInfo {
  id: string;
  name: string;
  created_at: number;
  revoked: boolean;
  last_seen: number | null;
  version: string | null;
  state: "running" | "updating" | "rolled_back" | "update_failed" | "stopped" | "starting" | null;
  frames_received: number;
  status: { failed_version?: string; reason?: string; stats?: { samples?: number; uncertain?: number; errors?: number; lost_alerts?: number; camera_issues?: number; issues?: string[] } };
  history: { at: number; state: string; version: string | null; reason: string | null }[];
}

export interface RegistryVersion {
  version: string;
  created_at: number;
  train_run: string | null;
  arch: string | null;
  imgsz: number | null;
  dataset_version: number | null;
  metric: string;
  score: number | null;
  model: string;
  map50: number | null;
  mean_ms: number | null;
  size_bytes: number | null;
  downloadable: boolean;
  running_on: string[];
  failed_on: string[];
  field: { samples: number; unsure: number; share: number | null } | null;
  /** The quality gate's verdict; null for packages built before it (they go out as before). */
  gate: PackageGate | null;
}

export interface PackageGate {
  status: "first" | "passed" | "held" | "released";
  code:
    | "first"
    | "not_worse"
    | "worse"
    | "classes_changed"
    | "no_dataset"
    | "no_boxes"
    | "not_comparable"
    | "no_score"
    | "no_baseline"
    | "gate_error";
  against: string | null;
  reason: string;
  images?: number | null;
  objects?: number | null;
  candidate?: Record<string, number | string | null>;
  current?: Record<string, number | string | null>;
}

export interface RegistryInfo {
  metric: string;
  target: string | null;
  versions: RegistryVersion[];
}

export interface DriftPoint {
  day: string;
  version: string;
  samples: number;
  detected: number;
  unsure: number;
  devices: number;
  share: number | null;
}

export interface DriftInfo {
  days: number;
  since: string;
  today: string;
  bands: string[];
  points: DriftPoint[];
  totals: Record<string, { samples: number; unsure: number }>;
}

export interface DevicesInfo {
  devices: DeviceInfo[];
  target: string | null;
  newest: string | null;
  packages: string[];
  frames_waiting: number;
  frames_reviewed: number;
}
