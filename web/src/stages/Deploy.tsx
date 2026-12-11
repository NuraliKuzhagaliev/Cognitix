import { Download, Package } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, timecode } from "../api";
import { useWs } from "../components/context";
import { AlertsSetup } from "../components/AlertsSetup";
import { Devices } from "../components/Devices";
import { ModelVersions } from "../components/ModelVersions";
import { JobPanel } from "../components/JobPanel";
import { formatScore, runLabel } from "../components/RunsCompare";
import { isActive } from "../hooks";
import { useLocale, useP, type PartKey } from "../i18n.parts";
import type { RunsCompare, TrainRun } from "../types";

/** How to run a package on live cameras (run.py --stream); the URL is an example, the password stays on the device. */
const CAMERA_COMMANDS = [
  "pip install -r requirements.txt",
  "python run.py --stream dock=rtsp://user:password@192.168.1.64:554/stream1 --events events.jsonl",
  "python run.py --stream dock=rtsp://… --stream gate=rtsp://… --max-fps 5",
  "python run.py --stream 0",
].join("\n");

interface PackageMeta {
  version: string;
  train_run?: string;
  package: { size_bytes: number; sha256: string; files: string[] };
  benchmark: { device: string; cpu_name: string; provider: string; frames: number; mean_ms: number; p95_ms: number; fps: number; imgsz: number; measured_at: string };
  edge_run: {
    events: { t: number; frame: number; track_id: string }[];
    frames: number;
    detections?: Record<string, number>;
    latency: { mean_ms: number; p95_ms: number; fps: number };
    /** Classification: photos get one class each, a video gets a state timeline. Segmentation: area per class. */
    task?: "classification" | "segmentation";
    measure?: "frame" | "zone";
    mean_area?: Record<string, number>;
    top?: SegImage[];
    timeline?: { t: number; area: Record<string, number> }[];
    peak_area?: Record<string, { area: number; t: number | null }>;
    seconds_present?: Record<string, number>;
    min_area?: number;
    per_second?: number;
    confirm?: number;
    counts?: Record<string, number>;
    changes?: { t: number; frame: number; from: string | null; to: string }[];
    seconds_per_class?: Record<string, number>;
  };
  zone_version: number;
  rule_version: number;
  /** Detection packages: the FP32 model and its INT8 copy, both measured; which one run.py uses by default. */
  models?: { default: "fp32" | "int8"; reason: string; why?: ModelWhy; fp32?: ModelScore; int8?: ModelScore } | null;
}

interface SegRegion {
  cls: string;
  area: number;
  box: number[];
  outline: number[][];
}

interface SegImage {
  image: string;
  frame_id: string | null;
  area: Record<string, number>;
  zone_area?: Record<string, number>;
  regions: SegRegion[];
}

interface SegEvent {
  type: "appeared" | "cleared";
  cls: string;
  t: number;
  frame: number;
  area: number;
}

/** Where the package runs: the run.py flag and what must be installed. Jetson and Raspberry Pi were not tested. */
const TARGETS: { id: string; label: PartKey; flag: string | null; install: string | null }[] = [
  { id: "cpu", label: "deploy.cpu", flag: "--device cpu", install: null },
  { id: "openvino", label: "deploy.openvino", flag: "--device openvino  ·  --device openvino:GPU", install: "pip install openvino" },
  { id: "nvidia", label: "deploy.nvidia", flag: "--device cuda  ·  --device tensorrt", install: 'pip install "onnxruntime-gpu[cuda,cudnn]"  (+ "tensorrt-cu13<11")' },
  { id: "jetson", label: "deploy.jetson", flag: null, install: null },
  { id: "rpi", label: "deploy.rpi", flag: null, install: null },
];

interface ModelScore {
  map50: number | null;
  precision: number;
  recall: number;
  images: number;
  objects: number;
  latency: { mean_ms: number; p95_ms: number; fps: number };
}

/** Why the package runs the model it runs: a code the UI words in its own language, with the numbers. */
interface ModelWhy {
  code?: "no_boxes" | "map_drop" | "slow" | "faster" | "no_dataset" | "failed";
  drop_points?: number | null;
  speedup?: number;
  detail?: string;
}

function whyText(t: ReturnType<typeof useP>, models: NonNullable<PackageMeta["models"]>): string {
  const w = models.why ?? legacyWhy(models);
  switch (w.code) {
    case "no_boxes":
      return t("deploy.whyNoBoxes");
    case "map_drop":
      return t("deploy.whyMapDrop", { d: (w.drop_points ?? 0).toFixed(1) });
    case "slow":
      return t("deploy.whySlow", { x: (w.speedup ?? 0).toFixed(2) });
    case "faster":
      return t("deploy.whyFaster", { x: (w.speedup ?? 0).toFixed(2), d: Math.max(0, w.drop_points ?? 0).toFixed(1) });
    case "no_dataset":
      return t("deploy.whyNoDataset");
    case "failed":
      return t("deploy.whyFailed", { detail: w.detail ?? "" });
    default:
      return models.reason; // packages built before the codes: the English text as stored
  }
}

/** Packages built before the codes existed: the same rule read back from the stored numbers. */
function legacyWhy(models: NonNullable<PackageMeta["models"]>): ModelWhy {
  const { fp32, int8 } = models;
  if (!fp32 || !int8 || fp32.map50 === null || int8.map50 === null) return {};
  const drop = Math.round((fp32.map50 - int8.map50) * 1000) / 10;
  const speedup = int8.latency.mean_ms ? fp32.latency.mean_ms / int8.latency.mean_ms : 0;
  const code = drop > 1 ? "map_drop" : speedup < 1.1 ? "slow" : "faster";
  return { code, drop_points: drop, speedup };
}

function ModelsTable({ models }: { models: NonNullable<PackageMeta["models"]> }) {
  const t = useP();
  if (!models.fp32 || !models.int8) {
    return models.reason || models.why?.code ? (
      <p className="faint" style={{ margin: 0, fontSize: 13 }}>
        {t("deploy.noInt8", { why: whyText(t, models) })}
      </p>
    ) : null;
  }
  const rows: ["fp32" | "int8", ModelScore][] = [
    ["fp32", models.fp32],
    ["int8", models.int8],
  ];
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="section-title">{t("deploy.models")}</div>
      <div style={{ overflowX: "auto" }}>
        <table className="cls-table" style={{ display: "table", width: "100%" }}>
          <thead>
            <tr>
              <th scope="col" style={{ textAlign: "left" }}>{t("deploy.modelCol")}</th>
              <th scope="col">mAP50</th>
              <th scope="col" className="wide-only">{t("deploy.precision")}</th>
              <th scope="col" className="wide-only">{t("deploy.recall")}</th>
              <th scope="col">{t("deploy.msPerFrame")}</th>
              <th scope="col">FPS</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, s]) => (
              <tr key={name}>
                <th scope="row">
                  {name.toUpperCase()} {models.default === name && <span className="pill ok">{t("deploy.default")}</span>}
                </th>
                <td className="mono">{s.map50 === null ? "—" : s.map50.toFixed(3)}</td>
                <td className="mono wide-only">{s.precision.toFixed(3)}</td>
                <td className="mono wide-only">{s.recall.toFixed(3)}</td>
                <td className="mono">{s.latency.mean_ms.toFixed(1)}</td>
                <td className="mono">{s.latency.fps.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="faint" style={{ margin: 0, fontSize: 13 }}>
        {t("deploy.modelsNote", { n: models.fp32.images, objects: models.fp32.objects, why: whyText(t, models) })}{" "}
        <span className="mono">run.py --model fp32</span> / <span className="mono">--model int8</span>.
      </p>
    </div>
  );
}

export function Deploy() {
  const ws = useWs();
  const p = ws.project;
  const [runs, setRuns] = useState<TrainRun[]>([]);
  const [compare, setCompare] = useState<RunsCompare | null>(null);
  const [chosen, setChosen] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const job = ws.latestJob("package");
  // A training that ends while this page is open adds a model to pick: reload the list then too.
  const trainJob = ws.latestJob("train")?.status;
  const t = useP();
  const locale = useLocale();

  const load = useCallback(
    () =>
      api
        .trainStatus(p.id)
        .then((s) => {
          setRuns(s.runs);
          setCompare(s.compare);
        })
        .catch((e: ApiError) => setError(e.message)),
    [p.id],
  );
  useEffect(() => {
    void load();
  }, [load, job?.status, trainJob]);

  async function build() {
    setError(null);
    try {
      await api.startPackage(p.id, pick?.id);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const classify = p.task === "classification";
  const segment = p.task === "segmentation";
  const labels: Record<string, string> = Object.fromEntries((p.spec?.objects ?? []).map((o) => [o.name, o.label_ru]));
  const name = (c: string | null) => (c === null ? "—" : (labels[c] ?? c));
  const trained = runs.some((r) => r.kind === "train");
  const packages = runs.filter((r) => r.kind === "package");
  // Models of the project's task; the default pick is the best of the current dataset, else the newest.
  const choices = (compare?.runs ?? []).filter((r) => r.same_task);
  const pick = choices.find((r) => r.id === chosen && r.buildable) ?? choices.find((r) => r.best) ?? choices.find((r) => r.buildable);
  const byId = Object.fromEntries((compare?.runs ?? []).map((r) => [r.id, r]));
  return (
    <div className="stack" style={{ gap: 18, maxWidth: 1100 }}>
      <section className="card card-pad stack">
        <h2 style={{ fontSize: 20 }}>{t("deploy.target")}</h2>
        <div className="stack" style={{ gap: 6 }}>
          {TARGETS.map((target) => (
            <div key={target.id} className="row wrap" style={{ opacity: target.flag ? 1 : 0.65, gap: 8 }}>
              <span>{t(target.label)}</span>
              {target.flag ? <span className="mono faint" style={{ fontSize: 12 }}>{target.flag}</span> : <span className="pill">{t("deploy.notTested")}</span>}
              {target.install && <span className="mono faint" style={{ fontSize: 12 }}>{target.install}</span>}
            </div>
          ))}
          <p className="faint" style={{ margin: 0, fontSize: 13 }}>
            {t("deploy.devicesNote")}
          </p>
        </div>
        <p className="muted" style={{ margin: 0, fontSize: 14 }}>
          {classify ? t("deploy.aboutCls1") : segment ? t("deploy.aboutSeg1") : p.media_kind === "images" ? t("deploy.aboutPhotos1") : t("deploy.about1")}{" "}
          <span className="mono">run.py</span>.{" "}
          {segment
            ? t("deploy.aboutSeg2")
            : classify && p.media_kind !== "images"
              ? t("deploy.aboutCls2")
              : p.media_kind === "images"
                ? t("deploy.aboutPhotos2")
                : t("deploy.about2")}
        </p>
        {!(p.media_kind === "images" && !classify && !segment) && (
          <details className="plan-defaults">
            <summary>{t("deploy.camera")}</summary>
            <p className="muted" style={{ margin: "6px 0", fontSize: 14 }}>{t("deploy.cameraAbout")}</p>
            <pre className="code-block">{CAMERA_COMMANDS}</pre>
            <p className="faint" style={{ margin: 0, fontSize: 13 }}>{t("deploy.cameraNote")}</p>
          </details>
        )}
        {!(p.media_kind === "images" && !classify && !segment) && <AlertsSetup title={p.name} lang={locale === "ru-RU" ? "ru" : "en"} />}
        {p.media_kind !== "images" && !classify && !segment && <Devices />}
        {!trained && <div className="notice warn">{t("deploy.trainFirst")}</div>}
        {choices.length > 1 && compare && pick && (
          <label className="field deploy-model">
            <span>{t("deploy.model")}</span>
            <select className="input mono" value={pick.id} onChange={(e) => setChosen(e.target.value)}>
              {choices.map((r) => (
                <option key={r.id} value={r.id} disabled={!r.buildable}>
                  {runLabel(r)} · {formatScore(compare.metric, r.score)} · v{r.dataset_version ?? "?"} · {new Date(r.created_at * 1000).toLocaleDateString(locale)}
                  {r.best ? ` · ${t("deploy.modelBest")}` : ""}
                  {!r.buildable ? ` · ${t("deploy.modelMissing")}` : ""}
                </option>
              ))}
            </select>
          </label>
        )}
        {pick && compare && !pick.current_dataset && compare.dataset_version !== null && (
          <div className="notice warn">{t("deploy.modelOlder", { v: pick.dataset_version ?? "?", cur: compare.dataset_version })}</div>
        )}
        <div>
          <button className="btn primary lg" disabled={!trained || isActive(job)} onClick={() => void build()}>
            <Package size={18} aria-hidden /> {t("deploy.build")}
          </button>
        </div>
      </section>
      {job && job.status !== "done" && <JobPanel job={job} onChanged={() => void ws.refreshJobs()} />}
      {error && <div className="notice error">{error}</div>}
      <ModelVersions refreshKey={job?.status} />
      {packages.map((r) => {
        const m = r.meta as unknown as PackageMeta;
        return (
          <section key={r.id} className="card card-pad stack">
            <div className="row wrap">
              <span className="pill accent mono">v{m.version}</span>
              <b>{t("deploy.cpuPackage")}</b>
              <span className="muted mono" style={{ fontSize: 12 }}>
                {(m.package.size_bytes / 1e6).toFixed(1)} {t("deploy.mb")} · sha256 {m.package.sha256.slice(0, 12)}…
              </span>
              {m.train_run && byId[m.train_run] && (
                <span className="muted" style={{ fontSize: 13 }}>
                  {t("deploy.builtFrom", {
                    arch: runLabel(byId[m.train_run]),
                    date: new Date(byId[m.train_run].created_at * 1000).toLocaleString(locale),
                  })}
                </span>
              )}
              <div className="spacer" />
              <a className="btn sm" href={`/api/projects/${p.id}/packages/${r.id}/download`} download>
                <Download size={15} aria-hidden /> {t("deploy.download")}
              </a>
            </div>
            <div className="section-title">{t("deploy.measured")}</div>
            <div className="stat-grid">
              <div className="stat">
                <b className="mono">{m.benchmark.mean_ms.toFixed(1)} {t("deploy.ms")}</b>
                <span>{t("deploy.meanLatency")}</span>
              </div>
              <div className="stat">
                <b className="mono">{m.benchmark.p95_ms.toFixed(1)} {t("deploy.ms")}</b>
                <span>p95</span>
              </div>
              <div className="stat">
                <b className="mono">{m.benchmark.fps.toFixed(1)}</b>
                <span>{t("deploy.fps")}</span>
              </div>
            </div>
            <div className="muted" style={{ fontSize: 13 }}>
              {m.benchmark.cpu_name} · {m.benchmark.provider} · {t("deploy.benchFrames", { n: m.benchmark.frames, px: m.benchmark.imgsz })} ·{" "}
              {new Date(m.benchmark.measured_at).toLocaleString(locale)}
              {m.models && ` · ${t("deploy.runsModel", { m: m.models.default.toUpperCase() })}`}
            </div>
            {m.models && <ModelsTable models={m.models} />}
            <div className="section-title">
              {m.edge_run.task === "segmentation"
                ? m.edge_run.timeline
                  ? t("deploy.edgeRunSegVideo")
                  : t("deploy.edgeRunSegPhotos")
                : m.edge_run.changes
                  ? t("deploy.edgeRunCls")
                  : m.edge_run.detections || m.edge_run.counts
                    ? t("deploy.edgeRunPhotos")
                    : t("deploy.edgeRun")}
            </div>
            {m.edge_run.task === "segmentation" ? (
              <SegResult pid={p.id} run={m.edge_run} name={name} classes={(p.spec?.objects ?? []).map((o) => o.name)} />
            ) : m.edge_run.changes ? (
              <div className="stack" style={{ gap: 6, fontSize: 14 }}>
                <StateBar changes={m.edge_run.changes} perClass={m.edge_run.seconds_per_class ?? {}} classes={(p.spec?.objects ?? []).map((o) => o.name)} name={name} />
                <div>
                  {t("deploy.edgeChanges", { n: m.edge_run.changes.length, frames: m.edge_run.frames })}{" "}
                  <span className="mono">
                    {m.edge_run.changes.map((c) => `${timecode(c.t)} ${name(c.from)} → ${name(c.to)}`).join(", ") || "—"}
                  </span>
                </div>
                <div>
                  {t("deploy.timePerState")}{" "}
                  <span className="mono">
                    {Object.entries(m.edge_run.seconds_per_class ?? {})
                      .map(([c, sec]) => `${name(c)} ${timecode(sec)}`)
                      .join(", ")}
                  </span>
                </div>
              </div>
            ) : m.edge_run.counts ? (
              <div style={{ fontSize: 14 }}>
                {t("deploy.edgeClasses", { n: m.edge_run.frames })}{" "}
                <span className="mono">
                  {Object.entries(m.edge_run.counts)
                    .map(([c, n]) => `${name(c)} ${n}`)
                    .join(", ") || "—"}
                </span>
              </div>
            ) : m.edge_run.detections ? (
              <div style={{ fontSize: 14 }}>
                {t("deploy.edgeDetections", { n: m.edge_run.frames })}{" "}
                <span className="mono">
                  {Object.entries(m.edge_run.detections)
                    .map(([cls, n]) => `${cls} ${n}`)
                    .join(", ") || "—"}
                </span>
              </div>
            ) : (
              <div style={{ fontSize: 14 }}>
                {t("deploy.edgeEvents", { events: m.edge_run.events.length, frames: m.edge_run.frames, zone: m.zone_version, rule: m.rule_version })}{" "}
                <span className="mono">{m.edge_run.events.map((e) => timecode(e.t)).join(", ") || "—"}</span>
              </div>
            )}
          </section>
        );
      })}
    </div>
  );
}

const STATE_COLORS = ["var(--accent)", "var(--info)", "var(--ok)", "var(--warn)", "var(--danger)"];

const pctArea = (v: number) => `${(v * 100).toFixed(v < 0.1 ? 2 : 1)}%`;

/** Segmentation results of the package run: area per class, plus the photos with the largest area outlined, or the
 * video's area timeline with the moments a class appeared and cleared. */
function SegResult({ pid, run, name, classes }: {
  pid: string;
  run: PackageMeta["edge_run"];
  name: (c: string | null) => string;
  classes: string[];
}) {
  const t = useP();
  const of = run.measure === "zone" ? t("deploy.ofZone") : t("deploy.ofFrame");
  const color = (c: string) => STATE_COLORS[Math.max(0, classes.indexOf(c)) % STATE_COLORS.length];
  if (run.timeline) {
    const events = run.events as unknown as SegEvent[];
    return (
      <div className="stack" style={{ gap: 8, fontSize: 14 }}>
        <AreaChart timeline={run.timeline} classes={classes} color={color} name={name} threshold={run.min_area ?? 0.01} />
        <div>
          {t("deploy.segEvents", {
            n: events.length,
            frames: run.frames,
            min: pctArea(run.min_area ?? 0.01),
            of,
            per: run.per_second ?? 2,
            confirm: run.confirm ?? 3,
          })}{" "}
          <span className="mono">
            {events.map((e) => `${timecode(e.t)} ${name(e.cls)} ${e.type === "appeared" ? t("deploy.appeared") : t("deploy.cleared")}`).join(", ") ||
              "—"}
          </span>
        </div>
        <div>
          {t("deploy.segPeak")}{" "}
          <span className="mono">
            {Object.entries(run.peak_area ?? {})
              .map(([c, pk]) => `${name(c)} ${pctArea(pk.area)}${pk.t !== null ? ` (${timecode(pk.t)})` : ""}`)
              .join(", ")}
          </span>
        </div>
        <div>
          {t("deploy.segPresent")}{" "}
          <span className="mono">
            {Object.entries(run.seconds_present ?? {})
              .map(([c, sec]) => `${name(c)} ${timecode(sec)}`)
              .join(", ")}
          </span>
        </div>
      </div>
    );
  }
  return (
    <div className="stack" style={{ gap: 10, fontSize: 14 }}>
      <div>
        {t("deploy.segPhotos", { n: run.frames })}{" "}
        <span className="mono">
          {Object.entries(run.counts ?? {})
            .map(([c, n]) => `${name(c)} ${n}`)
            .join(", ") || "—"}
        </span>
        {"; "}
        {t("deploy.segMean", { of })}{" "}
        <span className="mono">
          {Object.entries(run.mean_area ?? {})
            .map(([c, a]) => `${name(c)} ${pctArea(a)}`)
            .join(", ")}
        </span>
      </div>
      {run.top && run.top.length > 0 && (
        <>
          <div className="muted" style={{ fontSize: 13 }}>
            {t("deploy.segTop")}
          </div>
          <div className="seg-gallery">
            {run.top.map((im) => (
              <figure key={im.image} className="seg-shot">
                <div className="seg-shot-img">
                  {im.frame_id ? (
                    <img
                      src={`/api/projects/${pid}/frames/${im.frame_id}/image`}
                      alt={t("deploy.segAlt", { image: im.image, area: Object.entries(im.zone_area ?? im.area).map(([c, a]) => `${name(c)} ${pctArea(a)}`).join(", ") })}
                      loading="lazy"
                    />
                  ) : (
                    <div className="seg-shot-missing faint">{im.image}</div>
                  )}
                  <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden>
                    {im.regions.map((r, i) => (
                      <polygon
                        key={i}
                        points={r.outline.map(([x, y]) => `${x},${y}`).join(" ")}
                        fill={color(r.cls)}
                        fillOpacity={0.3}
                        stroke={color(r.cls)}
                        strokeWidth={2}
                        vectorEffect="non-scaling-stroke"
                      />
                    ))}
                  </svg>
                </div>
                <figcaption className="mono">
                  {Object.entries(im.zone_area ?? im.area)
                    .map(([c, a]) => `${name(c)} ${pctArea(a)}`)
                    .join(", ")}{" "}
                  · {t("deploy.segRegions", { n: im.regions.length })}
                </figcaption>
              </figure>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

/** Area share per class over the video as lines, with the presence threshold dashed. */
function AreaChart({ timeline, classes, color, name, threshold }: {
  timeline: { t: number; area: Record<string, number> }[];
  classes: string[];
  color: (c: string) => string;
  name: (c: string | null) => string;
  threshold: number;
}) {
  if (timeline.length < 2) return null;
  const end = timeline[timeline.length - 1].t || 1;
  // A loop, not Math.max(...spread): a long video has more samples than a call can take as arguments.
  let peak = threshold * 2;
  for (const s of timeline) for (const a of Object.values(s.area)) if (a > peak) peak = a;
  const top = peak * 1.1;
  const W = 600;
  const H = 120;
  const x = (tt: number) => (tt / end) * W;
  const y = (a: number) => H - (a / top) * H;
  return (
    <div className="stack" style={{ gap: 4 }}>
      <svg className="area-chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img"
        aria-label={classes.map((c) => `${name(c)}: max ${pctArea(timeline.reduce((m, s) => Math.max(m, s.area[c] ?? 0), 0))}`).join(", ")}>
        <line x1={0} x2={W} y1={y(threshold)} y2={y(threshold)} className="area-threshold" vectorEffect="non-scaling-stroke" />
        {classes.map((c) => (
          <polyline
            key={c}
            fill="none"
            stroke={color(c)}
            strokeWidth={2}
            vectorEffect="non-scaling-stroke"
            points={timeline.map((s) => `${x(s.t)},${y(s.area[c] ?? 0)}`).join(" ")}
          />
        ))}
      </svg>
      <div className="row wrap" style={{ gap: 12, fontSize: 12 }}>
        <span className="mono faint">00:00</span>
        {classes.map((c) => (
          <span key={c} className="row" style={{ gap: 5 }}>
            <i className="state-dot" style={{ background: color(c) }} aria-hidden /> {name(c)}
          </span>
        ))}
        <span className="faint">— — {pctArea(threshold)}</span>
        <span className="spacer" />
        <span className="mono faint">{timecode(end)}</span>
      </div>
    </div>
  );
}

/** The video's state timeline as one bar: a coloured segment per state, proportional to its time. */
function StateBar({ changes, perClass, classes, name }: {
  changes: { t: number; from: string | null; to: string }[];
  perClass: Record<string, number>;
  classes: string[];
  name: (c: string | null) => string;
}) {
  const total = Object.values(perClass).reduce((a, b) => a + b, 0);
  if (total <= 0) return null;
  const first = changes[0]?.from ?? Object.keys(perClass)[0];
  const cuts = [{ t: 0, cls: first }, ...changes.map((c) => ({ t: c.t, cls: c.to }))];
  const color = (c: string | null) => STATE_COLORS[Math.max(0, classes.indexOf(c ?? "")) % STATE_COLORS.length];
  return (
    <div className="stack" style={{ gap: 4 }}>
      <div className="state-bar" role="img" aria-label={cuts.map((c) => `${timecode(c.t)} ${name(c.cls)}`).join(", ")}>
        {cuts.map((c, i) => {
          const end = i + 1 < cuts.length ? cuts[i + 1].t : total;
          return <span key={i} style={{ flexGrow: Math.max(0, end - c.t), background: color(c.cls) }} title={`${timecode(c.t)}–${timecode(end)} ${name(c.cls)}`} />;
        })}
      </div>
      <div className="row wrap" style={{ gap: 12, fontSize: 12 }}>
        <span className="mono faint">00:00</span>
        {classes.map((c) => (
          <span key={c} className="row" style={{ gap: 5 }}>
            <i className="state-dot" style={{ background: color(c) }} aria-hidden /> {name(c)}
          </span>
        ))}
        <span className="spacer" />
        <span className="mono faint">{timecode(total)}</span>
      </div>
    </div>
  );
}
