import { Download, Package } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, timecode } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { isActive } from "../hooks";
import { useLocale, useP, type PartKey } from "../i18n.parts";
import type { TrainRun } from "../types";

interface PackageMeta {
  version: string;
  package: { size_bytes: number; sha256: string; files: string[] };
  benchmark: { device: string; cpu_name: string; provider: string; frames: number; mean_ms: number; p95_ms: number; fps: number; imgsz: number; measured_at: string };
  edge_run: {
    events: { t: number; frame: number; track_id: string }[];
    frames: number;
    detections?: Record<string, number>;
    latency: { mean_ms: number; p95_ms: number; fps: number };
    /** Classification: photos get one class each, a video gets a state timeline. */
    task?: "classification";
    counts?: Record<string, number>;
    changes?: { t: number; frame: number; from: string | null; to: string }[];
    seconds_per_class?: Record<string, number>;
  };
  zone_version: number;
  rule_version: number;
}

const TARGETS: { id: string; label: PartKey; ready: boolean }[] = [
  { id: "cpu", label: "deploy.cpu", ready: true },
  { id: "jetson", label: "deploy.jetson", ready: false },
  { id: "rpi", label: "deploy.rpi", ready: false },
];

export function Deploy() {
  const ws = useWs();
  const p = ws.project;
  const [runs, setRuns] = useState<TrainRun[]>([]);
  const [error, setError] = useState<string | null>(null);
  const job = ws.latestJob("package");
  const t = useP();
  const locale = useLocale();

  const load = useCallback(() => api.trainStatus(p.id).then((s) => setRuns(s.runs)).catch((e: ApiError) => setError(e.message)), [p.id]);
  useEffect(() => {
    void load();
  }, [load, job?.status]);

  async function build() {
    setError(null);
    try {
      await api.startPackage(p.id);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const classify = p.task === "classification";
  const labels: Record<string, string> = Object.fromEntries((p.spec?.objects ?? []).map((o) => [o.name, o.label_ru]));
  const name = (c: string | null) => (c === null ? "—" : (labels[c] ?? c));
  const trained = runs.some((r) => r.kind === "train");
  const packages = runs.filter((r) => r.kind === "package");
  return (
    <div className="stack" style={{ gap: 18, maxWidth: 1100 }}>
      <section className="card card-pad stack">
        <h2 style={{ fontSize: 20 }}>{t("deploy.target")}</h2>
        <div className="stack" style={{ gap: 6 }}>
          {TARGETS.map((target) => (
            <label key={target.id} className="row" style={{ opacity: target.ready ? 1 : 0.6 }}>
              <input type="radio" name="target" defaultChecked={target.id === "cpu"} disabled={!target.ready} />
              {t(target.label)}
              {!target.ready && <span className="pill">{t("deploy.notInVersion")}</span>}
            </label>
          ))}
        </div>
        <p className="muted" style={{ margin: 0, fontSize: 14 }}>
          {classify ? t("deploy.aboutCls1") : p.media_kind === "images" ? t("deploy.aboutPhotos1") : t("deploy.about1")} <span className="mono">run.py</span>.{" "}
          {classify && p.media_kind !== "images" ? t("deploy.aboutCls2") : p.media_kind === "images" ? t("deploy.aboutPhotos2") : t("deploy.about2")}
        </p>
        {!trained && <div className="notice warn">{t("deploy.trainFirst")}</div>}
        <div>
          <button className="btn primary lg" disabled={!trained || isActive(job)} onClick={() => void build()}>
            <Package size={18} aria-hidden /> {t("deploy.build")}
          </button>
        </div>
      </section>
      {job && job.status !== "done" && <JobPanel job={job} onChanged={() => void ws.refreshJobs()} />}
      {error && <div className="notice error">{error}</div>}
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
              <div className="spacer" />
              <a className="btn sm" href={`/api/projects/${p.id}/packages/${r.id}/download`} download>
                <Download size={15} aria-hidden /> {t("deploy.download")}
              </a>
            </div>
            <div className="section-title">{t("deploy.measured")}</div>
            <div className="grid-3" style={{ gridTemplateColumns: "repeat(3, minmax(0,1fr))" }}>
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
            </div>
            <div className="section-title">
              {m.edge_run.changes ? t("deploy.edgeRunCls") : m.edge_run.detections || m.edge_run.counts ? t("deploy.edgeRunPhotos") : t("deploy.edgeRun")}
            </div>
            {m.edge_run.changes ? (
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
