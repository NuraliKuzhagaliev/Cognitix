import { Download, Package } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, timecode } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { isActive } from "../hooks";
import type { TrainRun } from "../types";

interface PackageMeta {
  version: string;
  package: { size_bytes: number; sha256: string; files: string[] };
  benchmark: { device: string; cpu_name: string; provider: string; frames: number; mean_ms: number; p95_ms: number; fps: number; imgsz: number; measured_at: string };
  edge_run: { events: { t: number; frame: number; track_id: string }[]; frames: number; latency: { mean_ms: number; p95_ms: number; fps: number } };
  zone_version: number;
  rule_version: number;
}

const TARGETS = [
  { id: "cpu", label: "Этот компьютер — CPU (ONNX Runtime)", ready: true },
  { id: "jetson", label: "NVIDIA Jetson — TensorRT", ready: false },
  { id: "rpi", label: "Raspberry Pi 5 — ONNX Runtime ARM", ready: false },
];

export function Deploy() {
  const ws = useWs();
  const p = ws.project;
  const [runs, setRuns] = useState<TrainRun[]>([]);
  const [error, setError] = useState<string | null>(null);
  const job = ws.latestJob("package");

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

  const trained = runs.some((r) => r.kind === "train");
  const packages = runs.filter((r) => r.kind === "package");
  return (
    <div className="stack" style={{ gap: 18, maxWidth: 1100 }}>
      <section className="card card-pad stack">
        <h2 style={{ fontSize: 20 }}>Целевое устройство</h2>
        <div className="stack" style={{ gap: 6 }}>
          {TARGETS.map((t) => (
            <label key={t.id} className="row" style={{ opacity: t.ready ? 1 : 0.6 }}>
              <input type="radio" name="target" defaultChecked={t.id === "cpu"} disabled={!t.ready} />
              {t.label}
              {!t.ready && <span className="pill">не в этой версии</span>}
            </label>
          ))}
        </div>
        <p className="muted" style={{ margin: 0, fontSize: 14 }}>
          Пакет содержит модель ONNX, предобработку, классы, зону и правило события, runtime и CLI <span className="mono">run.py</span>.
          На устройстве видео обрабатывается автономно, без подключения к Claude.
        </p>
        {!trained && <div className="notice warn">Сначала обучите модель на этапе Train.</div>}
        <div>
          <button className="btn primary lg" disabled={!trained || isActive(job)} onClick={() => void build()}>
            <Package size={18} aria-hidden /> Собрать пакет и замерить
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
              <b>Пакет для CPU</b>
              <span className="muted mono" style={{ fontSize: 12 }}>
                {(m.package.size_bytes / 1e6).toFixed(1)} МБ · sha256 {m.package.sha256.slice(0, 12)}…
              </span>
              <div className="spacer" />
              <a className="btn sm" href={`/api/projects/${p.id}/packages/${r.id}/download`} download>
                <Download size={15} aria-hidden /> Скачать
              </a>
            </div>
            <div className="section-title">Измерено на этом устройстве</div>
            <div className="grid-3" style={{ gridTemplateColumns: "repeat(3, minmax(0,1fr))" }}>
              <div className="stat">
                <b className="mono">{m.benchmark.mean_ms.toFixed(1)} мс</b>
                <span>средняя задержка на кадр</span>
              </div>
              <div className="stat">
                <b className="mono">{m.benchmark.p95_ms.toFixed(1)} мс</b>
                <span>p95</span>
              </div>
              <div className="stat">
                <b className="mono">{m.benchmark.fps.toFixed(1)}</b>
                <span>кадров в секунду</span>
              </div>
            </div>
            <div className="muted" style={{ fontSize: 13 }}>
              {m.benchmark.cpu_name} · {m.benchmark.provider} · {m.benchmark.frames} кадров · вход {m.benchmark.imgsz}px ·{" "}
              {new Date(m.benchmark.measured_at).toLocaleString("ru-RU")}
            </div>
            <div className="section-title">Автономный прогон пакета по видео проекта</div>
            <div style={{ fontSize: 14 }}>
              {m.edge_run.events.length} событий на {m.edge_run.frames} кадрах (детектор → трекер → правило; зона v{m.zone_version}, правило v
              {m.rule_version}):{" "}
              <span className="mono">{m.edge_run.events.map((e) => timecode(e.t)).join(", ") || "—"}</span>
            </div>
          </section>
        );
      })}
    </div>
  );
}
