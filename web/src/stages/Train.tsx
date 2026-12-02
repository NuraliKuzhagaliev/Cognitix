import { Cpu, Download, Play } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { isActive } from "../hooks";
import type { Dataset, TrainRun } from "../types";

interface TrainMeta {
  metrics: { map50: number; map50_95: number; precision: number; recall: number };
  epochs: number;
  imgsz: number;
  device: string;
  duration_s: number;
  dataset_version: number;
  time_budget_min?: number | null;
  base_weights: string;
  ultralytics_version: string;
  engineer_plan: { architecture?: string; reason?: string; model_variant?: string; split?: string; risks?: string[]; error?: string } | null;
}

export function Train() {
  const ws = useWs();
  const p = ws.project;
  const [status, setStatus] = useState<{ ultralytics_available: boolean; runs: TrainRun[]; datasets: Dataset[] } | null>(null);
  const [epochs, setEpochs] = useState(100);
  const [engineer, setEngineer] = useState(true);
  const [budget, setBudget] = useState(15);
  const [error, setError] = useState<string | null>(null);
  const job = ws.latestJob("train");

  const load = useCallback(() => api.trainStatus(p.id).then(setStatus).catch((e: ApiError) => setError(e.message)), [p.id]);
  useEffect(() => {
    void load();
  }, [load, job?.status]);

  async function start() {
    setError(null);
    try {
      await api.startTrain(p.id, epochs, engineer, budget > 0 ? budget : null);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const ds = status?.datasets[0];
  const runs = (status?.runs ?? []).filter((r) => r.kind === "train");
  return (
    <div className="stack" style={{ gap: 18, maxWidth: 1100 }}>
      <section className="card card-pad stack">
        <div className="row">
          <h2 style={{ fontSize: 20 }}>Обучение детектора</h2>
          <div className="spacer" />
          {status && (status.ultralytics_available ? <span className="pill ok">✓ локальное обучение доступно</span> : <span className="pill danger">✕ ultralytics не установлен</span>)}
        </div>
        <p className="muted" style={{ margin: 0 }}>
          Архитектура выбирается по задаче: YOLO — детекция, U-Net — сегментация, ResNet — классификация. В этой версии
          реально обучается только детекция YOLO (yolo11n) на CPU этого компьютера. Валидация берёт непрерывный кусок
          конца ролика, чтобы соседние кадры не завышали оценку.
        </p>
        {!ds ? (
          <div className="notice warn">
            Нет версии датасета. Соберите её на этапе Validate.{" "}
            <button className="btn sm" onClick={() => ws.go("validate")}>
              К проверке
            </button>
          </div>
        ) : (
          <div className="row wrap">
            <span>
              Датасет <b className="mono">v{ds.version}</b>: {ds.stats.train} кадров обучение, {ds.stats.val} проверка, {ds.stats.boxes} рамок
            </span>
            <a className="btn sm ghost" href={ds.download_url} download>
              <Download size={15} aria-hidden /> YOLO + COCO
            </a>
          </div>
        )}
        {ds && ds.stats.train + ds.stats.val < 30 && (
          <div className="notice warn" style={{ fontSize: 14 }}>
            В датасете {ds.stats.train + ds.stats.val} кадров. Этого хватает, чтобы проверить весь цикл, но мало для
            надёжной модели: метрики на таком наборе завышены и неустойчивы.
          </div>
        )}
        <div className="row wrap">
          <label className="field" style={{ width: 220 }}>
            <span>Бюджет времени, мин (0 — без)</span>
            <input className="input mono" type="number" min={0} max={60} value={budget} onChange={(e) => setBudget(Number(e.target.value))} />
          </label>
          <label className="field" style={{ width: 200 }}>
            <span>Эпох (максимум)</span>
            <input className="input mono" type="number" min={1} max={200} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} />
          </label>
          <label className="row" style={{ gap: 6, marginTop: 20 }}>
            <input type="checkbox" checked={engineer} onChange={(e) => setEngineer(e.target.checked)} />
            Спросить ML-инженера Claude про архитектуру и риски
          </label>
          <div className="spacer" />
          <button className="btn primary lg" disabled={!ds || !status?.ultralytics_available || isActive(job)} onClick={() => void start()} style={{ marginTop: 18 }}>
            <Play size={18} aria-hidden /> Обучить локально
          </button>
        </div>
      </section>
      {job && job.status !== "done" && <JobPanel job={job} onChanged={() => void ws.refreshJobs()} />}
      {error && <div className="notice error">{error}</div>}

      <section className="card card-pad stack">
        <h2 className="section-title">Запуски</h2>
        {runs.length === 0 && <p className="muted" style={{ margin: 0 }}>Запусков ещё не было. Метрики появятся только после фактического обучения.</p>}
        {runs.map((r) => {
          const m = r.meta as unknown as TrainMeta;
          return (
            <div key={r.id} className="card card-pad stack" style={{ background: "var(--bg)" }}>
              <div className="row wrap">
                <Cpu size={16} aria-hidden />
                <b>{new Date(r.created_at * 1000).toLocaleString("ru-RU")}</b>
                <span className="pill mono">датасет v{m.dataset_version}</span>
                <span className="pill mono">{m.base_weights.split(/[\\/]/).pop()}</span>
                <span className="pill mono">
                  {m.epochs} эп. · {m.imgsz}px · {m.device}
                </span>
                <span className="pill mono">{m.duration_s.toFixed(0)} с</span>
              </div>
              <div className="grid-3" style={{ gridTemplateColumns: "repeat(4, minmax(0,1fr))" }}>
                <div className="stat">
                  <b>{m.metrics.map50.toFixed(3)}</b>
                  <span>mAP50 (проверка)</span>
                </div>
                <div className="stat">
                  <b>{m.metrics.map50_95.toFixed(3)}</b>
                  <span>mAP50-95</span>
                </div>
                <div className="stat">
                  <b>{m.metrics.precision.toFixed(3)}</b>
                  <span>precision</span>
                </div>
                <div className="stat">
                  <b>{m.metrics.recall.toFixed(3)}</b>
                  <span>recall</span>
                </div>
              </div>
              {m.engineer_plan && !m.engineer_plan.error && (
                <div style={{ fontSize: 14 }}>
                  <b>ML-инженер:</b> {m.engineer_plan.architecture?.toUpperCase()} ({m.engineer_plan.model_variant}) — {m.engineer_plan.reason}
                  {m.engineer_plan.risks && m.engineer_plan.risks.length > 0 && <div className="muted">Риски: {m.engineer_plan.risks.join("; ")}</div>}
                </div>
              )}
              <div className="faint mono" style={{ fontSize: 12 }}>
                ultralytics {m.ultralytics_version}
              </div>
            </div>
          );
        })}
        {runs.length > 0 && (
          <div>
            <button className="btn" onClick={() => ws.go("deploy")}>
              К развёртыванию
            </button>
          </div>
        )}
      </section>
    </div>
  );
}
