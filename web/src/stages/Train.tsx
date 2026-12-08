import { Cpu, Download, Play } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { PlanLine, TrainPlanCard } from "../components/TrainPlan";
import { isActive } from "../hooks";
import { useLocale, useP } from "../i18n.parts";
import type { PlanSummary, TrainStatus } from "../types";

interface TrainMeta {
  metrics: { map50: number; map50_95: number; precision: number; recall: number };
  epochs: number;
  imgsz: number;
  device: string;
  duration_s: number;
  dataset_version: number;
  best_epoch?: number | null;
  stop_reason?: "converged" | "time_cap" | "epochs" | null;
  tiling?: { tile: number; overlap: number; tiny_share: number } | null;
  full_frame_eval?: { images: number; plain: FrameEval; tiled?: FrameEval } | null;
  base_weights: string;
  ultralytics_version: string;
  engineer_plan: { architecture?: string; reason?: string; model_variant?: string; split?: string; risks?: string[]; error?: string } | null;
  plan?: PlanSummary | null;
}

interface FrameEval {
  precision: number;
  recall: number;
  tiny_recall: number | null;
  tiny_objects: number;
}

interface ClsMeta {
  task: "classification";
  arch: string;
  metrics: {
    accuracy: number;
    balanced_accuracy: number;
    val_loss: number;
    per_class: Record<string, { precision: number | null; recall: number | null; support: number }>;
    confusion: number[][];
  };
  classes: string[];
  epochs: number;
  imgsz: number;
  device: string;
  duration_s: number;
  dataset_version: number;
  best_epoch: number;
  stop_reason: "converged" | "time_cap" | "epochs";
  base_weights: string;
  train_images: number;
  val_images: number;
  plan?: PlanSummary | null;
}

interface SegMeta {
  task: "segmentation";
  arch: string;
  metrics: {
    miou: number;
    pixel_accuracy: number;
    background_iou: number | null;
    val_loss: number;
    per_class: Record<string, { iou: number | null; pixels_val: number; pixels_pred: number }>;
  };
  classes: string[];
  epochs: number;
  imgsz: number;
  device: string;
  duration_s: number;
  dataset_version: number;
  best_epoch: number;
  stop_reason: "converged" | "time_cap" | "epochs";
  base_weights: string;
  train_images: number;
  val_images: number;
  plan?: PlanSummary | null;
}

type TilingMode = "auto" | "on" | "off";

export function Train() {
  const ws = useWs();
  const p = ws.project;
  const [status, setStatus] = useState<TrainStatus | null>(null);
  const classify = p.task === "classification";
  const segment = p.task === "segmentation";
  const noTiling = classify || segment; // tiles are for small boxes, so detection only
  const labels = Object.fromEntries((p.spec?.objects ?? []).map((o) => [o.name, o.label_ru]));
  const [epochs, setEpochs] = useState(classify ? 100 : 300);
  const [patience, setPatience] = useState(classify ? 15 : 25);
  const [tiling, setTiling] = useState<TilingMode>("auto");
  const [error, setError] = useState<string | null>(null);
  const job = ws.latestJob("train");
  const t = useP();
  const locale = useLocale();

  const load = useCallback(() => api.trainStatus(p.id).then(setStatus).catch((e: ApiError) => setError(e.message)), [p.id]);
  useEffect(() => {
    void load();
  }, [load, job?.status]);

  async function start() {
    setError(null);
    try {
      await api.startTrain(p.id, { epochs, patience, tiling });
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
        <div className="row wrap">
          <h2 style={{ fontSize: 20 }}>{classify ? t("train.titleCls") : segment ? t("train.titleSeg") : t("train.title")}</h2>
          <div className="spacer" />
          {status &&
            (status.can_train ? (
              <span className="pill ok">{t("train.localOk")}</span>
            ) : (
              <span className="pill danger">{t("plan.noTrainer", { pkg: p.task === "detection" ? "ultralytics" : "torch + torchvision" })}</span>
            ))}
        </div>
        <p className="muted" style={{ margin: 0 }}>
          {classify ? t("train.aboutCls") : segment ? t("train.aboutSeg") : t("train.about")}
        </p>
        {!ds ? (
          <div className="notice warn">
            {t("train.noDataset")}{" "}
            <button className="btn sm" onClick={() => ws.go("validate")}>
              {t("train.toValidate")}
            </button>
          </div>
        ) : (
          <div className="row wrap">
            <span>
              {t("train.dataset")} <b className="mono">v{ds.version}</b>:{" "}
              {ds.stats.per_class
                ? t("train.datasetStatsCls", {
                    train: ds.stats.train,
                    val: ds.stats.val,
                    per: Object.entries(ds.stats.per_class)
                      .map(([c, n]) => `${labels[c] ?? c} ${n.train}+${n.val}`)
                      .join(", "),
                  })
                : ds.stats.task === "segmentation"
                  ? t("train.datasetStatsSeg", { train: ds.stats.mask_images_train ?? 0, val: ds.stats.mask_images_val ?? 0, masks: ds.stats.masks ?? 0 })
                  : t("train.datasetStats", { train: ds.stats.train, val: ds.stats.val, boxes: ds.stats.boxes ?? 0 })}
            </span>
            <a className="btn sm ghost" href={ds.download_url} download>
              <Download size={15} aria-hidden />{" "}
              {ds.stats.per_class ? t("train.datasetFormat") : ds.stats.task === "segmentation" ? t("train.datasetFormatSeg") : "YOLO + COCO"}
            </a>
          </div>
        )}
        {ds && ds.stats.train + ds.stats.val < 30 && (
          <div className="notice warn" style={{ fontSize: 14 }}>
            {t("train.smallDataset", { n: ds.stats.train + ds.stats.val })}
          </div>
        )}
        <p className="faint" style={{ margin: 0, fontSize: 14 }}>
          {t("train.converge")}
        </p>
      </section>
      {ds && status && (
        <TrainPlanCard
          pid={p.id}
          task={p.task}
          plan={status.plan}
          catalog={status.catalog}
          estimateUsd={status.plan_estimate_usd}
          canTrain={status.can_train}
          busy={isActive(job)}
          onChanged={async () => {
            await load();
            await ws.refreshJobs();
          }}
        />
      )}
      <section className="card card-pad stack">
        <details className="plan-defaults">
          <summary>{t("plan.defaults", { arch: status?.catalog.default.architecture ?? "—", size: status?.catalog.default.imgsz ?? "—" })}</summary>
        <div className="row wrap" style={{ marginTop: 12 }}>
          <label className="field" style={{ width: 200 }}>
            <span>{t("train.epochs")}</span>
            <input className="input mono" type="number" min={1} max={1000} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} />
          </label>
          <label className="field" style={{ width: 280 }}>
            <span>{t("train.patience")}</span>
            <input className="input mono" type="number" min={1} max={100} value={patience} onChange={(e) => setPatience(Number(e.target.value))} />
          </label>
          {!noTiling && (
          <label className="field" style={{ width: 230 }}>
            <span>{t("train.tiling")}</span>
            <select className="input" value={tiling} onChange={(e) => setTiling(e.target.value as TilingMode)}>
              <option value="auto">{t("train.tilingAuto")}</option>
              <option value="on">{t("train.tilingOn")}</option>
              <option value="off">{t("train.tilingOff")}</option>
            </select>
          </label>
          )}
          <div className="spacer" />
          <button className="btn lg" disabled={!ds || !status?.can_train || isActive(job)} onClick={() => void start()} style={{ marginTop: 18 }}>
            <Play size={18} aria-hidden /> {t("train.start")}
          </button>
        </div>
        </details>
      </section>
      {job && job.status !== "done" && <JobPanel job={job} onChanged={() => void ws.refreshJobs()} />}
      {error && <div className="notice error">{error}</div>}

      <section className="card card-pad stack">
        <h2 className="section-title">{t("train.runs")}</h2>
        {runs.length === 0 && <p className="muted" style={{ margin: 0 }}>{t("train.noRuns")}</p>}
        {runs.map((r) => {
          if ((r.meta as { task?: string }).task === "classification") return <ClsRun key={r.id} m={r.meta as unknown as ClsMeta} at={r.created_at} labels={labels} />;
          if ((r.meta as { task?: string }).task === "segmentation") return <SegRun key={r.id} m={r.meta as unknown as SegMeta} at={r.created_at} labels={labels} />;
          const m = r.meta as unknown as TrainMeta;
          return (
            <div key={r.id} className="card card-pad stack" style={{ background: "var(--bg)" }}>
              <div className="row wrap">
                <Cpu size={16} aria-hidden />
                <b>{new Date(r.created_at * 1000).toLocaleString(locale)}</b>
                <span className="pill mono">{t("train.runDataset", { v: m.dataset_version })}</span>
                <span className="pill mono pill-wrap">{m.base_weights.split(/[\\/]/).pop()}</span>
                <span className="pill mono">
                  {m.epochs} {t("train.epochsShort")} · {m.imgsz}px · {m.device}
                </span>
                <span className="pill mono">
                  {m.duration_s < 600 ? `${m.duration_s.toFixed(0)} ${t("train.seconds")}` : `${(m.duration_s / 60).toFixed(0)} ${t("train.minutes")}`}
                </span>
                {m.stop_reason && (
                  <span className="faint" style={{ fontSize: 13 }}>
                    {m.stop_reason === "converged"
                      ? t("train.stopConverged", { n: m.best_epoch ?? "—" })
                      : m.stop_reason === "time_cap"
                        ? t("train.stopCap", { n: m.best_epoch ?? "—" })
                        : t("train.stopEpochs")}
                  </span>
                )}
              </div>
              <div className="grid-3" style={{ gridTemplateColumns: "repeat(4, minmax(0,1fr))" }}>
                <div className="stat">
                  <b>{m.metrics.map50.toFixed(3)}</b>
                  <span>{t("train.map50")}</span>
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
              {m.tiling && (
                <div style={{ fontSize: 14 }}>
                  {t("train.tiled", { share: `${Math.round(m.tiling.tiny_share * 100)}%`, tile: m.tiling.tile })}
                </div>
              )}
              {m.full_frame_eval && (
                <div style={{ fontSize: 14 }}>
                  <div className="muted">{t("train.fullEval", { n: m.full_frame_eval.images })}</div>
                  <EvalLine label={t("train.evalPlain")} e={m.full_frame_eval.plain} />
                  {m.full_frame_eval.tiled && <EvalLine label={t("train.evalTiled")} e={m.full_frame_eval.tiled} />}
                </div>
              )}
              <PlanLine plan={m.plan} />
              {m.engineer_plan && !m.engineer_plan.error && (
                <div style={{ fontSize: 14 }}>
                  <b>{t("train.engineer")}</b> {m.engineer_plan.architecture?.toUpperCase()} ({m.engineer_plan.model_variant}) — {m.engineer_plan.reason}
                  {m.engineer_plan.risks && m.engineer_plan.risks.length > 0 && <div className="muted">{t("train.risks")} {m.engineer_plan.risks.join("; ")}</div>}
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
              {t("train.toDeploy")}
            </button>
          </div>
        )}
      </section>
    </div>
  );
}

function EvalLine({ label, e }: { label: string; e: FrameEval }) {
  const t = useP();
  return (
    <div className="mono" style={{ fontSize: 13 }}>
      {label}: {t("train.evalLine", { p: e.precision.toFixed(3), r: e.recall.toFixed(3) })}
      {e.tiny_recall !== null && e.tiny_objects > 0 && t("train.evalTiny", { r: Math.round(e.tiny_recall * e.tiny_objects), n: e.tiny_objects })}
    </div>
  );
}

function SegRun({ m, at, labels }: { m: SegMeta; at: number; labels: Record<string, string> }) {
  const t = useP();
  const locale = useLocale();
  const pct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(1)}%`);
  return (
    <div className="card card-pad stack" style={{ background: "var(--bg)" }}>
      <div className="row wrap">
        <Cpu size={16} aria-hidden />
        <b>{new Date(at * 1000).toLocaleString(locale)}</b>
        <span className="pill mono">{t("train.runDataset", { v: m.dataset_version })}</span>
        <span className="pill mono pill-wrap">{m.base_weights}</span>
        <span className="pill mono">
          {m.epochs} {t("train.epochsShort")} · {m.imgsz}px · {m.device === "cpu" ? "CPU" : "GPU"}
        </span>
        <span className="pill mono">
          {m.duration_s < 600 ? `${m.duration_s.toFixed(0)} ${t("train.seconds")}` : `${(m.duration_s / 60).toFixed(0)} ${t("train.minutes")}`}
        </span>
        <span className="faint" style={{ fontSize: 13 }}>
          {m.stop_reason === "converged"
            ? t("train.stopConverged", { n: m.best_epoch })
            : m.stop_reason === "time_cap"
              ? t("train.stopCap", { n: m.best_epoch })
              : t("train.stopEpochs")}
        </span>
      </div>
      <PlanLine plan={m.plan} />
      <div className="grid-3" style={{ gridTemplateColumns: "repeat(3, minmax(0,1fr))" }}>
        <div className="stat">
          <b>{pct(m.metrics.miou)}</b>
          <span>{t("train.miou")}</span>
        </div>
        <div className="stat">
          <b>{pct(m.metrics.pixel_accuracy)}</b>
          <span>{t("train.pixelAccuracy")}</span>
        </div>
        <div className="stat">
          <b>
            {m.train_images} / {m.val_images}
          </b>
          <span>{t("train.trainVal")}</span>
        </div>
      </div>
      <div>
        <div className="section-title">{t("train.perClass")}</div>
        <table className="cls-table">
          <thead>
            <tr>
              <th scope="col" />
              <th scope="col">IoU</th>
              <th scope="col">{t("train.pixelsVal")}</th>
              <th scope="col">{t("train.pixelsPred")}</th>
            </tr>
          </thead>
          <tbody>
            {m.classes.map((c) => {
              const pc = m.metrics.per_class[c];
              return (
                <tr key={c}>
                  <th scope="row">{labels[c] ?? c}</th>
                  <td className="mono">{pct(pc?.iou ?? null)}</td>
                  <td className="mono">{(pc?.pixels_val ?? 0).toLocaleString(locale)}</td>
                  <td className="mono">{(pc?.pixels_pred ?? 0).toLocaleString(locale)}</td>
                </tr>
              );
            })}
            {m.metrics.background_iou !== null && (
              <tr>
                <th scope="row" className="muted">
                  {t("train.background")}
                </th>
                <td className="mono">{pct(m.metrics.background_iou)}</td>
                <td />
                <td />
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="faint mono" style={{ fontSize: 12 }}>
        {m.arch} · torchvision · ONNX
      </div>
    </div>
  );
}

function ClsRun({ m, at, labels }: { m: ClsMeta; at: number; labels: Record<string, string> }) {
  const t = useP();
  const locale = useLocale();
  const name = (c: string) => labels[c] ?? c;
  const pct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(1)}%`);
  return (
    <div className="card card-pad stack" style={{ background: "var(--bg)" }}>
      <div className="row wrap">
        <Cpu size={16} aria-hidden />
        <b>{new Date(at * 1000).toLocaleString(locale)}</b>
        <span className="pill mono">{t("train.runDataset", { v: m.dataset_version })}</span>
        <span className="pill mono pill-wrap">{m.base_weights}</span>
        <span className="pill mono">
          {m.epochs} {t("train.epochsShort")} · {m.imgsz}px · {m.device === "cpu" ? "CPU" : "GPU"}
        </span>
        <span className="pill mono">
          {m.duration_s < 600 ? `${m.duration_s.toFixed(0)} ${t("train.seconds")}` : `${(m.duration_s / 60).toFixed(0)} ${t("train.minutes")}`}
        </span>
        <span className="faint" style={{ fontSize: 13 }}>
          {m.stop_reason === "converged"
            ? t("train.stopConverged", { n: m.best_epoch })
            : m.stop_reason === "time_cap"
              ? t("train.stopCap", { n: m.best_epoch })
              : t("train.stopEpochs")}
        </span>
      </div>
      <PlanLine plan={m.plan} />
      <div className="grid-3" style={{ gridTemplateColumns: "repeat(3, minmax(0,1fr))" }}>
        <div className="stat">
          <b>{pct(m.metrics.accuracy)}</b>
          <span>{t("train.accuracy")}</span>
        </div>
        <div className="stat">
          <b>{pct(m.metrics.balanced_accuracy)}</b>
          <span>{t("train.balanced")}</span>
        </div>
        <div className="stat">
          <b>
            {m.train_images} / {m.val_images}
          </b>
          <span>{t("train.trainVal")}</span>
        </div>
      </div>
      <div className="grid-2" style={{ gap: 14 }}>
        <div>
          <div className="section-title">{t("train.perClass")}</div>
          <table className="cls-table">
            <thead>
              <tr>
                <th scope="col" />
                <th scope="col">precision</th>
                <th scope="col">recall</th>
                <th scope="col">{t("train.support")}</th>
              </tr>
            </thead>
            <tbody>
              {m.classes.map((c) => {
                const pc = m.metrics.per_class[c];
                return (
                  <tr key={c}>
                    <th scope="row">{name(c)}</th>
                    <td className="mono">{pct(pc?.precision ?? null)}</td>
                    <td className="mono">{pct(pc?.recall ?? null)}</td>
                    <td className="mono">{pc?.support ?? 0}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div>
          <div className="section-title">{t("train.confusion")}</div>
          <table className="cls-table">
            <thead>
              <tr>
                <th scope="col" />
                {m.classes.map((c) => (
                  <th key={c} scope="col">
                    {name(c)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {m.metrics.confusion.map((row, i) => (
                <tr key={m.classes[i]}>
                  <th scope="row">{name(m.classes[i])}</th>
                  {row.map((n, j) => (
                    <td key={j} className={`mono ${i === j ? "diag" : n > 0 ? "miss" : ""}`}>
                      {n}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div className="faint mono" style={{ fontSize: 12 }}>
        {m.arch} · torchvision · ONNX
      </div>
    </div>
  );
}
