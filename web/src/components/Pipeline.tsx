import { CheckCircle2, Circle, Hand, Loader2, Play, Workflow, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, usd } from "../api";
import { useT, type MsgKey } from "../i18n";
import { usePl, type PlKey } from "../i18n.pipeline";
import type { PipelineStatus, PipelineStep } from "../types";
import { useWs } from "./context";

const ACTIVE = new Set(["queued", "running"]);

/** Header button: opens the one-click pipeline dialog; spins while a pipeline run is active. */
export function PipelineButton() {
  const ws = useWs();
  const t = usePl();
  const [open, setOpen] = useState(false);
  const job = ws.latestJob("pipeline");
  const running = !!job && ACTIVE.has(job.status);
  return (
    <>
      <button className="btn primary sm pl-btn" onClick={() => setOpen(true)} aria-haspopup="dialog">
        {running ? <Loader2 size={15} className="spin" aria-hidden /> : <Workflow size={15} aria-hidden />}
        {t("pl.button")}
      </button>
      {open && <PipelineDialog onClose={() => setOpen(false)} />}
    </>
  );
}

function StepIcon({ step }: { step: PipelineStep }) {
  if (step.status === "done") return <CheckCircle2 size={18} color="var(--ok)" aria-hidden />;
  if (step.status === "running") return <Loader2 size={18} className="spin" color="var(--accent)" aria-hidden />;
  if (step.status === "waiting_human") return <Hand size={18} color="var(--warn)" aria-hidden />;
  return <Circle size={18} className="faint" aria-hidden />;
}

function PipelineDialog({ onClose }: { onClose: () => void }) {
  const ws = useWs();
  const t = usePl();
  const tt = useT();
  const pid = ws.project.id;
  const [st, setSt] = useState<PipelineStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [minutes, setMinutes] = useState("15");

  const load = useCallback(async () => {
    try {
      setSt(await api.pipeline(pid));
    } catch (e) {
      setError((e as ApiError).message);
    }
  }, [pid]);

  const running = !!st?.job && ACTIVE.has(st.job.status);
  useEffect(() => {
    void load();
    const id = window.setInterval(() => void load(), running ? 1200 : 4000);
    return () => window.clearInterval(id);
  }, [load, running]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  async function run(approved?: number) {
    setBusy(true);
    setError(null);
    try {
      const m = Math.max(1, Math.min(60, Math.round(Number(minutes)) || 15));
      setMinutes(String(m));
      await api.runPipeline(pid, { approved_usd: approved, train_minutes: m });
      await ws.refreshJobs();
      await load();
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setBusy(false);
    }
  }

  async function stop() {
    if (!st?.job) return;
    try {
      await api.cancelJob(st.job.id);
      await load();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const lastPipeline = ws.latestJob("pipeline");
  const failed = lastPipeline?.status === "failed" ? lastPipeline.error : null;
  const next = st?.next ?? null;
  const progress = st?.job?.progress;
  const currentId = progress?.step_id;
  const sub = progress?.sub;
  const trainPending = !!st && st.steps.some((s) => s.id === "train" && s.status !== "done");

  function hint(step: PipelineStep): string | null {
    if (step.status === "done") return null;
    if (step.id === "video" && step.status === "waiting_human") return t("pl.hint.video");
    if (step.id === "zone") return t("pl.hint.zone");
    if (step.id === "review")
      return step.detail.queue ? t("pl.hint.review", { n: step.detail.queue }) : t("pl.hint.reviewFirst");
    if (step.id === "label" && step.status === "todo" && (step.detail.estimate_usd ?? 0) > 0)
      return (step.detail.max_usd ?? 0) > (step.detail.estimate_usd ?? 0)
        ? t("pl.hint.costMax", { frames: step.detail.frames_to_pay ?? 0, usd: usd(step.detail.estimate_usd), max: usd(step.detail.max_usd) })
        : t("pl.hint.cost", { frames: step.detail.frames_to_pay ?? 0, usd: usd(step.detail.estimate_usd) });
    return null;
  }

  function action() {
    if (!st) return null;
    if (running) {
      return (
        <div className="stack" style={{ gap: 8 }}>
          <div className="row">
            <Loader2 size={16} className="spin" aria-hidden />
            <span>
              {t("pl.now", { step: currentId && currentId !== "done" ? t(`pl.step.${currentId}` as PlKey) : "…" })}
            </span>
            {sub?.total ? <span className="faint mono">{t("pl.sub.progress", { done: sub.done ?? 0, total: sub.total })}</span> : null}
            <div className="spacer" />
            <button className="btn sm" onClick={() => void stop()}>
              {t("pl.stop")}
            </button>
          </div>
          <div
            className="progress"
            role="progressbar"
            aria-label={t("pl.title")}
            aria-valuemin={0}
            aria-valuemax={progress?.total ?? 0}
            aria-valuenow={progress?.done ?? 0}
          >
            <div style={{ width: `${progress?.total ? Math.round(((progress.done ?? 0) / progress.total) * 100) : 0}%` }} />
          </div>
        </div>
      );
    }
    if (st.done || !next) {
      return (
        <div className="row wrap">
          <span className="pill ok">{t("pl.step.done")}</span>
          <span>{t("pl.allDone")}</span>
          <div className="spacer" />
          <button className="btn primary" onClick={() => { ws.go("deploy"); onClose(); }}>
            {t("pl.toDeploy")}
          </button>
        </div>
      );
    }
    if (next.status === "waiting_human" || next.status === "running") {
      return (
        <div className="row wrap">
          <div className="spacer" />
          <button className="btn primary" onClick={() => { ws.go(next.stage); onClose(); }}>
            {t("pl.open", { stage: tt(`stage.${next.stage}` as MsgKey) })}
          </button>
        </div>
      );
    }
    // Approve the worst case: if Claude's check of the free detector fails, it labels those frames too.
    const cost = next.id === "label" ? Math.max(next.detail.estimate_usd ?? 0, next.detail.max_usd ?? 0) : 0;
    const started = st.steps.some((s) => s.status === "done");
    return (
      <div className="row wrap">
        {trainPending && (
          <label className="row faint" style={{ gap: 6, fontSize: 13 }}>
            {t("pl.trainMinutes")}
            <input
              type="number"
              min={1}
              max={60}
              value={minutes}
              onChange={(e) => setMinutes(e.target.value)}
              style={{ width: 64 }}
            />
          </label>
        )}
        <div className="spacer" />
        <button className="btn primary" disabled={busy} onClick={() => void run(cost > 0 ? cost : undefined)}>
          {busy ? <Loader2 size={16} className="spin" aria-hidden /> : <Play size={16} aria-hidden />}
          {cost > 0 ? t("pl.approve", { usd: usd(cost) }) : started ? t("pl.continue") : t("pl.run")}
        </button>
      </div>
    );
  }

  return (
    <div className="modal-back" onClick={onClose}>
      <div
        className="card card-pad modal stack"
        role="dialog"
        aria-modal="true"
        aria-labelledby="pl-h"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="row">
          <Workflow size={18} aria-hidden className="muted" />
          <h2 id="pl-h" style={{ margin: 0, fontSize: 18 }}>
            {t("pl.title")}
          </h2>
          <div className="spacer" />
          <button className="btn ghost sm" onClick={onClose} aria-label={t("pl.close")}>
            <X size={16} aria-hidden />
          </button>
        </div>
        <p className="muted" style={{ margin: 0, fontSize: 14 }}>
          {t("pl.sub")}
        </p>
        {!st && !error && <p className="muted">{t("pl.loading")}</p>}
        {st && (
          <ol className="pl-steps">
            {st.steps.map((s) => {
              const h = hint(s);
              const isCurrent = running ? currentId === s.id : next?.id === s.id;
              return (
                <li key={s.id} className={`pl-step ${isCurrent ? "current" : ""} ${s.status}`}>
                  <StepIcon step={running && currentId === s.id ? { ...s, status: "running" } : s} />
                  <div style={{ minWidth: 0 }}>
                    <div className="pl-step-title">{t(`pl.step.${s.id}` as PlKey)}</div>
                    {h && isCurrent && <div className="faint pl-step-hint">{h}</div>}
                  </div>
                  <span className={`pill ${s.status === "done" ? "ok" : s.status === "waiting_human" ? "warn" : ""}`}>
                    {t(`pl.status.${running && currentId === s.id ? "running" : s.status}` as PlKey)}
                  </span>
                </li>
              );
            })}
          </ol>
        )}
        {failed && !running && <div className="notice error">{t("pl.failed", { error: failed })}</div>}
        {error && <div className="notice error">{error}</div>}
        {action()}
      </div>
    </div>
  );
}
