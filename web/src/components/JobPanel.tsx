import { AlertTriangle, CheckCircle2, CircleDashed, Loader2, PauseCircle, XCircle } from "lucide-react";
import { useState } from "react";
import { ApiError, api, usd } from "../api";
import { useP, type PartKey } from "../i18n.parts";
import type { Job } from "../types";

const TITLE: Record<Job["kind"], PartKey> = {
  ingest: "job.ingest",
  label: "job.label",
  track: "job.track",
  train: "job.train",
  package: "job.package",
  keyframes: "job.keyframes",
  pipeline: "job.pipeline",
  prelabel: "job.prelabel",
  photos: "job.photos",
  masks: "job.masks",
};

/** Long-operation panel: what is done, what is happening now, and whether it is safe to leave the page. */
export function JobPanel({ job, onChanged, onRaiseLimit }: { job: Job; onChanged: () => void; onRaiseLimit?: () => void }) {
  const [error, setError] = useState<string | null>(null);
  const t = useP();
  const p = job.progress;
  const total = p.total ?? 0;
  const done = p.done ?? 0;
  const pct = total ? Math.round((done / total) * 100) : 0;
  const code = (job.result as { code?: string } | null)?.code;

  async function act(fn: () => Promise<unknown>) {
    try {
      await fn();
      onChanged();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const status = {
    queued: { icon: <CircleDashed size={18} aria-hidden />, text: t("job.queued") },
    running: { icon: <Loader2 size={18} className="spin" aria-hidden />, text: t("job.running") },
    done: { icon: <CheckCircle2 size={18} color="var(--ok)" aria-hidden />, text: t("job.done") },
    failed: { icon: <XCircle size={18} color="var(--danger)" aria-hidden />, text: t("job.failed") },
    cancelled: { icon: <PauseCircle size={18} aria-hidden />, text: t("job.cancelled") },
    interrupted: { icon: <AlertTriangle size={18} color="var(--warn)" aria-hidden />, text: t("job.interrupted") },
  }[job.status];

  return (
    <section className={`card card-pad job ${job.status === "failed" ? "notice error" : ""}`} aria-live="polite">
      <div className="row">
        {status.icon}
        <b>{t(TITLE[job.kind])}</b>
        <span className="pill">{status.text}</span>
        <div className="spacer" />
        {(job.status === "running" || job.status === "queued") && (
          <button className="btn sm" onClick={() => void act(() => api.cancelJob(job.id))}>
            {t("job.stop")}
          </button>
        )}
      </div>
      {(job.status === "running" || job.status === "queued") && (
        <>
          <div className="progress" role="progressbar" aria-label={t(TITLE[job.kind])} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
            <div style={{ width: `${pct}%` }} />
          </div>
          <ul className="steps">
            <li>
              <CheckCircle2 size={15} color="var(--ok)" aria-hidden /> {t("job.doneOf", { done, total: total || "?" })}
              {p.cached ? t("job.cached", { n: p.cached }) : ""}
              {p.cost_usd !== undefined ? t("job.spent", { usd: usd(p.cost_usd) }) : ""}
            </li>
            <li>
              <Loader2 size={15} className="spin" aria-hidden /> {t("job.now")} {p.step ?? t("job.starting")}
            </li>
            <li className="muted">
              <CircleDashed size={15} aria-hidden /> {t("job.canLeave")}
            </li>
          </ul>
        </>
      )}
      {job.status === "failed" && (
        <div className="stack" style={{ gap: 8 }}>
          <div>{job.error}</div>
          {code === "budget_exceeded" && (
            <div className="row wrap">
              <span className="muted">{t("job.budgetSaved")}</span>
              {onRaiseLimit && (
                <button className="btn sm" onClick={onRaiseLimit}>
                  {t("job.raiseLimit")}
                </button>
              )}
            </div>
          )}
          {code !== "budget_exceeded" && job.kind !== "ingest" && (
            <div>
              <button className="btn sm" onClick={() => void act(() => api.resumeJob(job.id))}>
                {t("job.retry")}
              </button>
            </div>
          )}
        </div>
      )}
      {job.status === "interrupted" && (
        <div className="row wrap">
          <span className="muted">
            {t("job.interruptedNote")}
          </span>
          <button className="btn sm primary" onClick={() => void act(() => api.resumeJob(job.id))}>
            {t("job.continue")}
          </button>
        </div>
      )}
      {error && <div style={{ color: "var(--danger)" }}>{error}</div>}
    </section>
  );
}
