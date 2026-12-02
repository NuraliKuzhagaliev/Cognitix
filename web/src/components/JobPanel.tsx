import { AlertTriangle, CheckCircle2, CircleDashed, Loader2, PauseCircle, XCircle } from "lucide-react";
import { useState } from "react";
import { ApiError, api, usd } from "../api";
import type { Job } from "../types";

const TITLE: Record<Job["kind"], string> = {
  ingest: "Обработка видео",
  label: "Разметка ключевых кадров Claude",
  track: "Трекинг и поиск событий",
  train: "Обучение модели",
  package: "Сборка пакета и замер на устройстве",
  keyframes: "Выбор ключевых кадров",
};

/** Long-operation panel: what is done, what is happening now, and whether it is safe to leave the page. */
export function JobPanel({ job, onChanged, onRaiseLimit }: { job: Job; onChanged: () => void; onRaiseLimit?: () => void }) {
  const [error, setError] = useState<string | null>(null);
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
    queued: { icon: <CircleDashed size={18} aria-hidden />, text: "В очереди" },
    running: { icon: <Loader2 size={18} className="spin" aria-hidden />, text: "Выполняется" },
    done: { icon: <CheckCircle2 size={18} color="var(--ok)" aria-hidden />, text: "Готово" },
    failed: { icon: <XCircle size={18} color="var(--danger)" aria-hidden />, text: "Ошибка" },
    cancelled: { icon: <PauseCircle size={18} aria-hidden />, text: "Остановлено" },
    interrupted: { icon: <AlertTriangle size={18} color="var(--warn)" aria-hidden />, text: "Прервано" },
  }[job.status];

  return (
    <section className={`card card-pad job ${job.status === "failed" ? "notice error" : ""}`} aria-live="polite">
      <div className="row">
        {status.icon}
        <b>{TITLE[job.kind]}</b>
        <span className="pill">{status.text}</span>
        <div className="spacer" />
        {(job.status === "running" || job.status === "queued") && (
          <button className="btn sm" onClick={() => void act(() => api.cancelJob(job.id))}>
            Остановить
          </button>
        )}
      </div>
      {(job.status === "running" || job.status === "queued") && (
        <>
          <div className="progress" role="progressbar" aria-label={TITLE[job.kind]} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
            <div style={{ width: `${pct}%` }} />
          </div>
          <ul className="steps">
            <li>
              <CheckCircle2 size={15} color="var(--ok)" aria-hidden /> Готово: {done} из {total || "?"}
              {p.cached ? ` (из кэша: ${p.cached}, бесплатно)` : ""}
              {p.cost_usd !== undefined ? ` · потрачено ${usd(p.cost_usd)}` : ""}
            </li>
            <li>
              <Loader2 size={15} className="spin" aria-hidden /> Сейчас: {p.step ?? "запуск"}
            </li>
            <li className="muted">
              <CircleDashed size={15} aria-hidden /> Можно уйти со страницы или закрыть вкладку: задача выполняется на
              сервере, результат сохранится в проекте.
            </li>
          </ul>
        </>
      )}
      {job.status === "failed" && (
        <div className="stack" style={{ gap: 8 }}>
          <div>{job.error}</div>
          {code === "budget_exceeded" && (
            <div className="row wrap">
              <span className="muted">Уже размеченные кадры сохранены. Повторный запуск продолжит с оставшихся.</span>
              {onRaiseLimit && (
                <button className="btn sm" onClick={onRaiseLimit}>
                  Изменить предел расходов
                </button>
              )}
            </div>
          )}
          {code !== "budget_exceeded" && job.kind !== "ingest" && (
            <div>
              <button className="btn sm" onClick={() => void act(() => api.resumeJob(job.id))}>
                Повторить
              </button>
            </div>
          )}
        </div>
      )}
      {job.status === "interrupted" && (
        <div className="row wrap">
          <span className="muted">
            Сервер перезапускался во время задачи. Готовые результаты сохранены; продолжение начнётся с того, что не
            сделано.
          </span>
          <button className="btn sm primary" onClick={() => void act(() => api.resumeJob(job.id))}>
            Продолжить
          </button>
        </div>
      )}
      {error && <div style={{ color: "var(--danger)" }}>{error}</div>}
    </section>
  );
}
