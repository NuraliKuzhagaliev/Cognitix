import { ArrowRight, Sparkles } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, timecode, usd } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { isActive } from "../hooks";
import type { Estimate, Frame } from "../types";

export function Discover() {
  const ws = useWs();
  const p = ws.project;
  const [frames, setFrames] = useState<Frame[] | null>(null);
  const [est, setEst] = useState<Estimate | null>(null);
  const [limit, setLimit] = useState<string>(p.budget_limit_usd?.toString() ?? "");
  const [error, setError] = useState<string | null>(null);
  const [count, setCount] = useState(16);
  const label = ws.latestJob("label");
  const kf = ws.latestJob("keyframes");

  const load = useCallback(async () => {
    if (p.video?.status !== "ready") return;
    try {
      const [f, e] = await Promise.all([api.frames(p.id), p.spec ? api.estimate(p.id) : Promise.resolve(null)]);
      setFrames(f.frames);
      setEst(e);
    } catch (err) {
      setError((err as ApiError).message);
    }
  }, [p.id, p.video?.status, p.spec]);

  useEffect(() => {
    void load();
  }, [load, p.counts.frames_proposed, label?.status, label?.progress.done, kf?.status]);

  async function reselect() {
    setError(null);
    try {
      await api.reselectKeyframes(p.id, count);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function saveLimit() {
    const v = limit.trim();
    try {
      const next = v === "" ? await api.patchProject(p.id, { clear_budget: true }) : await api.patchProject(p.id, { budget_limit_usd: Number(v) });
      ws.setProject(next);
      setEst(await api.estimate(p.id));
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function start() {
    setError(null);
    try {
      await api.startLabeling(p.id);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  if (p.video?.status !== "ready") {
    return (
      <div className="card empty">
        <h2>Сначала нужно видео</h2>
        <p className="muted">Ключевые кадры выбираются из загруженного ролика.</p>
        <button className="btn primary" onClick={() => ws.go("describe")}>
          К этапу Describe
        </button>
      </div>
    );
  }

  const overLimit = est && p.budget_limit_usd !== null && est.project_spent_usd + est.estimate_usd > p.budget_limit_usd;
  const overKey = est && est.estimate_usd > est.key_remaining_usd;
  return (
    <div className="stack" style={{ gap: 18 }}>
      <div className="grid-3">
        <section className="card card-pad stack" style={{ gridColumn: "span 2" }}>
          <div className="row">
            <h2 style={{ fontSize: 20 }}>Разнообразные ключевые кадры</h2>
            <div className="spacer" />
            <span className="pill">{frames?.length ?? 0} кадров</span>
          </div>
          <p className="muted" style={{ margin: 0 }}>
            Cognitix выбрал кадры, которые сильнее всего отличаются друг от друга по сцене и времени, чтобы Claude увидел
            разные ситуации, а не 16 почти одинаковых кадров.
          </p>
          {p.counts.frames_proposed + p.counts.frames_validated === 0 && (
            <div className="row wrap">
              <label className="row" style={{ gap: 8 }}>
                <span className="muted">Сколько кадров выбрать</span>
                <input className="input mono" style={{ width: 90 }} type="number" min={4} max={120} value={count} onChange={(e) => setCount(Number(e.target.value))} />
              </label>
              <button className="btn sm" onClick={() => void reselect()} disabled={isActive(kf)}>
                Выбрать заново
              </button>
            </div>
          )}
          {kf && kf.status !== "done" && <JobPanel job={kf} onChanged={() => void ws.refreshJobs()} />}
          {frames && frames.length === 0 && <p className="muted">Кадры ещё не выбраны.</p>}
          <div className="frames-grid">
            {frames?.map((f) => (
              <figure key={f.id}>
                <img src={f.url} alt={`Кадр ${f.frame_no}`} loading="lazy" />
                <figcaption>
                  <span className="mono">{timecode(f.t)}</span>
                  <span className={`pill ${f.status === "validated" ? "ok" : f.disputed ? "warn" : ""}`} style={{ fontSize: 11 }}>
                    {f.status === "pending" ? "ждёт" : f.status === "validated" ? "✓ проверен" : f.disputed ? "⚠ спорный" : "предложено"}
                  </span>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
        <section className="card card-pad stack" aria-labelledby="cost-h" style={{ alignContent: "start" }}>
          <h2 id="cost-h" className="section-title">
            Перед массовой разметкой
          </h2>
          {!p.spec && <p className="muted">Нужна спецификация с классами объектов.</p>}
          {est && (
            <>
              <div className="grid-2" style={{ gap: 10 }}>
                <div className="stat">
                  <b>{est.frames_to_pay}</b>
                  <span>кадров к оплате</span>
                </div>
                <div className="stat">
                  <b>{usd(est.estimate_usd)}</b>
                  <span>оценка стоимости</span>
                </div>
              </div>
              <div className="kv">
                <dt>Выбрано кадров</dt>
                <dd className="mono">{est.frames_selected}</dd>
                <dt>Уже в кэше</dt>
                <dd className="mono">{est.frames_cached} (бесплатно)</dd>
                <dt>Цена за кадр</dt>
                <dd className="mono">≈{usd(est.per_frame_usd)}</dd>
                <dt>Модель</dt>
                <dd className="mono">{est.model}</dd>
                <dt>Ключ</dt>
                <dd>
                  слот {est.key_slot}, осталось <span className="mono">{usd(est.key_remaining_usd)}</span>
                </dd>
                <dt>Потрачено в проекте</dt>
                <dd className="mono">{usd(est.project_spent_usd)}</dd>
              </div>
              <label className="field">
                <span>Предел расходов проекта, $ (пусто — без предела)</span>
                <div className="row">
                  <input className="input mono" inputMode="decimal" value={limit} onChange={(e) => setLimit(e.target.value)} placeholder="например 2" />
                  <button className="btn sm" onClick={() => void saveLimit()}>
                    Установить
                  </button>
                </div>
              </label>
              {overLimit && <div className="notice warn">Оценка превышает предел проекта: разметка остановится, когда предел будет достигнут.</div>}
              {overKey && <div className="notice error">На ключе слота {est.key_slot} меньше средств, чем нужно по оценке.</div>}
              <button className="btn primary lg" disabled={isActive(label) || est.frames_selected === 0} onClick={() => void start()}>
                <Sparkles size={18} aria-hidden />
                {est.frames_selected === 0
                  ? "Все кадры размечены"
                  : est.frames_to_pay === 0
                    ? "Взять предложения из кэша"
                    : `Разметить ${est.frames_selected} кадров`}
              </button>
              <p className="faint" style={{ margin: 0, fontSize: 12 }}>
                Результат анализа кадра кэшируется по версии задания и модели: повторное открытие проекта не запускает
                платный анализ заново.
              </p>
            </>
          )}
        </section>
      </div>
      {error && <div className="notice error">{error}</div>}
      {label && label.status !== "done" && (
        <JobPanel
          job={label}
          onChanged={() => void ws.refreshJobs()}
          onRaiseLimit={() => document.querySelector<HTMLInputElement>("input[inputmode=decimal]")?.focus()}
        />
      )}
      {p.counts.frames_proposed + p.counts.frames_validated > 0 && (
        <div className="row">
          <span className="muted">
            Предложения готовы: {p.counts.objects_proposed} объектов ждут проверки, спорных кадров {p.counts.frames_disputed_open}.
          </span>
          <div className="spacer" />
          <button className="btn primary lg" onClick={() => ws.go("validate")}>
            Проверить разметку <ArrowRight size={18} aria-hidden />
          </button>
        </div>
      )}
    </div>
  );
}
