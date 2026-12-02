import { Flag, Play, RotateCcw, ThumbsDown, ThumbsUp } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, api, timecode } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { RuleEditor, ZoneEditor } from "../components/ZoneRule";
import { isActive } from "../hooks";
import type { CvEvent, Frame } from "../types";

const CLIP_BEFORE = 3;
const CLIP_AFTER = 3;

export function Improve() {
  const ws = useWs();
  const p = ws.project;
  const [events, setEvents] = useState<CvEvent[]>([]);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [current, setCurrent] = useState<CvEvent | null>(null);
  const [fpReason, setFpReason] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [recheck, setRecheck] = useState<string | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const track = ws.latestJob("track");
  const duration = p.video?.info?.duration_s ?? 1;

  const loadEvents = useCallback(() => api.events(p.id).then(setEvents).catch((e: ApiError) => setError(e.message)), [p.id]);
  useEffect(() => {
    void loadEvents();
    api.frames(p.id).then((r) => setFrame(r.frames[0] ?? null)).catch(() => undefined);
  }, [loadEvents, p.id, track?.status, p.zone_version, p.rule_version]);

  function onRecheck(r: Record<string, unknown>) {
    void loadEvents();
    if (typeof r.events === "number") setRecheck(`Повторная проверка на готовых треках: ${r.events} событий. Детектор не переобучался.`);
    else setRecheck("Сохранено. События появятся после построения треков.");
  }

  function openEvent(e: CvEvent) {
    setCurrent(e);
    setFpReason(null);
    const v = video.current;
    if (!v) return;
    v.currentTime = Math.max(0, e.t - CLIP_BEFORE);
    void v.play().catch(() => undefined);
  }

  function onTime() {
    const v = video.current;
    if (v && current && v.currentTime > current.t + CLIP_AFTER) v.pause();
  }

  async function startTracks() {
    setError(null);
    try {
      await api.startTracks(p.id);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function verdict(e: CvEvent, v: string | null, reason?: string) {
    try {
      const r = await api.verdict(p.id, e.id, v, reason);
      await loadEvents();
      setCurrent(r.event);
      if (r.queued_frame) ws.toast("Кадр добавлен в очередь проверки для следующей версии датасета");
      if (reason === "rule") document.getElementById("rule-editor")?.scrollIntoView({ behavior: "smooth" });
      void ws.reload();
    } catch (err) {
      setError((err as ApiError).message);
    }
  }

  async function markMissed() {
    const t = video.current?.currentTime ?? 0;
    try {
      const r = await api.missed(p.id, t);
      setEvents(r.events);
      ws.toast(`Пропущенное событие ${timecode(t)} отмечено, кадр добавлен в очередь проверки`);
      void ws.reload();
    } catch (err) {
      setError((err as ApiError).message);
    }
  }

  const ruleEvents = events.filter((e) => e.origin === "rule");
  const zone = p.zone?.points;
  return (
    <div className="stack" style={{ gap: 18 }}>
      <div className="grid-2" style={{ alignItems: "start" }}>
        <section className="card card-pad stack">
          <div className="row">
            <h2 style={{ fontSize: 20 }}>Прогон по видео</h2>
            <div className="spacer" />
            <button className="btn primary" onClick={() => void startTracks()} disabled={isActive(track) || !p.zone}>
              <Play size={16} aria-hidden /> {track?.status === "done" ? "Построить треки заново" : "Построить треки и найти события"}
            </button>
          </div>
          <p className="muted" style={{ margin: 0, fontSize: 14 }}>
            Распознавание и правило разделены. Треки строятся из ваших проверенных рамок: трекер OpenCV ведёт каждый
            объект между ключевыми кадрами. Правило зоны проверяется на готовых треках, поэтому изменение зоны или
            правила пересчитывает события сразу, без переобучения.
          </p>
          {!p.zone && <div className="notice warn">Сначала очертите зону справа.</div>}
          {track && track.status !== "done" && <JobPanel job={track} onChanged={() => void ws.refreshJobs()} />}
          {recheck && <div className="notice ok">{recheck}</div>}
          {p.video?.status === "ready" && (
            <div className="player">
              <video
                ref={video}
                src={`/api/projects/${p.id}/video/preview`}
                controls
                preload="metadata"
                onTimeUpdate={onTime}
                aria-label="Видео проекта"
              />
              {zone && (
                <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden>
                  <polygon points={zone.map(([x, y]) => `${x},${y}`).join(" ")} fill="rgba(255,138,61,0.12)" stroke="#ff8a3d" strokeWidth={0.003} />
                </svg>
              )}
            </div>
          )}
          <div className="timeline" aria-label="События на таймлайне">
            {events.map((e) => (
              <button
                key={e.id}
                className={`tl-mark ${e.origin === "user_missed" ? "disputed" : e.verdict === "false_positive" ? "" : "validated"} ${current?.id === e.id ? "current" : ""}`}
                style={{ left: `calc(8px + (100% - 16px) * ${e.t / duration})` }}
                onClick={() => openEvent(e)}
                title={`${timecode(e.t)} · ${e.origin === "user_missed" ? "пропущенное (отмечено вами)" : e.verdict === "false_positive" ? "ложное" : "событие"}`}
                aria-label={`Событие ${timecode(e.t)}`}
              />
            ))}
            <span className="tl-time mono" style={{ left: 0 }}>
              00:00
            </span>
            <span className="tl-time mono" style={{ right: 0 }}>
              {timecode(duration)}
            </span>
          </div>
          <div className="row wrap" style={{ marginTop: 14 }}>
            <button className="btn sm" onClick={() => void markMissed()} disabled={p.video?.status !== "ready"}>
              <Flag size={15} aria-hidden /> Отметить пропущенное событие здесь
            </button>
            <span className="faint" style={{ fontSize: 12 }}>
              Поставьте видео на нужный момент и нажмите.
            </span>
          </div>
        </section>
        <section className="card card-pad stack">
          <h2 style={{ fontSize: 20 }}>Зона</h2>
          {frame ? <ZoneEditor frame={frame} onSaved={onRecheck} /> : <p className="muted">Нет кадров.</p>}
        </section>
      </div>

      <section className="card card-pad stack" aria-labelledby="ev-h">
        <div className="row">
          <h2 id="ev-h" style={{ fontSize: 20 }}>
            События
          </h2>
          <span className="pill">{ruleEvents.length}</span>
          <div className="spacer" />
          <span className="faint mono" style={{ fontSize: 12 }}>
            зона v{p.zone_version} · правило v{p.rule_version}
          </span>
        </div>
        {events.length === 0 && (
          <p className="muted" style={{ margin: 0 }}>
            {track?.status === "done" ? "Событий нет: ни один объект не въехал в зону по текущему правилу." : "Постройте треки, чтобы увидеть события."}
          </p>
        )}
        <div className="event-list">
          {events.map((e) => (
            <div key={e.id} className={`event-item ${current?.id === e.id ? "selected" : ""}`}>
              <button className="btn ghost" style={{ padding: 0, height: "auto" }} onClick={() => openEvent(e)} aria-label={`Открыть событие ${timecode(e.t)}`}>
                <img src={e.thumb_url} alt="" loading="lazy" />
              </button>
              <div className="stack" style={{ gap: 4 }}>
                <div className="row">
                  <b className="mono">{timecode(e.t)}</b>
                  {e.origin === "user_missed" ? (
                    <span className="pill warn">⚑ пропущено системой</span>
                  ) : e.verdict === "false_positive" ? (
                    <span className="pill danger">✕ ложное срабатывание</span>
                  ) : e.verdict === "confirmed" ? (
                    <span className="pill ok">✓ подтверждено</span>
                  ) : (
                    <span className="pill accent">въезд в зону</span>
                  )}
                </div>
                <span className="muted" style={{ fontSize: 13 }}>
                  {e.track_id ? `Трек ${e.track_id} · ` : ""}кадр {e.frame_no} · клик — {CLIP_BEFORE} с до и {CLIP_AFTER} с после
                </span>
                {current?.id === e.id && e.origin === "rule" && fpReason === "ask" && (
                  <div className="row wrap" style={{ gap: 6 }}>
                    <span style={{ fontSize: 13 }}>Где ошибка?</span>
                    <button className="btn sm" onClick={() => void verdict(e, "false_positive", "detection")}>
                      Не тот объект / неверная рамка
                    </button>
                    <button className="btn sm" onClick={() => void verdict(e, "false_positive", "rule")}>
                      Правило сработало неверно
                    </button>
                  </div>
                )}
              </div>
              <div className="row" style={{ gap: 6 }}>
                {e.origin === "rule" && e.verdict === null && (
                  <>
                    <button className="btn sm ok" onClick={() => void verdict(e, "confirmed")}>
                      <ThumbsUp size={14} aria-hidden /> Верно
                    </button>
                    <button
                      className="btn sm danger"
                      onClick={() => {
                        setCurrent(e);
                        setFpReason("ask");
                      }}
                    >
                      <ThumbsDown size={14} aria-hidden /> Ложное срабатывание
                    </button>
                  </>
                )}
                {e.verdict && e.origin === "rule" && (
                  <button className="btn sm ghost" onClick={() => void verdict(e, null)}>
                    <RotateCcw size={14} aria-hidden /> Снять оценку
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="card card-pad" id="rule-editor" aria-labelledby="rule-h">
        <h2 id="rule-h" style={{ fontSize: 20, marginBottom: 12 }}>
          Правило события
        </h2>
        <RuleEditor onSaved={onRecheck} />
      </section>
      {error && <div className="notice error">{error}</div>}
    </div>
  );
}
