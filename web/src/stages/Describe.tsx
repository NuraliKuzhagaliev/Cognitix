import { ArrowRight, Bot, Loader2, Plus, RefreshCw, Trash2, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ApiError, api, usd } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { ZoneEditor } from "../components/ZoneRule";
import type { Frame, Spec } from "../types";

const planning = new Set<string>();

export function Describe() {
  const ws = useWs();
  const p = ws.project;
  const [prompt, setPrompt] = useState(p.prompt);
  const [spec, setSpec] = useState<Spec | null>(p.spec);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [firstFrame, setFirstFrame] = useState<Frame | null>(null);
  const file = useRef<HTMLInputElement>(null);

  useEffect(() => setSpec(p.spec), [p.spec]);

  async function plan() {
    if (planning.has(p.id)) return;
    planning.add(p.id);
    setBusy(true);
    setError(null);
    try {
      if (prompt.trim() !== p.prompt) await api.patchProject(p.id, { prompt: prompt.trim() });
      const r = await api.plan(p.id);
      ws.setProject(r.project);
      ws.toast(`Спецификация готова · ${usd(r.cost_usd)}`);
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      planning.delete(p.id);
      setBusy(false);
    }
  }

  useEffect(() => {
    if (!p.spec && p.prompt.trim()) void plan();
    // run once per project open
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const videoReady = p.video?.status === "ready";
  useEffect(() => {
    if (!videoReady) return;
    api.frames(p.id).then((r) => setFirstFrame(r.frames[0] ?? null)).catch(() => setFirstFrame(null));
  }, [p.id, videoReady, p.counts.frames]);

  async function saveSpec() {
    if (!spec) return;
    try {
      ws.setProject(await api.putSpec(p.id, spec));
      ws.toast("Спецификация сохранена");
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function upload(f: File | undefined) {
    if (!f) return;
    try {
      await api.uploadVideo(p.id, f);
      await ws.refreshJobs();
      await ws.reload();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const ingest = ws.latestJob("ingest");
  const specDirty = JSON.stringify(spec) !== JSON.stringify(p.spec);
  const needsZone = p.spec?.event?.type === "zone_entry";

  return (
    <div className="stack" style={{ gap: 18, maxWidth: 1100 }}>
      <div className="grid-2">
        <section className="card card-pad stack">
          <h2 className="section-title">Ваша задача</h2>
          <textarea className="textarea" value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={4} aria-label="Описание задачи" />
          <div className="row">
            <button className="btn sm" onClick={() => void plan()} disabled={busy || !prompt.trim()}>
              {busy ? <Loader2 size={15} className="spin" aria-hidden /> : <RefreshCw size={15} aria-hidden />}
              {p.spec ? "Пересобрать спецификацию" : "Составить спецификацию"}
            </button>
          </div>
        </section>
        <section className="card card-pad stack">
          <h2 className="section-title">Видео</h2>
          {!p.video && (
            <div className="stack">
              <p className="muted" style={{ margin: 0 }}>
                Видео ещё не добавлено. Нужен короткий ролик с камеры (10–60 с).
              </p>
              <div className="row wrap">
                <button className="btn primary" onClick={() => file.current?.click()}>
                  <Upload size={16} aria-hidden /> Загрузить видео
                </button>
                <button className="btn" onClick={() => void api.demoVideo(p.id).then(() => ws.refreshJobs()).then(() => ws.reload())}>
                  Взять демо-видео
                </button>
              </div>
            </div>
          )}
          {p.video?.status === "error" && (
            <div className="notice error stack">
              <b>Видео не читается</b>
              <span>{p.video.error}</span>
              <span className="muted">Проверьте файл или загрузите другой ролик (MP4 H.264 подходит лучше всего).</span>
              <div>
                <button className="btn sm" onClick={() => file.current?.click()}>
                  Загрузить другое видео
                </button>
              </div>
            </div>
          )}
          {p.video && p.video.status !== "error" && (
            <div className="kv" style={{ gridTemplateColumns: "auto 1fr" }}>
              <dt>Файл</dt>
              <dd>
                {p.video.filename} {p.is_demo && <span className="pill demo-badge">ДЕМО</span>}
              </dd>
              {p.video.info && (
                <>
                  <dt>Длительность</dt>
                  <dd className="mono">{p.video.info.duration_s.toFixed(1)} с</dd>
                  <dt>Размер кадра</dt>
                  <dd className="mono">
                    {p.video.info.width}×{p.video.info.height}, {p.video.info.fps.toFixed(0)} к/с
                  </dd>
                  <dt>Ключевых кадров</dt>
                  <dd className="mono">{p.counts.frames}</dd>
                </>
              )}
            </div>
          )}
          {videoReady && <VideoMeta />}
          {ingest && ingest.status !== "done" && <JobPanel job={ingest} onChanged={() => void ws.refreshJobs()} />}
          <input ref={file} type="file" accept="video/*,.mkv,.avi" hidden onChange={(e) => void upload(e.target.files?.[0])} />
        </section>
      </div>

      {error && <div className="notice error">{error}</div>}

      {busy && !p.spec && (
        <section className="card card-pad row">
          <Loader2 className="spin" aria-hidden />
          <div>
            <b>Планировщик Claude читает задачу</b>
            <div className="muted">Отделяет объекты для детектора от правила события. Обычно 10–30 секунд.</div>
          </div>
        </section>
      )}

      {spec && (
        <section className="card card-pad stack" aria-labelledby="spec-h">
          <div className="row">
            <Bot size={18} color="var(--accent)" aria-hidden />
            <h2 id="spec-h" style={{ fontSize: 20 }}>
              Как Cognitix понял задачу
            </h2>
            <div className="spacer" />
            <span className="faint mono" style={{ fontSize: 12 }}>
              спецификация v{p.spec_version}
            </span>
          </div>
          <div className="grid-2">
            <div className="stack">
              <div className="section-title">1 · Что искать (детектор)</div>
              {spec.objects.map((o, i) => (
                <div key={i} className="card card-pad stack" style={{ background: "var(--bg)", gap: 8 }}>
                  <div className="row">
                    <input
                      className="input"
                      value={o.label_ru}
                      aria-label="Название объекта"
                      onChange={(e) => setSpec({ ...spec, objects: spec.objects.map((x, j) => (j === i ? { ...x, label_ru: e.target.value } : x)) })}
                    />
                    <span className="pill mono">{o.name}</span>
                    {spec.objects.length > 1 && (
                      <button className="btn ghost sm" aria-label="Удалить объект" onClick={() => setSpec({ ...spec, objects: spec.objects.filter((_, j) => j !== i) })}>
                        <Trash2 size={15} />
                      </button>
                    )}
                  </div>
                  <textarea
                    className="textarea"
                    rows={2}
                    value={o.description}
                    aria-label="Что считается этим объектом"
                    onChange={(e) => setSpec({ ...spec, objects: spec.objects.map((x, j) => (j === i ? { ...x, description: e.target.value } : x)) })}
                  />
                </div>
              ))}
              <button
                className="btn sm ghost"
                style={{ justifySelf: "start" }}
                onClick={() => setSpec({ ...spec, objects: [...spec.objects, { name: "object", label_ru: "Новый объект", description: "" }] })}
              >
                <Plus size={15} aria-hidden /> Добавить объект
              </button>
            </div>
            <div className="stack">
              <div className="section-title">2 · Когда это событие (правило)</div>
              {spec.event && spec.event.type !== "none" ? (
                <>
                  <p style={{ margin: 0 }}>{spec.event.interpretation}</p>
                  <div>
                    <div className="muted" style={{ fontSize: 13, fontWeight: 700 }}>
                      Не считать событием:
                    </div>
                    <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>
                      {spec.event.ignore.map((x, i) => (
                        <li key={i}>{x}</li>
                      ))}
                    </ul>
                  </div>
                  <div className="muted" style={{ fontSize: 13 }}>
                    Точные параметры правила можно поменять на этапе Improve — без переобучения детектора.
                  </div>
                </>
              ) : (
                <p className="muted">Событие не требуется: результатом будет разметка объектов.</p>
              )}
              <div className="section-title" style={{ marginTop: 8 }}>
                3 · Результат
              </div>
              <p style={{ margin: 0 }}>{spec.expected_output}</p>
              {spec.assumptions.length > 0 && (
                <details>
                  <summary className="muted">Допущения ({spec.assumptions.length})</summary>
                  <ul style={{ paddingLeft: 18 }}>
                    {spec.assumptions.map((x, i) => (
                      <li key={i}>{x}</li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          </div>
          {specDirty && (
            <div className="row">
              <span className="muted">Изменения не сохранены</span>
              <div className="spacer" />
              <button className="btn sm" onClick={() => setSpec(p.spec)}>
                Отменить
              </button>
              <button className="btn sm primary" onClick={() => void saveSpec()}>
                Сохранить спецификацию
              </button>
            </div>
          )}
        </section>
      )}

      {needsZone && (
        <section className="card card-pad stack" aria-labelledby="q-h">
          <div className="row">
            <Bot size={18} color="var(--accent)" aria-hidden />
            <h2 id="q-h" style={{ fontSize: 18 }}>
              {p.spec?.question?.text ?? "Где находится зона? Очертите её на кадре."}
            </h2>
            {p.zone && <span className="pill ok">✓ зона задана</span>}
          </div>
          {firstFrame ? (
            <ZoneEditor frame={firstFrame} onSaved={() => ws.toast("Зона сохранена")} />
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              Ответить можно действием на кадре, как только видео будет обработано.
            </p>
          )}
        </section>
      )}

      {p.spec && videoReady && (
        <div className="row">
          <div className="spacer" />
          <button className="btn primary lg" onClick={() => ws.go("discover")}>
            Дальше: ключевые кадры <ArrowRight size={18} aria-hidden />
          </button>
        </div>
      )}
    </div>
  );
}

/** Source attribution and cut points of a video glued from several clips. */
function VideoMeta() {
  const ws = useWs();
  const p = ws.project;
  const [cuts, setCuts] = useState(p.cuts.join(", "));
  const [source, setSource] = useState(p.video?.source ?? "");
  const [error, setError] = useState<string | null>(null);

  async function save() {
    setError(null);
    const parsed = cuts
      .split(/[,;\s]+/)
      .filter(Boolean)
      .map((v) => Number(v.replace(",", ".")));
    if (parsed.some((v) => Number.isNaN(v))) {
      setError("Склейки — числа в секундах через запятую, например 13.0, 23.1");
      return;
    }
    try {
      await api.putCuts(p.id, parsed);
      ws.setProject(await api.putSource(p.id, source));
      ws.toast("Сведения о видео сохранены");
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const dirty = cuts !== p.cuts.join(", ") || source !== (p.video?.source ?? "");
  return (
    <div className="stack" style={{ gap: 8 }}>
      <label className="field">
        <span>Склейки роликов, с (треки через них не тянутся, проверка берёт целые ролики)</span>
        <input className="input mono" value={cuts} onChange={(e) => setCuts(e.target.value)} placeholder="например 13.0, 23.1" />
      </label>
      <label className="field">
        <span>Источник видео</span>
        <input className="input" value={source} onChange={(e) => setSource(e.target.value)} placeholder="камера, датасет, лицензия" />
      </label>
      {dirty && (
        <div>
          <button className="btn sm" onClick={() => void save()}>
            Сохранить
          </button>
        </div>
      )}
      {error && <div className="notice error">{error}</div>}
    </div>
  );
}
