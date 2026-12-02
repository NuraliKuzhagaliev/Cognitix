import { ArrowRight, Film, FlaskConical, Loader2, Settings as SettingsIcon, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { navigate } from "../App";
import { ApiError, api } from "../api";
import type { Project } from "../types";
import { Settings } from "./Settings";
import { STAGE_LABEL } from "./stagesMeta";

const EXAMPLE =
  "Отмечай моменты, когда погрузчик въезжает в пешеходную зону. Стоящий рядом погрузчик событием не считай.";

export function Home() {
  const [prompt, setPrompt] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [demo, setDemo] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [drag, setDrag] = useState(false);
  const [settings, setSettings] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.projects().then(setProjects).catch((e: ApiError) => {
      setProjects([]);
      setError(e.message);
    });
  }, []);

  async function start() {
    if (!prompt.trim()) {
      setError("Опишите, что должна замечать камера.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const p = await api.createProject("", prompt.trim());
      if (file) await api.uploadVideo(p.id, file);
      else if (demo) await api.demoVideo(p.id);
      navigate(p.id, "describe");
    } catch (e) {
      setError((e as ApiError).message);
      setBusy(false);
    }
  }

  function pick(f: File | undefined | null) {
    if (!f) return;
    setFile(f);
    setDemo(false);
  }

  return (
    <div className="home">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden /> Cognitix
        </div>
        <span className="faint">Zero-Shot to Edge</span>
        <div className="spacer" />
        <button className="btn ghost" onClick={() => setSettings(true)}>
          <SettingsIcon size={16} aria-hidden /> Ключи и бюджет
        </button>
      </header>
      <main className="home-main">
        <h1 className="hero-title">
          Что должна замечать <em>камера</em>?
        </h1>
        <p className="hero-sub">
          Опишите задачу своими словами и добавьте короткое видео. Claude предложит разметку, вы поправите ошибки там,
          где их увидите, а Cognitix соберёт датасет и модель для локального запуска.
        </p>

        <section className="card composer" aria-label="Новый проект">
          <label className="sr-only" htmlFor="prompt">
            Что должна замечать камера?
          </label>
          <textarea
            id="prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={EXAMPLE}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void start();
            }}
          />
          <div className="row wrap" style={{ marginTop: 8 }}>
            {!prompt && (
              <button className="btn sm ghost" onClick={() => setPrompt(EXAMPLE)}>
                Пример: погрузчик и пешеходная зона
              </button>
            )}
          </div>
          <div
            className={`dropzone ${drag ? "active" : ""}`}
            style={{ marginTop: 12 }}
            role="button"
            tabIndex={0}
            onClick={() => input.current?.click()}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              pick(e.dataTransfer.files[0]);
            }}
          >
            <Upload size={20} aria-hidden className="muted" />
            <div style={{ minWidth: 0 }}>
              {file ? (
                <b>{file.name}</b>
              ) : demo ? (
                <b>Демо-видео склада (синтетическое)</b>
              ) : (
                <b>Перетащите видео или выберите файл</b>
              )}
              <div className="faint" style={{ fontSize: 13 }}>
                MP4, MOV, AVI, MKV, WEBM · до 300 МБ · хватит 10–60 секунд
              </div>
            </div>
            <div className="spacer" />
            <input
              ref={input}
              type="file"
              accept="video/*,.mkv,.avi"
              hidden
              onChange={(e) => pick(e.target.files?.[0])}
            />
          </div>
          <div className="row wrap" style={{ marginTop: 14 }}>
            <button
              className="btn sm ghost"
              onClick={() => {
                setDemo(true);
                setFile(null);
              }}
              aria-pressed={demo}
            >
              <FlaskConical size={15} aria-hidden /> Нет видео под рукой — взять демо
            </button>
            <div className="spacer" />
            <button className="btn primary lg" onClick={() => void start()} disabled={busy}>
              {busy ? <Loader2 size={18} className="spin" aria-hidden /> : null}
              {busy ? "Создаём проект…" : "Начать"}
              {!busy && <ArrowRight size={18} aria-hidden />}
            </button>
          </div>
          {error && (
            <p role="alert" style={{ color: "var(--danger)", margin: "10px 0 0" }}>
              {error}
            </p>
          )}
        </section>

        <section className="recent" aria-labelledby="recent-h">
          <div className="row">
            <h2 id="recent-h" className="section-title">
              Недавние проекты
            </h2>
          </div>
          {projects === null ? (
            <p className="muted">Загрузка…</p>
          ) : projects.length === 0 ? (
            <p className="muted">Пока пусто. Первый проект появится здесь с превью кадра и этапом.</p>
          ) : (
            <div className="recent-grid">
              {projects.map((p) => (
                <button key={p.id} className="card project-card" onClick={() => navigate(p.id, p.stage)}>
                  <div className="project-thumb">
                    {p.thumb_url ? (
                      <img src={p.thumb_url} alt="" loading="lazy" />
                    ) : (
                      <Film size={28} className="faint" aria-hidden />
                    )}
                  </div>
                  <div className="project-meta">
                    <div className="row" style={{ gap: 6 }}>
                      <span className="pill">{STAGE_LABEL[p.stage]}</span>
                      {p.is_demo && <span className="pill demo-badge">ДЕМО-ДАННЫЕ</span>}
                    </div>
                    <h3>{p.name}</h3>
                    <span className="continue">
                      {p.next_action} <ArrowRight size={14} aria-hidden />
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>
      </main>
      {settings && <Settings onClose={() => setSettings(false)} />}
    </div>
  );
}
