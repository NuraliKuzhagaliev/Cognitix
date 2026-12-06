import { Logo } from "./Logo";
import { ArrowRight, Film, FlaskConical, KeyRound, Languages, Loader2, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { navigate } from "../App";
import { ApiError, MAX_CLIPS, MAX_LOOSE_PHOTOS, api, isVideoFile } from "../api";
import { setLang, useLang, useT, type MsgKey } from "../i18n";
import { jumpTo, useReveal } from "../landing/motion";
import { AgentsBlock, Footer, HeroVideo, Pipeline, Results, UseCases } from "../landing/Sections";
import "../landing.css";
import type { Project } from "../types";
import { Settings } from "./Settings";

const NAV: { to: string; label: MsgKey }[] = [
  { to: "how", label: "lp.nav.how" },
  { to: "agents", label: "lp.nav.agents" },
  { to: "results", label: "lp.nav.results" },
  { to: "uses", label: "lp.nav.uses" },
  { to: "recent", label: "lp.nav.projects" },
];

export function Home() {
  const t = useT();
  const lang = useLang();
  const [prompt, setPrompt] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [reviewed, setReviewed] = useState(true);
  const [demo, setDemo] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [drag, setDrag] = useState(false);
  const [settings, setSettings] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const root = useRef<HTMLDivElement>(null);
  useReveal(root);

  useEffect(() => {
    api.projects().then(setProjects).catch((e: ApiError) => {
      setProjects([]);
      setError(e.message);
    });
  }, []);

  async function start() {
    if (!prompt.trim()) {
      setError(t("c.empty"));
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const p = await api.createProject("", prompt.trim());
      if (files.length === 1 && isVideoFile(files[0])) await api.uploadVideo(p.id, files[0]);
      else if (files.length && files.every(isVideoFile)) await api.uploadVideos(p.id, files, false);
      else if (files.length) await api.uploadPhotos(p.id, files, reviewed);
      else if (demo) await api.demoVideo(p.id);
      navigate(p.id, "describe");
    } catch (e) {
      setError((e as ApiError).message);
      setBusy(false);
    }
  }

  /** One or more videos (joined into one project video), or any number of photos / one .zip dataset. */
  function pick(list: FileList | null | undefined) {
    const all = Array.from(list ?? []);
    if (!all.length) return;
    const videos = all.filter(isVideoFile);
    if (videos.length > MAX_CLIPS) {
      setError(t("c.tooManyVideos").replace("{n}", String(MAX_CLIPS)));
      return;
    }
    if (!videos.length && all.length > MAX_LOOSE_PHOTOS) {
      setError(t("c.tooMany"));
      return;
    }
    setError(null);
    setFiles(videos.length ? videos : all);
    setDemo(false);
  }

  const zipPicked = files.length === 1 && /\.zip$/i.test(files[0].name);
  const picked =
    files.length === 1
      ? files[0].name
      : files.length > 1
        ? t(files.every(isVideoFile) ? "c.videosPicked" : "c.photosPicked").replace("{n}", String(files.length))
        : null;

  return (
    <div className="lp" ref={root}>
      <a className="lp-skip" href="#start" onClick={jumpTo("start")}>
        {t("lp.nav.skip")}
      </a>
      <header className="lp-nav">
        <div className="lp-nav-in">
          <div className="brand">
            <Logo /> Cognitix
          </div>
          <nav className="lp-nav-links" aria-label={t("nav.main")}>
            {NAV.map((n) => (
              <a key={n.to} href={`#${n.to}`} onClick={jumpTo(n.to)}>
                {t(n.label)}
              </a>
            ))}
          </nav>
          <div className="spacer" />
          <button
            className="btn ghost lp-icon-btn"
            onClick={() => setLang(lang === "en" ? "ru" : "en")}
            aria-label={t("nav.lang")}
            title={t("nav.lang")}
          >
            <Languages size={16} aria-hidden /> <span className="mono">{lang.toUpperCase()}</span>
          </button>
          <button
            className="btn ghost lp-icon-btn"
            onClick={() => setSettings(true)}
            aria-label={t("nav.keys")}
            title={t("nav.keys")}
          >
            <KeyRound size={16} aria-hidden />
          </button>
          <a className="btn primary lp-cta" href="#start" onClick={jumpTo("start")}>
            {t("lp.nav.start")} <ArrowRight size={16} aria-hidden />
          </a>
        </div>
      </header>

      <main>
        <section className="lp-hero" aria-labelledby="hero-h">
          <div className="lp-hero-bg" aria-hidden />
          <div className="lp-hero-in">
            <div className="lp-hero-copy">
              <p className="lp-eyebrow lp-rise">{t("lp.eyebrow")}</p>
              <h1 id="hero-h" className="lp-title lp-rise" style={{ ["--d" as string]: "80ms" }}>
                {t("lp.title.pre")} <em>{t("lp.title.em")}</em>
              </h1>
              <p className="lp-sub lp-rise" style={{ ["--d" as string]: "160ms" }}>
                {t("lp.sub")}
              </p>
            </div>
            <div className="lp-hero-media lp-rise" style={{ ["--d" as string]: "220ms" }}>
              <HeroVideo />
            </div>

            <section
              id="start"
              className="card composer lp-composer lp-rise"
              style={{ ["--d" as string]: "300ms" }}
              aria-labelledby="composer-h"
            >
              <div className="lp-composer-head">
                <h2 id="composer-h">{t("c.title")}</h2>
                <span className="faint mono lp-kbd">{t("c.hint")}</span>
              </div>
              <label className="sr-only" htmlFor="prompt">
                {t("c.label")}
              </label>
              <textarea
                id="prompt"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder={t("c.example")}
                aria-invalid={!!error && !prompt.trim()}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void start();
                }}
              />
              {!prompt && (
                <div className="row wrap" style={{ marginTop: 8 }}>
                  <button className="btn sm ghost" onClick={() => setPrompt(t("c.example"))}>
                    {t("c.exampleBtn")}
                  </button>
                </div>
              )}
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
                  pick(e.dataTransfer.files);
                }}
              >
                <Upload size={20} aria-hidden className="muted" />
                <div style={{ minWidth: 0 }}>
                  {picked ? <b>{picked}</b> : demo ? <b>{t("c.demoPicked")}</b> : <b>{t("c.drop")}</b>}
                  <div className="faint" style={{ fontSize: 13 }}>
                    {t("c.formats")}
                    <br />
                    {t("c.formatsPhotos")}
                  </div>
                </div>
                <div className="spacer" />
                <input
                  ref={input}
                  type="file"
                  accept="video/*,.mkv,.avi,image/jpeg,image/png,image/webp,image/bmp,.zip"
                  multiple
                  hidden
                  onChange={(e) => pick(e.target.files)}
                />
              </div>
              <div className="row wrap" style={{ marginTop: 14 }}>
                <button
                  className="btn sm ghost"
                  onClick={() => {
                    setDemo(true);
                    setFiles([]);
                  }}
                  aria-pressed={demo}
                >
                  <FlaskConical size={15} aria-hidden /> {t("c.demo")}
                </button>
                {zipPicked && (
                  <label className="row" style={{ gap: 6, fontSize: 14 }}>
                    <input type="checkbox" checked={reviewed} onChange={(e) => setReviewed(e.target.checked)} />
                    {t("c.reviewed")}
                  </label>
                )}
                <div className="spacer" />
                <button className="btn primary lg" onClick={() => void start()} disabled={busy}>
                  {busy ? <Loader2 size={18} className="spin" aria-hidden /> : null}
                  {busy ? t("c.busy") : t("c.start")}
                  {!busy && <ArrowRight size={18} aria-hidden />}
                </button>
              </div>
              {error && (
                <p role="alert" style={{ color: "var(--danger)", margin: "10px 0 0" }}>
                  {error}
                </p>
              )}
            </section>
          </div>
        </section>

        <div className="lp-wrap">
          <Pipeline />
          <AgentsBlock />
          <Results />
          <UseCases />

          <section className="lp-section recent" id="recent" aria-labelledby="recent-h">
            <header className="lp-head">
              <p className="lp-eyebrow">{t("lp.nav.projects")}</p>
              <h2 id="recent-h">{t("proj.title")}</h2>
            </header>
            {projects === null ? (
              <p className="muted">{t("proj.loading")}</p>
            ) : projects.length === 0 ? (
              <p className="muted">{t("proj.empty")}</p>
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
                        <span className="pill">{t(`stage.${p.stage}` as MsgKey)}</span>
                        {p.is_demo && <span className="pill demo-badge">{t("proj.demo")}</span>}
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
        </div>
      </main>
      <Footer />
      {settings && <Settings onClose={() => setSettings(false)} />}
    </div>
  );
}
