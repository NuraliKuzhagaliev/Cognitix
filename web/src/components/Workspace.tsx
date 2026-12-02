import { ChevronRight, Home as HomeIcon, KeyRound, Loader2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { navigate, type Route } from "../App";
import { ApiError, api, usd } from "../api";
import { useJobs } from "../hooks";
import { Deploy } from "../stages/Deploy";
import { Describe } from "../stages/Describe";
import { Discover } from "../stages/Discover";
import { Improve } from "../stages/Improve";
import { Train } from "../stages/Train";
import { Validate } from "../stages/Validate";
import type { Job, Project, Stage } from "../types";
import { Copilot } from "./Copilot";
import { WsContext, type Selection, type WsApi } from "./context";
import { Settings } from "./Settings";
import { STAGE_HINT, STAGE_LABEL, STAGE_ORDER } from "./stagesMeta";

export function Workspace({ route }: { route: Route }) {
  const pid = route.pid!;
  const [project, setProject] = useState<Project | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selection, setSelection] = useState<Selection>({ frameId: route.frame, objectId: null });
  const [settings, setSettings] = useState(false);
  const [disputedOnly, setDisputedOnly] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const reload = useCallback(async () => {
    try {
      setProject(await api.project(pid));
      setError(null);
    } catch (e) {
      setError((e as ApiError).message);
    }
  }, [pid]);

  const onFinish = useCallback(
    (job: Job) => {
      void reload();
      if (job.status === "done") {
        const text: Record<Job["kind"], string> = {
          ingest: "Видео обработано, ключевые кадры выбраны",
          label: "Claude закончил разметку кадров",
          track: "Треки построены, события найдены",
          train: "Обучение завершено",
          package: "Пакет собран, задержка измерена",
          keyframes: "Ключевые кадры выбраны",
        };
        setToastMsg(text[job.kind]);
      }
    },
    [reload],
  );
  const { jobs, refresh, latest } = useJobs(pid, onFinish);

  useEffect(() => {
    void reload();
  }, [reload]);
  useEffect(() => {
    if (!toastMsg) return;
    const id = window.setTimeout(() => setToastMsg(null), 3500);
    return () => window.clearTimeout(id);
  }, [toastMsg]);

  const stage: Stage = route.stage ?? project?.stage ?? "describe";

  const ctx: WsApi | null = useMemo(() => {
    if (!project) return null;
    return {
      project,
      setProject,
      reload,
      jobs,
      latestJob: latest,
      refreshJobs: refresh,
      selection,
      select: (s) => setSelection((prev) => ({ ...prev, ...s })),
      go: (st, frame) => {
        if (frame !== undefined) setSelection({ frameId: frame, objectId: null });
        navigate(pid, st, frame ?? null);
      },
      routeFrame: route.frame,
      disputedOnly,
      setDisputedOnly,
      toast: setToastMsg,
    };
  }, [project, reload, jobs, latest, refresh, selection, pid, route.frame, disputedOnly]);

  if (error && !project) {
    return (
      <div className="empty" style={{ height: "100%", alignContent: "center" }}>
        <h2>Проект не открылся</h2>
        <p className="muted">{error}</p>
        <button className="btn" onClick={() => navigate(null)}>
          На стартовый экран
        </button>
      </div>
    );
  }
  if (!project || !ctx) {
    return (
      <div className="empty" style={{ height: "100%", alignContent: "center" }}>
        <Loader2 className="spin" aria-hidden />
        <span className="muted">Открываем проект…</span>
      </div>
    );
  }

  const currentIdx = STAGE_ORDER.indexOf(project.stage);
  return (
    <WsContext.Provider value={ctx}>
      <div className="ws">
        <nav className="ws-nav" aria-label="Навигация">
          <button className="nav-btn" onClick={() => navigate(null)} title="Все проекты" aria-label="Все проекты">
            <HomeIcon size={20} />
          </button>
          <div className="spacer" />
          <button className="nav-btn" onClick={() => setSettings(true)} title="Ключи и бюджет" aria-label="Ключи и бюджет">
            <KeyRound size={20} />
          </button>
        </nav>
        <header className="ws-head">
          <div style={{ minWidth: 0 }}>
            <div className="ws-title" title={project.name}>
              {project.name}
            </div>
            <div className="row wrap faint ws-meta" style={{ fontSize: 12, gap: 8 }}>
              {project.is_demo && <span className="pill demo-badge">ДЕМО-ДАННЫЕ: синтетическое видео</span>}
              <span>
                Claude: <span className="mono">{usd(project.spent_usd)}</span>
                {project.budget_limit_usd !== null && (
                  <>
                    {" "}
                    из <span className="mono">{usd(project.budget_limit_usd)}</span>
                  </>
                )}
              </span>
            </div>
          </div>
          <nav className="stages" aria-label="Этапы">
            {STAGE_ORDER.map((s, i) => (
              <span key={s} className="row" style={{ gap: 2 }}>
                {i > 0 && <ChevronRight size={14} className="stage-sep" aria-hidden />}
                <button
                  className={`stage-btn ${s === stage ? "active" : ""} ${i < currentIdx ? "done" : ""}`}
                  onClick={() => navigate(pid, s)}
                  title={STAGE_HINT[s]}
                  aria-current={s === stage ? "step" : undefined}
                >
                  <span className="stage-num">{i + 1}</span>
                  {STAGE_LABEL[s]}
                </button>
              </span>
            ))}
          </nav>
        </header>
        <main className="ws-main">
          <div className="ws-body">
            {stage === "describe" && <Describe />}
            {stage === "discover" && <Discover />}
            {stage === "validate" && <Validate />}
            {stage === "train" && <Train />}
            {stage === "deploy" && <Deploy />}
            {stage === "improve" && <Improve />}
          </div>
        </main>
        <Copilot stage={stage} />
      </div>
      {settings && <Settings onClose={() => setSettings(false)} />}
      {toastMsg && (
        <div className="toast notice ok" role="status">
          {toastMsg}
        </div>
      )}
    </WsContext.Provider>
  );
}
