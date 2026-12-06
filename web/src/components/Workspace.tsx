import { Bot, ChevronRight, Home as HomeIcon, KeyRound, Languages, Loader2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { navigate, navigateAgents, type Route } from "../App";
import { ApiError, api, usd } from "../api";
import { useJobs } from "../hooks";
import { setLang, useLang, useT, type MsgKey } from "../i18n";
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
import { Agents } from "./Agents";
import { PipelineButton } from "./Pipeline";
import { partText } from "../i18n.parts";
import { STAGE_ORDER } from "./stagesMeta";

export function Workspace({ route }: { route: Route }) {
  const pid = route.pid!;
  const [project, setProject] = useState<Project | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selection, setSelection] = useState<Selection>({ frameId: route.frame, objectId: null });
  const [settings, setSettings] = useState(false);
  const [disputedOnly, setDisputedOnly] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const t = useT();
  const lang = useLang();
  const langRef = useRef(lang);
  langRef.current = lang;
  const isAgents = route.view === "agents";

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
        const key =
          job.kind === "pipeline" ? (job.result?.stopped_at ? "toast.pipeline" : "toast.pipelineDone") : (`toast.${job.kind}` as const);
        setToastMsg(partText(langRef.current, key));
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
        <h2>{t("ws.failed")}</h2>
        <p className="muted">{error}</p>
        <button className="btn" onClick={() => navigate(null)}>
          {t("ws.toHome")}
        </button>
      </div>
    );
  }
  if (!project || !ctx) {
    return (
      <div className="empty" style={{ height: "100%", alignContent: "center" }}>
        <Loader2 className="spin" aria-hidden />
        <span className="muted">{t("ws.loading")}</span>
      </div>
    );
  }

  const currentIdx = STAGE_ORDER.indexOf(project.stage);
  return (
    <WsContext.Provider value={ctx}>
      <div className="ws">
        <nav className="ws-nav" aria-label={t("nav.main")}>
          <button className="nav-btn" onClick={() => navigate(null)} title={t("nav.home")} aria-label={t("nav.home")}>
            <HomeIcon size={20} />
          </button>
          <button
            className={`nav-btn nav-labeled ${isAgents ? "active" : ""}`}
            onClick={() => navigateAgents(pid)}
            title={t("hint.agents")}
            aria-label={t("nav.agents")}
            aria-current={isAgents ? "page" : undefined}
          >
            <Bot size={20} aria-hidden />
            <span className="nav-label">{t("nav.agents")}</span>
          </button>
          <div className="spacer" />
          <button
            className="nav-btn nav-labeled"
            onClick={() => setLang(lang === "en" ? "ru" : "en")}
            title={t("nav.lang")}
            aria-label={`${t("nav.lang")}: ${lang === "en" ? "RU" : "EN"}`}
          >
            <Languages size={18} aria-hidden />
            <span className="nav-label mono">{lang.toUpperCase()}</span>
          </button>
          <button className="nav-btn" onClick={() => setSettings(true)} title={t("nav.keys")} aria-label={t("nav.keys")}>
            <KeyRound size={20} />
          </button>
        </nav>
        <header className="ws-head">
          <div style={{ minWidth: 0 }}>
            <div className="ws-title" title={project.name}>
              {project.name}
            </div>
            <div className="row wrap faint ws-meta" style={{ fontSize: 12, gap: 8 }}>
              {project.is_demo && <span className="pill demo-badge">{t("ws.demo")}</span>}
              <span>
                {t("ws.claude")}: <span className="mono">{usd(project.spent_usd)}</span>
                {project.budget_limit_usd !== null && (
                  <>
                    {" "}
                    {t("ws.of")} <span className="mono">{usd(project.budget_limit_usd)}</span>
                  </>
                )}
              </span>
            </div>
          </div>
          <nav className="stages" aria-label={t("nav.stages")}>
            {STAGE_ORDER.map((s, i) => (
              <span key={s} className="row" style={{ gap: 2 }}>
                {i > 0 && <ChevronRight size={14} className="stage-sep" aria-hidden />}
                <button
                  className={`stage-btn ${s === stage && !isAgents ? "active" : ""} ${i < currentIdx ? "done" : ""}`}
                  onClick={() => navigate(pid, s)}
                  title={t(`hint.${s}` as MsgKey)}
                  aria-current={s === stage && !isAgents ? "step" : undefined}
                >
                  <span className="stage-num">{i + 1}</span>
                  {t(`stage.${s}` as MsgKey)}
                </button>
              </span>
            ))}
          </nav>
          <div className="spacer" />
          <PipelineButton />
        </header>
        <main className="ws-main">
          <div className="ws-body">
            {isAgents && <Agents />}
            {!isAgents && stage === "describe" && <Describe />}
            {!isAgents && stage === "discover" && <Discover />}
            {!isAgents && stage === "validate" && <Validate />}
            {!isAgents && stage === "train" && <Train />}
            {!isAgents && stage === "deploy" && <Deploy />}
            {!isAgents && stage === "improve" && <Improve />}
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
