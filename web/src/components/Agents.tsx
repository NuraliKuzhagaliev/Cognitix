import {
  Ban,
  Bot,
  Brain,
  ChevronDown,
  ChevronRight,
  CircleCheck,
  CirclePause,
  CircleX,
  Clock,
  CornerDownRight,
  Hand,
  Info,
  Loader2,
  MessageSquare,
  Play,
  RotateCcw,
  ScanSearch,
  Square,
  Terminal,
  TriangleAlert,
  User,
  Wrench,
  X,
} from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { ApiError, api, usd } from "../api";
import { useT, type MsgKey } from "../i18n";
import type { AgentKind, AgentRun, AgentRunDetail, AgentRunStatus, AgentStep, AgentStepKind } from "../types";
import { useWs } from "./context";
import { ValuePanel } from "./ValuePanel";

const ACTIVE: ReadonlySet<AgentRunStatus> = new Set(["queued", "running", "waiting_human"]);
const AGENTS: AgentKind[] = ["label_auditor", "ml_engineer", "event_investigator"];

const STATUS_ICON: Record<AgentRunStatus, { Icon: typeof Clock; cls: string }> = {
  queued: { Icon: Clock, cls: "muted" },
  running: { Icon: Loader2, cls: "st-running" },
  waiting_human: { Icon: Hand, cls: "st-wait" },
  done: { Icon: CircleCheck, cls: "st-ok" },
  failed: { Icon: CircleX, cls: "st-bad" },
  cancelled: { Icon: Ban, cls: "muted" },
  interrupted: { Icon: CirclePause, cls: "st-wait" },
};

const KIND_ICON: Record<AgentStepKind, typeof Clock> = {
  thinking: Brain,
  text: MessageSquare,
  tool_call: Wrench,
  tool_result: Terminal,
  human: User,
  error: TriangleAlert,
  system: Info,
};

function isNotFound(e: unknown): boolean {
  return e instanceof ApiError && e.status === 404;
}

function clock(ts: number): string {
  return new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function StatusBadge({ status }: { status: AgentRunStatus }) {
  const t = useT();
  const { Icon, cls } = STATUS_ICON[status];
  return (
    <span className={`run-status ${cls}`}>
      <Icon size={14} className={status === "running" ? "spin" : undefined} aria-hidden />
      {t(`status.${status}` as MsgKey)}
    </span>
  );
}

export function Agents() {
  const ws = useWs();
  const t = useT();
  const pid = ws.project.id;
  const [runs, setRuns] = useState<AgentRun[] | null>(null);
  const [missing, setMissing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [starting, setStarting] = useState<AgentKind | null>(null);

  const load = useCallback(async () => {
    try {
      const list = await api.agentRuns(pid);
      setRuns(list);
      setMissing(false);
      setError(null);
      setSelected((cur) => (cur && list.some((r) => r.id === cur) ? cur : list[0]?.id ?? null));
    } catch (e) {
      if (isNotFound(e)) setMissing(true);
      else setError((e as ApiError).message);
      setRuns((prev) => prev ?? []);
    }
  }, [pid]);

  useEffect(() => {
    void load();
  }, [load]);

  const anyActive = (runs ?? []).some((r) => ACTIVE.has(r.status));
  useEffect(() => {
    const id = window.setInterval(() => void load(), anyActive ? 1500 : missing ? 8000 : 5000);
    return () => window.clearInterval(id);
  }, [load, anyActive, missing]);

  async function start(agent: AgentKind) {
    setStarting(agent);
    setError(null);
    try {
      const run = await api.startAgent(pid, agent);
      setRuns((prev) => [run, ...(prev ?? []).filter((r) => r.id !== run.id)]);
      setSelected(run.id);
    } catch (e) {
      if (isNotFound(e)) setMissing(true);
      else setError((e as ApiError).message);
    } finally {
      setStarting(null);
    }
  }

  const onRunUpdate = useCallback((run: AgentRun) => {
    setRuns((prev) => (prev ?? []).map((r) => (r.id === run.id ? { ...r, ...run } : r)));
  }, []);

  const busy = (agent: AgentKind) => (runs ?? []).some((r) => r.agent === agent && ACTIVE.has(r.status));
  const current = (runs ?? []).find((r) => r.id === selected) ?? null;

  return (
    <div className="agents">
      <header className="agents-head">
        <div style={{ minWidth: 0 }}>
          <h1 className="agents-title">
            <Bot size={22} aria-hidden /> {t("agents.title")}
          </h1>
          <p className="muted agents-sub">{t("agents.sub")}</p>
        </div>
        <div className="row wrap agents-actions">
          {AGENTS.map((a, i) => (
            <button
              key={a}
              className={`btn ${i === 0 ? "primary" : ""}`}
              onClick={() => void start(a)}
              disabled={missing || busy(a) || starting !== null}
              title={t(`agents.desc.${a}` as MsgKey)}
            >
              {starting === a ? <Loader2 size={16} className="spin" aria-hidden /> : a === "label_auditor" ? <ScanSearch size={16} aria-hidden /> : <Play size={16} aria-hidden />}
              {t(a === "label_auditor" ? "agents.runAuditor" : a === "ml_engineer" ? "agents.runEngineer" : "agents.runInvestigator")}
            </button>
          ))}
        </div>
      </header>

      {missing && (
        <div className="notice warn" role="status">
          <TriangleAlert size={18} className="icon" aria-hidden />
          <div>
            <b>{t("agents.apiMissing")}</b>
            <div className="muted" style={{ fontSize: 14 }}>
              {t("agents.apiMissingHint")}
            </div>
          </div>
        </div>
      )}
      {error && (
        <div className="notice error" role="alert">
          <CircleX size={18} className="icon" aria-hidden />
          <span>{error}</span>
        </div>
      )}

      <div className="agents-grid">
        <aside className="card runs-panel" aria-label={t("agents.runs")}>
          <div className="section-title" style={{ padding: "14px 14px 8px" }}>
            {t("agents.runs")}
          </div>
          {runs === null ? (
            <div className="row muted" style={{ padding: 14 }}>
              <Loader2 size={16} className="spin" aria-hidden /> {t("agents.loading")}
            </div>
          ) : runs.length === 0 ? (
            <div className="runs-empty muted">
              <b>{t("agents.noRuns")}</b>
              <span>{t("agents.noRunsHint")}</span>
            </div>
          ) : (
            <ul className="runs-list">
              {runs.map((r) => (
                <li key={r.id}>
                  <button className={`run-item ${r.id === selected ? "selected" : ""}`} onClick={() => setSelected(r.id)} aria-current={r.id === selected ? "true" : undefined}>
                    <span className="row" style={{ gap: 8, justifyContent: "space-between" }}>
                      <b className="run-name">{t(`agents.${r.agent}` as MsgKey)}</b>
                      <StatusBadge status={r.status} />
                    </span>
                    <span className="row faint mono run-meta">
                      <span>{usd(r.cost_usd)}</span>
                      <span>
                        {r.steps_count} {t("agents.steps")}
                      </span>
                      <span className="spacer" />
                      <span>{clock(r.created_at)}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </aside>

        <section className="run-main" aria-label="Run">
          {current ? (
            <RunView key={current.id} runId={current.id} listActive={ACTIVE.has(current.status)} onRunUpdate={onRunUpdate} />
          ) : (
            <div className="card agents-intro">
              {runs && runs.length > 0 && <p className="muted">{t("agents.selectRun")}</p>}
              {AGENTS.map((a) => (
                <div key={a} className="intro-item">
                  <span className="intro-icon">{a === "label_auditor" ? <ScanSearch size={20} aria-hidden /> : <Wrench size={20} aria-hidden />}</span>
                  <div>
                    <b>{t(`agents.${a}` as MsgKey)}</b>
                    <p className="muted" style={{ margin: "4px 0 0", fontSize: 14 }}>
                      {t(`agents.desc.${a}` as MsgKey)}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          )}
          <ValuePanel />
        </section>
      </div>
    </div>
  );
}

function RunView({ runId, listActive, onRunUpdate }: { runId: string; listActive: boolean; onRunUpdate: (r: AgentRun) => void }) {
  const t = useT();
  const [run, setRun] = useState<AgentRun | null>(null);
  const [steps, setSteps] = useState<AgentStep[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [actionBusy, setActionBusy] = useState(false);
  const [lightbox, setLightbox] = useState<string | null>(null);
  const lastIdx = useRef<number | undefined>(undefined);
  const inFlight = useRef(false);
  const feed = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const [unseen, setUnseen] = useState(false);
  const updateRef = useRef(onRunUpdate);
  updateRef.current = onRunUpdate;

  const poll = useCallback(async () => {
    if (inFlight.current) return;
    inFlight.current = true;
    try {
      const d: AgentRunDetail = await api.agentRun(runId, lastIdx.current);
      const { steps: fresh, ...meta } = d;
      setRun(meta);
      updateRef.current(meta);
      if (fresh.length > 0) {
        const maxIdx = Math.max(...fresh.map((s) => s.idx));
        lastIdx.current = Math.max(lastIdx.current ?? -1, maxIdx);
        setSteps((prev) => {
          const seen = new Set(prev.map((s) => s.idx));
          return [...prev, ...fresh.filter((s) => !seen.has(s.idx))].sort((a, b) => a.idx - b.idx);
        });
      }
      setError(null);
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      inFlight.current = false;
    }
  }, [runId]);

  useEffect(() => {
    void poll();
  }, [poll]);

  // The runs list may see a resume/cancel made elsewhere before this view does, so either source re-enables polling.
  const active = run ? ACTIVE.has(run.status) || listActive : true;
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => void poll(), 1000);
    return () => window.clearInterval(id);
  }, [poll, active]);

  // Auto-scroll to the newest step unless the user scrolled up to read.
  useLayoutEffect(() => {
    const el = feed.current;
    if (!el) return;
    if (stick.current) el.scrollTop = el.scrollHeight;
    else setUnseen(true);
  }, [steps.length]);

  function onScroll() {
    const el = feed.current;
    if (!el) return;
    stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
    if (stick.current) setUnseen(false);
  }

  function jumpToEnd() {
    const el = feed.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    stick.current = true;
    setUnseen(false);
  }

  async function act(fn: () => Promise<AgentRun>) {
    setActionBusy(true);
    setError(null);
    try {
      const r = await fn();
      setRun(r);
      onRunUpdate(r);
      void poll();
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setActionBusy(false);
    }
  }

  if (!run) {
    return (
      <div className="card card-pad row muted">
        {error ? (
          <span className="notice error" role="alert" style={{ width: "100%" }}>
            {error}
          </span>
        ) : (
          <>
            <Loader2 size={16} className="spin" aria-hidden /> {t("agents.loading")}
          </>
        )}
      </div>
    );
  }

  const budgetPct = run.budget_usd > 0 ? Math.min(100, (run.cost_usd / run.budget_usd) * 100) : 0;
  const stepPct = run.max_steps > 0 ? Math.min(100, (run.steps_count / run.max_steps) * 100) : 0;
  const canResume = run.status === "interrupted" || run.status === "failed";

  return (
    <div className="card run-card">
      <div className="run-head">
        <div className="row wrap" style={{ gap: 10 }}>
          <span className="run-agent">{t(`agents.${run.agent}` as MsgKey)}</span>
          <StatusBadge status={run.status} />
          <span className="spacer" />
          {ACTIVE.has(run.status) && (
            <button className="btn sm danger" onClick={() => void act(() => api.cancelAgent(run.id))} disabled={actionBusy}>
              <Square size={13} aria-hidden /> {t("agents.cancel")}
            </button>
          )}
          {canResume && (
            <button className="btn sm" onClick={() => void act(() => api.resumeAgent(run.id))} disabled={actionBusy}>
              <RotateCcw size={14} aria-hidden /> {t("agents.resume")}
            </button>
          )}
        </div>
        {run.goal && (
          <p className="run-goal" title={run.goal}>
            {run.goal}
          </p>
        )}
        <div className="run-metrics">
          <div className="run-metric">
            <span className="faint">{t("agents.model")}</span>
            <span className="mono">
              {run.model}
              {run.effort ? ` · ${run.effort}` : ""}
            </span>
          </div>
          <div className="run-metric">
            <span className="faint">{t("agents.key")}</span>
            <span className="mono">#{run.key_slot}</span>
          </div>
          <div className="run-metric">
            <span className="faint">{t("agents.steps")}</span>
            <span className="mono">
              {run.steps_count} / {run.max_steps}
            </span>
            <span className="meter" aria-hidden>
              <span style={{ width: `${stepPct}%` }} />
            </span>
          </div>
          <div className="run-metric">
            <span className="faint">
              {t("agents.cost")} / {t("agents.budget")}
            </span>
            <span className="mono">
              {usd(run.cost_usd)} / {usd(run.budget_usd)}
            </span>
            <span className={`meter ${budgetPct > 85 ? "hot" : ""}`} aria-hidden>
              <span style={{ width: `${budgetPct}%` }} />
            </span>
          </div>
        </div>
      </div>

      {run.status === "waiting_human" && run.pending_approval && (
        <HumanGate run={run} busy={actionBusy} onDecide={(approved, note) => void act(() => api.agentDecision(run.id, approved, note))} />
      )}

      <div className="feed-wrap">
        <div className="feed" ref={feed} onScroll={onScroll} aria-live="polite" aria-label="Agent log">
          {steps.length === 0 ? (
            <div className="row muted" style={{ padding: 18 }}>
              {active ? <Loader2 size={16} className="spin" aria-hidden /> : null}
              {active ? t("agents.waitingSteps") : "—"}
            </div>
          ) : (
            <ol className="steps-feed">
              {steps.map((s, i) => (
                <StepRow key={s.idx} step={s} afterError={i > 0 && (steps[i - 1].is_error || steps[i - 1].kind === "error")} onImage={setLightbox} />
              ))}
            </ol>
          )}
          {run.status === "running" && steps.length > 0 && (
            <div className="feed-live faint">
              <Loader2 size={14} className="spin" aria-hidden /> {t("status.running")}…
            </div>
          )}
        </div>
        {unseen && (
          <button className="btn sm primary feed-jump" onClick={jumpToEnd}>
            <ChevronDown size={14} aria-hidden /> {t("agents.newSteps")}
          </button>
        )}
      </div>

      {(run.error || (run.result && !ACTIVE.has(run.status))) && (
        <div className="run-foot">
          {run.error && (
            <div className="notice error" role="alert">
              <CircleX size={18} className="icon" aria-hidden />
              <div style={{ minWidth: 0 }}>
                <b>{t("agents.error")}</b>
                <pre className="code-block">{run.error}</pre>
              </div>
            </div>
          )}
          {run.result && !ACTIVE.has(run.status) && (
            <details className="result-block">
              <summary>{t("agents.result")}</summary>
              <pre className="code-block">{JSON.stringify(run.result, null, 2)}</pre>
            </details>
          )}
        </div>
      )}
      {error && (
        <div className="notice error" role="alert" style={{ margin: "0 16px 16px" }}>
          {error}
        </div>
      )}
      {lightbox && (
        <div className="modal-back" role="dialog" aria-modal="true" aria-label={t("agents.framesSeen")} onClick={() => setLightbox(null)}>
          <div className="lightbox" onClick={(e) => e.stopPropagation()}>
            <img src={lightbox} alt={t("agents.framesSeen")} />
            <button className="btn sm lightbox-close" onClick={() => setLightbox(null)} autoFocus aria-label={t("agents.close")}>
              <X size={16} aria-hidden />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function formatInput(input: unknown): string {
  if (input === null || input === undefined) return "";
  if (typeof input === "string") return input;
  try {
    return JSON.stringify(input, null, 2);
  } catch {
    return String(input);
  }
}

function StepRow({ step, afterError, onImage }: { step: AgentStep; afterError: boolean; onImage: (url: string) => void }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const Icon = KIND_ICON[step.kind];
  const input = formatInput(step.input);
  const hasDetail = input.length > 0 || (step.output ?? "").length > 0;
  const bad = step.is_error || step.kind === "error";
  return (
    <li className={`step k-${step.kind} ${bad ? "is-error" : ""} ${afterError ? "after-error" : ""}`}>
      <span className="step-dot" aria-hidden>
        <Icon size={14} />
      </span>
      <div className="step-body">
        {afterError && (
          <span className="after-error-tag">
            <CornerDownRight size={12} aria-hidden /> {t("agents.afterError")}
          </span>
        )}
        <div className="step-line">
          <span className="sr-only">{t(`kind.${step.kind}` as MsgKey)}: </span>
          {step.tool && <span className={`tool-chip mono ${bad ? "bad" : ""}`}>{step.tool}</span>}
          <span className="step-summary">{step.summary || t(`kind.${step.kind}` as MsgKey)}</span>
          <span className="spacer" />
          {step.cost_usd > 0 && <span className="mono faint step-cost">{usd(step.cost_usd)}</span>}
          <span className="mono faint step-time">{clock(step.at)}</span>
          {hasDetail && (
            <button className="btn sm ghost step-toggle" onClick={() => setOpen(!open)} aria-expanded={open}>
              {open ? <ChevronDown size={14} aria-hidden /> : <ChevronRight size={14} aria-hidden />}
              <span className="sr-only">{open ? t("agents.hide") : t("agents.show")}</span>
            </button>
          )}
        </div>
        {open && (
          <div className="step-detail">
            {input && (
              <>
                <div className="detail-label">{t("agents.input")}</div>
                <pre className="code-block">{input}</pre>
              </>
            )}
            {step.output && (
              <>
                <div className="detail-label">{t("agents.output")}</div>
                <pre className={`code-block ${bad ? "bad" : ""}`}>{step.output}</pre>
              </>
            )}
          </div>
        )}
        {!open && step.output && bad && <pre className="code-block bad clamp">{step.output}</pre>}
        {step.images.length > 0 && (
          <div className="step-images" aria-label={t("agents.framesSeen")}>
            {step.images.map((src) => (
              <button key={src} className="step-thumb" onClick={() => onImage(src)} aria-label={t("agents.framesSeen")}>
                <img src={src} alt="" loading="lazy" />
              </button>
            ))}
          </div>
        )}
      </div>
    </li>
  );
}

function HumanGate({ run, busy, onDecide }: { run: AgentRun; busy: boolean; onDecide: (approved: boolean, note: string) => void }) {
  const t = useT();
  const [note, setNote] = useState("");
  const pa = run.pending_approval!;
  return (
    <section className="gate" aria-label={t("gate.title")}>
      <div className="row" style={{ gap: 8 }}>
        <Hand size={18} aria-hidden />
        <span className="gate-kicker">{t("gate.title")}</span>
      </div>
      <h2 className="gate-title">{pa.title}</h2>
      {pa.detail && <p className="gate-detail">{pa.detail}</p>}
      {pa.code && (
        <div>
          {pa.path && <div className="mono faint gate-path">{pa.path}</div>}
          <pre className="code-block gate-code">{pa.code}</pre>
        </div>
      )}
      <label className="field">
        <span>{t("gate.note")}</span>
        <input className="input" value={note} onChange={(e) => setNote(e.target.value)} maxLength={500} />
      </label>
      <div className="row wrap" style={{ gap: 8 }}>
        <button className="btn primary" onClick={() => onDecide(true, note)} disabled={busy}>
          <CircleCheck size={16} aria-hidden /> {t("gate.approve")}
        </button>
        <button className="btn danger" onClick={() => onDecide(false, note)} disabled={busy}>
          <CircleX size={16} aria-hidden /> {t("gate.reject")}
        </button>
      </div>
    </section>
  );
}
