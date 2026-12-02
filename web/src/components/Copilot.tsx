import { Bot, Loader2, PanelRightClose, PanelRightOpen, Send } from "lucide-react";
import { useState } from "react";
import { ApiError, api, usd } from "../api";
import type { CopilotAction, Stage } from "../types";
import { useWs, type WsApi } from "./context";
import { useP } from "../i18n.parts";
import { STAGE_LABEL } from "./stagesMeta";

interface Msg {
  role: "user" | "bot";
  text: string;
  actions?: CopilotAction[];
  cost?: number;
}

function runAction(ws: WsApi, a: CopilotAction) {
  switch (a.action) {
    case "show_disputed":
      ws.setDisputedOnly(true);
      ws.go("validate");
      break;
    case "goto_frame":
      ws.go("validate", a.arg || null);
      break;
    case "open_stage":
      ws.go((a.arg as Stage) || "validate");
      break;
    case "edit_zone":
    case "edit_rule":
      ws.go("improve");
      break;
    case "start_labeling":
      ws.go("discover");
      break;
    case "export_dataset":
      ws.go("validate");
      break;
  }
}

/** Suggestions computed from project state, free (no Claude call). */
function suggestions(ws: WsApi, stage: Stage, t: ReturnType<typeof useP>): CopilotAction[] {
  const c = ws.project.counts;
  const out: CopilotAction[] = [];
  if (!ws.project.spec) out.push({ label: t("cop.describe"), action: "open_stage", arg: "describe" });
  if (c.frames_disputed_open > 0)
    out.push({ label: t("cop.showDisputed", { n: c.frames_disputed_open }), action: "show_disputed", arg: "" });
  if (ws.project.video?.status === "ready" && c.frames_proposed + c.frames_validated === 0)
    out.push({ label: t("cop.estimate"), action: "start_labeling", arg: "" });
  if (!ws.project.zone && ws.project.spec?.event?.type === "zone_entry")
    out.push({ label: t("cop.drawZone"), action: "edit_zone", arg: "" });
  if (c.frames_validated > 0 && stage !== "validate")
    out.push({ label: t("cop.openValidate", { n: c.frames_validated }), action: "open_stage", arg: "validate" });
  if (c.events > 0 && stage !== "improve") out.push({ label: t("cop.openEvents", { n: c.events }), action: "open_stage", arg: "improve" });
  return out.slice(0, 4);
}

export function Copilot({ stage }: { stage: Stage }) {
  const ws = useWs();
  const [open, setOpen] = useState(() => window.innerWidth >= 1600);
  const [log, setLog] = useState<Msg[]>([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const t = useP();

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    const question = q.trim();
    if (!question || busy) return;
    setLog((l) => [...l, { role: "user", text: question }]);
    setQ("");
    setBusy(true);
    try {
      const r = await api.copilot(ws.project.id, question, ws.selection.frameId, ws.selection.objectId);
      setLog((l) => [...l, { role: "bot", text: r.answer, actions: r.actions, cost: r.cost_usd }]);
      void ws.reload();
    } catch (err) {
      setLog((l) => [...l, { role: "bot", text: (err as ApiError).message }]);
    } finally {
      setBusy(false);
    }
  }

  if (!open) {
    return (
      <aside className="copilot collapsed" aria-label="Copilot">
        <button className="nav-btn" style={{ margin: "10px auto" }} onClick={() => setOpen(true)} aria-label={t("cop.open")} title="Copilot">
          <PanelRightOpen size={20} />
        </button>
      </aside>
    );
  }

  const sugg = suggestions(ws, stage, t);
  return (
    <aside className="copilot" aria-label="Copilot">
      <div className="copilot-head">
        <Bot size={18} color="var(--accent)" aria-hidden />
        <b>Copilot</b>
        <div className="spacer" />
        <button className="btn ghost sm" onClick={() => setOpen(false)} aria-label={t("cop.collapse")}>
          <PanelRightClose size={16} />
        </button>
      </div>
      <div className="copilot-ctx" aria-label={t("cop.context")}>
        <span className="pill">{t("cop.stage")} {STAGE_LABEL[stage]}</span>
        {ws.selection.frameId && <span className="pill accent">{t("cop.frameSel")}</span>}
        {ws.selection.objectId && <span className="pill accent">{t("cop.objectSel")}</span>}
      </div>
      <div className="copilot-log">
        {sugg.length > 0 && (
          <div className="stack" style={{ gap: 6 }}>
            <span className="section-title">{t("cop.next")}</span>
            {sugg.map((a) => (
              <button key={a.label} className="btn sm" style={{ justifyContent: "flex-start" }} onClick={() => runAction(ws, a)}>
                {a.label}
              </button>
            ))}
          </div>
        )}
        {log.length === 0 && (
          <p className="muted" style={{ fontSize: 14, margin: 0 }}>
            {t("cop.empty")}
          </p>
        )}
        {log.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            <div>{m.text}</div>
            {m.actions && m.actions.length > 0 && (
              <div className="row wrap" style={{ marginTop: 8, gap: 6 }}>
                {m.actions.map((a, j) => (
                  <button key={j} className="btn sm primary" onClick={() => runAction(ws, a)}>
                    {a.label}
                  </button>
                ))}
              </div>
            )}
            {m.cost !== undefined && (
              <div className="faint mono" style={{ fontSize: 11, marginTop: 6 }}>
                {usd(m.cost)}
              </div>
            )}
          </div>
        ))}
        {busy && (
          <div className="msg bot row">
            <Loader2 size={15} className="spin" aria-hidden /> {t("cop.thinking")}
          </div>
        )}
      </div>
      <form className="copilot-form" onSubmit={(e) => void ask(e)}>
        <label className="sr-only" htmlFor="copilot-q">
          {t("cop.question")}
        </label>
        <div className="row">
          <input id="copilot-q" className="input" value={q} onChange={(e) => setQ(e.target.value)} placeholder={t("cop.placeholder")} />
          <button className="btn primary" disabled={busy || !q.trim()} aria-label={t("cop.send")}>
            <Send size={16} />
          </button>
        </div>
      </form>
    </aside>
  );
}
