import { Coins, Cpu, Gauge, Timer } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api, usd } from "../api";
import { useT } from "../i18n";
import type { ValueMetrics } from "../types";
import { useWs } from "./context";
import { ManualTrial } from "./ManualTrial";

function ms(v: number): string {
  return v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${v.toFixed(v < 10 ? 1 : 0)} ms`;
}

function secs(v: number): string {
  return v >= 60 ? `${(v / 60).toFixed(1)} min` : `${v.toFixed(1)} s`;
}

export function ValuePanel() {
  const ws = useWs();
  const t = useT();
  const pid = ws.project.id;
  const [m, setM] = useState<ValueMetrics | null>(null);
  const [state, setState] = useState<"loading" | "ok" | "missing" | "error">("loading");
  const [error, setError] = useState<string | null>(null);
  const [trialOpen, setTrialOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    const load = () =>
      api
        .value(pid)
        .then((v) => {
          if (!alive) return;
          setM(v);
          setState("ok");
        })
        .catch((e: ApiError) => {
          if (!alive) return;
          if (e.status === 404) setState("missing");
          else {
            setError(e.message);
            setState("error");
          }
        });
    void load();
    const id = window.setInterval(load, 10000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [pid]);

  if (state === "missing" || state === "loading") return null;
  if (state === "error" || !m) {
    return (
      <div className="notice error" role="alert">
        {error}
      </div>
    );
  }

  const nm = <span className="faint value-nm">{t("value.notMeasured")}</span>;
  const pct = m.acceptance_rate === null ? null : Math.round(m.acceptance_rate * 100);
  // Bars compare two measured values; with only one side measured there is nothing to compare, so no bar.
  const latBoth = m.claude_latency_ms_per_frame !== null && m.local_model_ms_per_frame !== null;
  const maxLatency = Math.max(m.claude_latency_ms_per_frame ?? 0, m.local_model_ms_per_frame ?? 0);
  const bar = (v: number | null) => (!latBoth || v === null || maxLatency === 0 ? 0 : Math.max(2, (v / maxLatency) * 100));
  const secBoth = m.manual_trial !== null && m.review_seconds_per_frame !== null;
  const maxSecs = Math.max(m.manual_trial?.seconds_per_frame ?? 0, m.review_seconds_per_frame ?? 0);
  const sbar = (v: number | null) => (!secBoth || v === null || maxSecs === 0 ? 0 : Math.max(2, (v / maxSecs) * 100));

  return (
    <section className="card value-panel" aria-label={t("value.title")}>
      <div className="value-head">
        <div className="section-title">{t("value.title")}</div>
        <span className="faint" style={{ fontSize: 12 }}>
          {t("value.sub")}
        </span>
        <span className="value-actions" style={{ marginLeft: "auto" }}>
          <button className="btn sm" onClick={() => setTrialOpen(true)}>
            <Timer size={14} aria-hidden /> {t("value.trialStart")}
          </button>
        </span>
      </div>
      {trialOpen && <ManualTrial pid={pid} onClose={() => setTrialOpen(false)} onSaved={setM} />}
      <div className="value-grid">
        <div className="value-cell">
          <div className="value-label">
            <Gauge size={14} aria-hidden /> {t("value.acceptance")}
          </div>
          <div className="value-big mono">{pct === null ? nm : `${pct}%`}</div>
          {pct !== null && (
            <span className="meter ok" aria-hidden>
              <span style={{ width: `${pct}%` }} />
            </span>
          )}
          <div className="faint value-foot mono">
            ✓{m.accepted_without_edit} · ✎{m.corrected} · ✕{m.rejected} · +{m.added_by_user}
            <br />
            {m.claude_boxes_total} {t("value.boxes")}
          </div>
        </div>
        <div className="value-cell">
          <div className="value-label">
            <Coins size={14} aria-hidden /> {t("value.costFrame")}
          </div>
          <div className="value-big mono">{m.cost_per_frame_usd === null ? nm : usd(m.cost_per_frame_usd)}</div>
          <div className="faint value-foot">
            {t("value.labelingCost")}: <span className="mono">{usd(m.labeling_cost_usd)}</span>
          </div>
        </div>
        <div className="value-cell">
          <div className="value-label">
            <Cpu size={14} aria-hidden /> {t("value.claudeLatency")} / {t("value.localLatency")}
          </div>
          <div className="cmp">
            <span className="cmp-name">Claude</span>
            <span className="meter" aria-hidden>
              <span style={{ width: `${bar(m.claude_latency_ms_per_frame)}%` }} />
            </span>
            <span className="mono cmp-val">{m.claude_latency_ms_per_frame === null ? nm : ms(m.claude_latency_ms_per_frame)}</span>
          </div>
          <div className="cmp">
            <span className="cmp-name">ONNX</span>
            <span className="meter ok" aria-hidden>
              <span style={{ width: `${bar(m.local_model_ms_per_frame)}%` }} />
            </span>
            <span className="mono cmp-val">{m.local_model_ms_per_frame === null ? nm : ms(m.local_model_ms_per_frame)}</span>
          </div>
          <div className="faint value-foot">
            {t("value.fps")}: <span className="mono">{m.local_fps === null ? t("value.notMeasured") : m.local_fps.toFixed(1)}</span>
            {m.local_cpu && <> · {m.local_cpu}</>}
          </div>
        </div>
        <div className="value-cell">
          <div className="value-label">
            <Timer size={14} aria-hidden /> {t("value.manual")} / {t("value.review")}
          </div>
          <div className="cmp">
            <span className="cmp-name">Manual</span>
            <span className="meter" aria-hidden>
              <span style={{ width: `${sbar(m.manual_trial?.seconds_per_frame ?? null)}%` }} />
            </span>
            <span className="mono cmp-val">{m.manual_trial ? secs(m.manual_trial.seconds_per_frame) : nm}</span>
          </div>
          <div className="cmp">
            <span className="cmp-name">Review</span>
            <span className="meter ok" aria-hidden>
              <span style={{ width: `${sbar(m.review_seconds_per_frame)}%` }} />
            </span>
            <span className="mono cmp-val">{m.review_seconds_per_frame === null ? nm : secs(m.review_seconds_per_frame)}</span>
          </div>
          {m.manual_trial && (
            <div className="faint value-foot">
              {m.manual_trial.frames} {t("value.trialFrames")}
              <br />
              IoU <span className="mono">{m.manual_trial.mean_iou === null ? "—" : m.manual_trial.mean_iou.toFixed(2)}</span> {t("value.trialQuality")} ·{" "}
              {t("trial.missed")} <span className="mono">{m.manual_trial.missed}</span> · {t("trial.extra")}{" "}
              <span className="mono">{m.manual_trial.extra}</span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
