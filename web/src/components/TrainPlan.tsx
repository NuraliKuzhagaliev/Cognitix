import { Check, Sparkles, X } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api } from "../api";
import { type PartKey, useP } from "../i18n.parts";
import type { PlanCatalog, PlanField, PlanSettings, PlanSummary, Task, TrainPlan } from "../types";

const FIELDS: PlanField[] = ["architecture", "imgsz", "tiling", "epochs_max", "patience"];

function usd(n: number): string {
  return `$${n < 0.1 ? n.toFixed(3) : n.toFixed(2)}`;
}

/** Claude's ML engineer proposes the model and settings; the human edits and approves, and only then training starts. */
export function TrainPlanCard({
  pid,
  task,
  plan,
  catalog,
  estimateUsd,
  canTrain,
  busy,
  onChanged,
}: {
  pid: string;
  task: Task;
  plan: TrainPlan | null;
  catalog: PlanCatalog;
  estimateUsd: number;
  canTrain: boolean;
  busy: boolean;
  onChanged: () => Promise<void> | void;
}) {
  const t = useP();
  const [asking, setAsking] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const open = plan && plan.current && plan.status === "proposed" ? plan : null;
  const [form, setForm] = useState<PlanSettings | null>(open?.proposed ?? null);
  useEffect(() => setForm(open?.proposed ?? null), [open?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  async function ask() {
    setError(null);
    setAsking(true);
    try {
      await api.proposeTrainPlan(pid);
      await onChanged();
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setAsking(false);
    }
  }

  async function decide(approved: boolean) {
    if (!open || !form) return;
    setError(null);
    setSending(true);
    try {
      await api.decideTrainPlan(pid, open.id, approved ? { approved, ...form } : { approved });
      await onChanged();
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setSending(false);
    }
  }

  const detection = task === "detection";
  const changed = (k: PlanField) => open && form && form[k] !== open.proposed[k];
  const mark = (k: PlanField) => (changed(k) ? <span className="pill warn plan-changed">{t("plan.changed")}</span> : null);
  const arch = catalog.archs.find((a) => a.id === form?.architecture);

  return (
    <section className="card card-pad stack plan-card" aria-labelledby="plan-title">
      <div className="row">
        <Sparkles size={18} aria-hidden />
        <h2 id="plan-title" className="section-title" style={{ margin: 0 }}>
          {t("plan.title")}
        </h2>
      </div>
      <p className="muted" style={{ margin: 0 }}>
        {t("plan.about")}
      </p>

      {plan && !plan.current && <div className="notice">{t("plan.oldDataset", { v: plan.dataset_version })}</div>}
      {plan?.current && plan.status === "rejected" && <div className="faint">{t("plan.rejected")}</div>}
      {plan?.current && plan.status === "approved" && plan.final && (
        <div className="notice ok">
          <Check size={16} aria-hidden /> {t("plan.approved", { arch: plan.final.architecture, size: plan.final.imgsz })}
        </div>
      )}

      {!open && (
        <div>
          <button className="btn primary btn-wrap" disabled={asking || busy} onClick={() => void ask()} aria-busy={asking}>
            <Sparkles size={16} aria-hidden /> {asking ? t("plan.asking") : t("plan.ask", { usd: usd(estimateUsd) })}
          </button>
        </div>
      )}

      {open && form && (
        <div className="stack plan-open">
          {open.source === "claude" ? (
            <span className="pill plan-source">{t("plan.byClaude", { usd: usd(open.cost_usd) })}</span>
          ) : (
            <div className="notice warn">{t("plan.byDefault", { error: open.error ?? "" })}</div>
          )}
          {open.reason && <p style={{ margin: 0 }}>{open.reason}</p>}
          <div className="row wrap plan-fields">
            <label className="field plan-arch">
              <span>
                {t("plan.arch")} {mark("architecture")}
              </span>
              <select className="input mono" value={form.architecture} onChange={(e) => setForm({ ...form, architecture: e.target.value })}>
                {catalog.archs.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.id} · {t("plan.params", { n: a.params_m })}
                  </option>
                ))}
              </select>
            </label>
            <label className="field" style={{ width: 160 }}>
              <span>
                {t("plan.size")} {mark("imgsz")}
              </span>
              <select className="input mono" value={form.imgsz} onChange={(e) => setForm({ ...form, imgsz: Number(e.target.value) })} disabled={catalog.imgsz.length < 2}>
                {catalog.imgsz.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
            {detection && (
              <label className="field" style={{ width: 200 }}>
                <span>
                  {t("train.tiling")} {mark("tiling")}
                </span>
                <select className="input" value={form.tiling} onChange={(e) => setForm({ ...form, tiling: e.target.value as PlanSettings["tiling"] })}>
                  <option value="auto">{t("train.tilingAuto")}</option>
                  <option value="on">{t("train.tilingOn")}</option>
                  <option value="off">{t("train.tilingOff")}</option>
                </select>
              </label>
            )}
            <label className="field" style={{ width: 160 }}>
              <span>
                {t("train.epochs")} {mark("epochs_max")}
              </span>
              <input className="input mono" type="number" min={1} max={1000} value={form.epochs_max} onChange={(e) => setForm({ ...form, epochs_max: Number(e.target.value) })} />
            </label>
            <label className="field" style={{ width: 200 }}>
              <span>
                {t("plan.patience")} {mark("patience")}
              </span>
              <input className="input mono" type="number" min={1} max={100} value={form.patience} onChange={(e) => setForm({ ...form, patience: Number(e.target.value) })} />
            </label>
          </div>
          {arch && (
            <div className="faint" style={{ fontSize: 14 }}>
              {t(`plan.about.${arch.id}` as PartKey)} · {arch.licence}
            </div>
          )}
          {open.risks.length > 0 && (
            <div style={{ fontSize: 14 }}>
              <b>{t("plan.risks")}</b>
              <ul className="plan-risks">
                {open.risks.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            </div>
          )}
          <div className="row wrap">
            <button className="btn primary lg" disabled={sending || busy || !canTrain} onClick={() => void decide(true)}>
              <Check size={18} aria-hidden /> {t("plan.approve")}
            </button>
            <button className="btn" disabled={sending} onClick={() => void decide(false)}>
              <X size={16} aria-hidden /> {t("plan.reject")}
            </button>
          </div>
        </div>
      )}
      {error && (
        <div className="notice error" role="alert">
          {error}
        </div>
      )}
    </section>
  );
}

/** One line on a training run: which plan it ran with and who decided. */
export function PlanLine({ plan }: { plan: PlanSummary | null | undefined }) {
  const t = useP();
  if (!plan?.final) return null;
  const who = plan.source === "claude" ? t("plan.whoClaude") : t("plan.whoDefault");
  const edits = plan.edited.filter((f) => FIELDS.includes(f)).map((f) => t(`plan.field.${f}`));
  return (
    <div style={{ fontSize: 14 }}>
      <b>{t("plan.ranWith", { arch: plan.final.architecture, size: plan.final.imgsz, who })}</b>
      {edits.length > 0 && <span className="muted"> · {t("plan.youChanged", { fields: edits.join(", ") })}</span>}
      {plan.reason && (
        <div className="muted">
          {edits.length > 0 && <b>{t("plan.engineerSaid", { arch: plan.proposed.architecture, size: plan.proposed.imgsz })} </b>}
          {plan.reason}
        </div>
      )}
    </div>
  );
}
