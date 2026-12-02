import { KeyRound, X } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api, usd } from "../api";
import type { BudgetStatus } from "../types";
import { ROLE_LABEL } from "./stagesMeta";

export function Settings({ onClose }: { onClose: () => void }) {
  const [b, setB] = useState<BudgetStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pool, setPool] = useState("100");

  useEffect(() => {
    api
      .budget()
      .then((s) => {
        setB(s);
        setPool(String(s.billing.shared_pool_usd));
      })
      .catch((e: ApiError) => setError(e.message));
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  async function save(fn: () => Promise<BudgetStatus>) {
    try {
      setB(await fn());
      setError(null);
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  return (
    <div className="modal-back" onClick={onClose}>
      <div className="card card-pad modal stack" role="dialog" aria-modal="true" aria-labelledby="settings-h" onClick={(e) => e.stopPropagation()}>
        <div className="row">
          <KeyRound size={18} aria-hidden className="muted" />
          <h2 id="settings-h" style={{ fontSize: 20 }}>
            Ключи Claude и бюджет
          </h2>
          <div className="spacer" />
          <button className="btn ghost sm" onClick={onClose} aria-label="Закрыть">
            <X size={16} />
          </button>
        </div>
        <p className="muted" style={{ margin: 0, fontSize: 14 }}>
          Ключи хранятся только на сервере (.env) и в браузер не передаются. Расход считается по токенам из ответов API
          по прайсу {b?.model ?? "модели"}: ${b?.pricing_per_mtok.input}/${b?.pricing_per_mtok.output} за 1M токенов
          (вход/выход).
        </p>
        {error && <div className="notice error">{error}</div>}
        {b && (
          <>
            <table className="table">
              <thead>
                <tr>
                  <th>Слот</th>
                  <th>Ключ</th>
                  <th>Потрачено</th>
                  <th>Заявлено</th>
                </tr>
              </thead>
              <tbody>
                {b.slots.map((s) => (
                  <tr key={s.slot}>
                    <td className="mono">{s.slot}</td>
                    <td>
                      <span className="mono" style={{ fontSize: 13 }}>
                        {s.env_name}
                      </span>{" "}
                      {s.configured ? <span className="pill ok">задан</span> : <span className="pill danger">нет</span>}
                    </td>
                    <td className="mono">{usd(s.spent_usd)}</td>
                    <td className="mono">{usd(s.declared_budget_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="section-title">Какой ключ использует каждая роль</div>
            <div className="grid-2">
              {Object.entries(b.roles).map(([role, slot]) => (
                <label key={role} className="field">
                  <span>{ROLE_LABEL[role] ?? role}</span>
                  <select className="select" value={slot} onChange={(e) => void save(() => api.putRoles({ [role]: Number(e.target.value) }))}>
                    {b.slots.map((s) => (
                      <option key={s.slot} value={s.slot} disabled={!s.configured}>
                        Слот {s.slot}
                        {s.configured ? "" : " (не задан)"}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
            <div className="section-title">Биллинг</div>
            <label className="row" style={{ alignItems: "flex-start" }}>
              <input
                type="checkbox"
                checked={b.billing.shared_billing}
                onChange={(e) => void save(() => api.putBilling(e.target.checked, Number(pool) || 0))}
                style={{ marginTop: 4 }}
              />
              <span>
                <b>Общий биллинг</b>
                <span className="muted" style={{ display: "block", fontSize: 13 }}>
                  Если ключи из одной организации Anthropic, у них один баланс: лимит считается по общему пулу, а не по
                  ключам по отдельности.
                </span>
              </span>
            </label>
            {b.billing.shared_billing && (
              <label className="field" style={{ maxWidth: 220 }}>
                <span>Общий пул, $</span>
                <input
                  className="input mono"
                  inputMode="decimal"
                  value={pool}
                  onChange={(e) => setPool(e.target.value)}
                  onBlur={() => void save(() => api.putBilling(true, Number(pool) || 0))}
                />
              </label>
            )}
            <div className="muted" style={{ fontSize: 13 }}>
              Всего потрачено: <b className="mono">{usd(b.total_spent_usd)}</b>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
