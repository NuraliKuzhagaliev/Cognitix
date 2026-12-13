import { Copy, RefreshCw, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, type DeviceInfo, type DevicesInfo } from "../api";
import { useLocale, useP, type PartKey } from "../i18n.parts";
import { useWs } from "./context";

/** The retraining loop on the Deploy page: devices that send uncertain frames back and update themselves.
 * Tokens are shown once, right after a device is added; the server keeps only their hash. */

const STATE_KEY: Record<NonNullable<DeviceInfo["state"]>, PartKey> = {
  running: "devices.stRunning",
  updating: "devices.stUpdating",
  rolled_back: "devices.stRolledBack",
  update_failed: "devices.stUpdateFailed",
  stopped: "devices.stStopped",
  starting: "devices.stStarting",
};
const STATE_TONE: Record<NonNullable<DeviceInfo["state"]>, string> = {
  running: "ok",
  updating: "",
  rolled_back: "warn",
  update_failed: "danger",
  stopped: "",
  starting: "",
};
const POLL_MS = 10_000;

export function Devices() {
  const t = useP();
  const locale = useLocale();
  const ws = useWs();
  const pid = ws.project.id;
  const [info, setInfo] = useState<DevicesInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [fresh, setFresh] = useState<{ name: string; token: string } | null>(null);
  const [copied, setCopied] = useState(false);
  const [open, setOpen] = useState(false);

  const load = useCallback(async () => {
    try {
      setInfo(await api.devices(pid));
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  }, [pid]);

  useEffect(() => {
    void load();
  }, [load]);
  useEffect(() => {
    if (!open) return; // poll only while the panel is open
    const id = window.setInterval(() => void load(), POLL_MS);
    return () => window.clearInterval(id);
  }, [load, open]);

  const add = async () => {
    setBusy(true);
    try {
      const r = await api.addDevice(pid, name.trim());
      setFresh({ name: r.device.name, token: r.token });
      setCopied(false);
      setName("");
      await load();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const remove = async (d: DeviceInfo) => {
    if (!window.confirm(t("devices.confirmRemove", { name: d.name }))) return;
    try {
      await api.removeDevice(pid, d.id);
      await load();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  const pin = async (version: string) => {
    const ask = version ? t("devices.confirmPin", { v: version }) : t("devices.confirmNewest", { v: info?.newest ?? "—" });
    if (!window.confirm(ask)) return;
    try {
      setInfo(await api.deviceTarget(pid, version || null));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  const ago = (at: number | null) => {
    if (!at) return t("devices.never");
    const s = Math.max(0, Date.now() / 1000 - at);
    if (s < 90) return t("devices.secondsAgo", { n: Math.round(s) });
    if (s < 5400) return t("devices.minutesAgo", { n: Math.round(s / 60) });
    return new Date(at * 1000).toLocaleString(locale);
  };

  const nameOk = /^[\p{L}\p{N}_ .-]{1,40}$/u.test(name.trim()); // the server's rule (Python \w: letters of any script)
  const live = (info?.devices ?? []).filter((d) => !d.revoked);
  // Versions that failed on a device (it rolled back or could not update): marked in the version picker.
  const failedOn = new Map<string, number>();
  for (const d of live) {
    const v = (d.state === "rolled_back" || d.state === "update_failed") && d.status.failed_version;
    if (v) failedOn.set(v, (failedOn.get(v) ?? 0) + 1);
  }
  const token = fresh?.token ?? "cgx_…";
  const command = [
    "python -m cognitix.device_api        # " + t("devices.cmdGateway"),
    "",
    "# " + t("devices.cmdOnDevice"),
    "export COGNITIX_DEVICE_TOKEN=\"" + token + "\"            # Linux, macOS",
    "$env:COGNITIX_DEVICE_TOKEN = \"" + token + "\"           # Windows PowerShell",
    "python device.py --root cognitix-device --server http://COGNITIX_PC:8010 -- --stream dock=rtsp://…",
  ].join("\n");

  return (
    <details
      className="plan-defaults"
      open={live.length > 0 || undefined}
      onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}
    >
      <summary>{t("devices.title")}</summary>
      <div className="stack" style={{ gap: 12, marginTop: 8 }}>
        <p className="muted" style={{ margin: 0, fontSize: 14 }}>
          {t("devices.about")}
        </p>
        {error && (
          <div className="notice warn" role="alert">
            {error}
          </div>
        )}

        {info && info.frames_waiting > 0 && (
          <div className="notice row wrap" style={{ gap: 10 }}>
            <span>{t("devices.waiting", { n: info.frames_waiting })}</span>
            <button className="btn sm" onClick={() => ws.go("validate")}>
              {t("devices.review")}
            </button>
          </div>
        )}

        {info && info.packages.length > 0 && (
          <label className="field" style={{ maxWidth: 420 }}>
            <span>{t("devices.runs")}</span>
            <select value={info.target ?? ""} onChange={(e) => void pin(e.target.value)}>
              <option value="">{t("devices.newest", { v: info.newest ?? "—" })}</option>
              {[...info.packages].reverse().map((v) => (
                <option key={v} value={v}>
                  {t("devices.pinned", { v })}
                  {failedOn.has(v) ? ` · ${t("devices.failedOn", { n: failedOn.get(v) ?? 0 })}` : ""}
                </option>
              ))}
            </select>
          </label>
        )}

        {!info && !error && <p className="faint" style={{ margin: 0 }}>{t("devices.loading")}</p>}
        {info && live.length === 0 && <p className="faint" style={{ margin: 0 }}>{t("devices.none")}</p>}

        {live.length > 0 && (
          <div style={{ overflowX: "auto" }}>
            <table className="cls-table" style={{ display: "table", width: "100%" }}>
              <thead>
                <tr>
                  <th scope="col" style={{ textAlign: "left" }}>{t("devices.colName")}</th>
                  <th scope="col" style={{ textAlign: "left" }}>{t("devices.colState")}</th>
                  <th scope="col">{t("devices.colVersion")}</th>
                  <th scope="col" className="wide-only">{t("devices.colSeen")}</th>
                  <th scope="col" className="wide-only">{t("devices.colFrames")}</th>
                  <th scope="col"><span className="sr-only">{t("devices.remove")}</span></th>
                </tr>
              </thead>
              <tbody>
                {live.map((d) => (
                  <tr key={d.id}>
                    <th scope="row">{d.name}</th>
                    <td style={{ textAlign: "left" }}>
                      {d.state ? (
                        <span className={`pill ${STATE_TONE[d.state]}`}>{t(STATE_KEY[d.state])}</span>
                      ) : (
                        <span className="faint">{t("devices.notYet")}</span>
                      )}
                      {(d.state === "rolled_back" || d.state === "update_failed") && d.status.failed_version && (
                        <div className="faint" style={{ fontSize: 12, marginTop: 4, maxWidth: 360 }}>
                          {t("devices.failedWhy", { v: d.status.failed_version, why: d.status.reason ?? "" })}
                        </div>
                      )}
                      {!!d.status.stats?.camera_issues && (
                        <div style={{ fontSize: 12, marginTop: 4, maxWidth: 360, color: "var(--warn)" }}>
                          {t("devices.cameraIssues", {
                            n: d.status.stats.camera_issues,
                            what: d.status.stats.issues?.length
                              ? d.status.stats.issues.map((i) => t(`devices.issue.${i}` as PartKey)).join(", ")
                              : t("devices.issue.other"),
                          })}
                        </div>
                      )}
                      {!!d.status.stats?.lost_alerts && (
                        <div style={{ fontSize: 12, marginTop: 4, maxWidth: 360, color: "var(--warn)" }}>
                          {t("devices.lostAlerts", { n: d.status.stats.lost_alerts })}
                        </div>
                      )}
                    </td>
                    <td className="mono">{d.version ?? "—"}</td>
                    <td className="wide-only">{ago(d.last_seen)}</td>
                    <td className="mono wide-only">{d.frames_received}</td>
                    <td>
                      <button className="btn sm ghost" onClick={() => void remove(d)} aria-label={t("devices.removeName", { name: d.name })}>
                        <Trash2 size={14} aria-hidden />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <form
          className="row wrap"
          style={{ gap: 8, alignItems: "flex-end" }}
          onSubmit={(e) => {
            e.preventDefault();
            if (nameOk && !busy) void add();
          }}
        >
          <label className="field" style={{ flex: "1 1 220px", maxWidth: 320 }}>
            <span>{t("devices.name")}</span>
            <input value={name} maxLength={40} onChange={(e) => setName(e.target.value)} placeholder={t("devices.namePh")} />
          </label>
          <button className="btn" type="submit" disabled={!nameOk || busy}>
            {t("devices.add")}
          </button>
          <button className="btn ghost" type="button" onClick={() => void load()} aria-label={t("devices.refresh")}>
            <RefreshCw size={15} aria-hidden />
          </button>
        </form>

        {fresh && (
          <div className="notice warn stack" style={{ gap: 6 }} role="status">
            <b>{t("devices.tokenOnce", { name: fresh.name })}</b>
            <div className="row wrap" style={{ gap: 8 }}>
              <code className="mono" style={{ wordBreak: "break-all" }}>{fresh.token}</code>
              <button className="btn sm" onClick={() => void copy(fresh.token)}>
                <Copy size={14} aria-hidden /> {copied ? t("devices.copied") : t("devices.copy")}
              </button>
            </div>
          </div>
        )}
        <pre className="code-block">{command}</pre>
        <p className="faint" style={{ margin: 0, fontSize: 13 }}>
          {t("devices.note")}
        </p>
      </div>
    </details>
  );
}
