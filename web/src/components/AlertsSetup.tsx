import { Download } from "lucide-react";
import { useState } from "react";
import { useP } from "../i18n.parts";

/** Builds the package's alerts.json (channels, language, clips) in the browser. Secrets are never typed here: the
 * file only names the environment variables the device reads them from. */

interface Props {
  title: string;
  lang: "en" | "ru";
}

const CHAT_ID = /^(-?\d{1,20}|@[A-Za-z][A-Za-z0-9_]{4,31})$/;
const URL_RE = /^https?:\/\/[^\s/]+/i;
const EMAIL = /^[^\s@,]+@[^\s@,]+\.[^\s@,]+$/;

export function AlertsSetup({ title, lang }: Props) {
  const t = useP();
  const [tg, setTg] = useState(true);
  const [chat, setChat] = useState("");
  const [tgClip, setTgClip] = useState(true);
  const [hook, setHook] = useState(false);
  const [url, setUrl] = useState("");
  const [sign, setSign] = useState(true);
  const [mail, setMail] = useState(false);
  const [host, setHost] = useState("");
  const [port, setPort] = useState("587");
  const [security, setSecurity] = useState<"starttls" | "ssl" | "none">("starttls");
  const [user, setUser] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [clips, setClips] = useState(true);

  const recipients = to.split(",").map((s) => s.trim()).filter(Boolean);
  const portNum = Number(port);
  const bad = {
    chat: tg && !CHAT_ID.test(chat.trim()),
    url: hook && !(URL_RE.test(url.trim()) && !/\s/.test(url.trim())),
    host: mail && !host.trim(),
    from: mail && !EMAIL.test(from.trim()),
    to: mail && !(recipients.length && recipients.every((r) => EMAIL.test(r))),
    port: mail && !(Number.isInteger(portNum) && portNum > 0 && portNum < 65536),
  };
  // Each message has an id that the fields it is about point to (aria-describedby).
  const problems: { id: string; text: string }[] = [];
  if (!tg && !hook && !mail) problems.push({ id: "alerts-err-none", text: t("alerts.needOne") });
  if (bad.chat) problems.push({ id: "alerts-err-chat", text: t("alerts.badChat") });
  if (bad.url) problems.push({ id: "alerts-err-url", text: t("alerts.badUrl") });
  if (bad.host || bad.from || bad.to) problems.push({ id: "alerts-err-email", text: t("alerts.badEmail") });
  if (bad.port) problems.push({ id: "alerts-err-port", text: t("alerts.badPort") });
  const invalid = (flag: boolean, id: string) => (flag ? { "aria-invalid": true, "aria-describedby": id } : {});

  const config = (() => {
    const channels: Record<string, unknown>[] = [];
    if (tg) channels.push({ type: "telegram", chat_id: chat.trim(), token_env: "COGNITIX_TELEGRAM_TOKEN", send_clip: clips && tgClip });
    if (hook) channels.push({ type: "webhook", url: url.trim(), ...(sign ? { secret_env: "COGNITIX_WEBHOOK_SECRET" } : {}) });
    if (mail)
      channels.push({
        type: "email",
        host: host.trim(),
        port: portNum,
        security,
        ...(user.trim() ? { user: user.trim(), password_env: "COGNITIX_SMTP_PASSWORD" } : {}),
        from: from.trim(),
        to: recipients,
      });
    return {
      title: title.slice(0, 200),
      language: lang,
      ...(clips ? { clip: { dir: "clips", before_s: 5, after_s: 5, fps: 10, keep: 200 } } : {}),
      channels,
    };
  })();

  const json = JSON.stringify(config, null, 2);
  const secrets = [
    tg && "COGNITIX_TELEGRAM_TOKEN=123456789:AA…",
    hook && sign && "COGNITIX_WEBHOOK_SECRET=…",
    mail && user.trim() && "COGNITIX_SMTP_PASSWORD=…",
  ].filter(Boolean) as string[];
  const commands = [
    ...secrets.map((s) => `export ${s}`),
    ...(secrets.length ? [`# Windows PowerShell: ${secrets.map((s) => `$env:${s.replace("=", '="')}"`).join("; ")}`] : []),
    "python run.py --test-alerts alerts.json",
    "python run.py --stream dock=rtsp://… --alerts alerts.json --alerts-log alerts.jsonl",
  ].join("\n");

  function download() {
    const blob = new Blob([json + "\n"], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "alerts.json";
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(a.href), 1000); // some browsers read the URL after click() returns
  }

  return (
    <details className="plan-defaults">
      <summary>{t("alerts.title")}</summary>
      <div className="stack" style={{ gap: 12, marginTop: 8 }}>
        <p className="muted" style={{ margin: 0, fontSize: 14 }}>{t("alerts.about")}</p>

        <fieldset className="alert-channel">
          <legend className="sr-only">Telegram</legend>
          <label className="row">
            <input type="checkbox" checked={tg} onChange={(e) => setTg(e.target.checked)} />
            <strong>Telegram</strong>
          </label>
          {tg && (
            <div className="stack" style={{ gap: 8 }}>
              <label className="field">
                <span>{t("alerts.chatId")}</span>
                <input className="input mono" value={chat} onChange={(e) => setChat(e.target.value)} placeholder="123456789" inputMode="text" {...invalid(bad.chat, "alerts-err-chat")} />
              </label>
              <p className="faint" style={{ margin: 0, fontSize: 13 }}>{t("alerts.chatHint")}</p>
              {clips && (
                <label className="row">
                  <input type="checkbox" checked={tgClip} onChange={(e) => setTgClip(e.target.checked)} />
                  {t("alerts.tgClip")}
                </label>
              )}
            </div>
          )}
        </fieldset>

        <fieldset className="alert-channel">
          <legend className="sr-only">Webhook</legend>
          <label className="row">
            <input type="checkbox" checked={hook} onChange={(e) => setHook(e.target.checked)} />
            <strong>Webhook</strong>
          </label>
          {hook && (
            <div className="stack" style={{ gap: 8 }}>
              <label className="field">
                <span>URL</span>
                <input className="input mono" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://example.com/cognitix-events" type="url" {...invalid(bad.url, "alerts-err-url")} />
              </label>
              <label className="row">
                <input type="checkbox" checked={sign} onChange={(e) => setSign(e.target.checked)} />
                {t("alerts.sign")}
              </label>
            </div>
          )}
        </fieldset>

        <fieldset className="alert-channel">
          <legend className="sr-only">E-mail</legend>
          <label className="row">
            <input type="checkbox" checked={mail} onChange={(e) => setMail(e.target.checked)} />
            <strong>E-mail</strong>
          </label>
          {mail && (
            <div className="grid-2" style={{ gap: 10 }}>
              <label className="field">
                <span>{t("alerts.host")}</span>
                <input className="input mono" value={host} onChange={(e) => setHost(e.target.value)} placeholder="smtp.example.com" {...invalid(bad.host, "alerts-err-email")} />
              </label>
              <div className="grid-2" style={{ gap: 10 }}>
                <label className="field">
                  <span>{t("alerts.port")}</span>
                  <input className="input mono" value={port} onChange={(e) => setPort(e.target.value)} inputMode="numeric" {...invalid(bad.port, "alerts-err-port")} />
                </label>
                <label className="field">
                  <span>{t("alerts.security")}</span>
                  <select
                    className="input"
                    value={security}
                    onChange={(e) => {
                      const v = e.target.value as typeof security;
                      setSecurity(v);
                      setPort(v === "ssl" ? "465" : v === "starttls" ? "587" : "25");
                    }}
                  >
                    <option value="starttls">STARTTLS</option>
                    <option value="ssl">SSL/TLS</option>
                    <option value="none">{t("alerts.noTls")}</option>
                  </select>
                </label>
              </div>
              <label className="field">
                <span>{t("alerts.user")}</span>
                <input className="input mono" value={user} onChange={(e) => setUser(e.target.value)} placeholder="alerts@example.com" autoComplete="off" />
              </label>
              <label className="field">
                <span>{t("alerts.from")}</span>
                <input className="input mono" value={from} onChange={(e) => setFrom(e.target.value)} placeholder="alerts@example.com" {...invalid(bad.from, "alerts-err-email")} />
              </label>
              <label className="field" style={{ gridColumn: "1 / -1" }}>
                <span>{t("alerts.to")}</span>
                <input className="input mono" value={to} onChange={(e) => setTo(e.target.value)} placeholder="guard@example.com, chief@example.com" {...invalid(bad.to, "alerts-err-email")} />
              </label>
            </div>
          )}
        </fieldset>

        <label className="row">
          <input type="checkbox" checked={clips} onChange={(e) => setClips(e.target.checked)} />
          {t("alerts.clips")}
        </label>

        {problems.length > 0 ? (
          <div className="notice warn" role="status">
            {problems.map((m) => (
              <div key={m.id} id={m.id}>
                {m.text}
              </div>
            ))}
          </div>
        ) : (
          <>
            <pre className="code-block" aria-label="alerts.json">{json}</pre>
            <div className="row wrap">
              <button type="button" className="btn sm" onClick={download}>
                <Download size={15} aria-hidden /> {t("alerts.download")}
              </button>
            </div>
            <p className="muted" style={{ margin: 0, fontSize: 14 }}>{t("alerts.secrets")}</p>
            <pre className="code-block">{commands}</pre>
          </>
        )}
      </div>
    </details>
  );
}
