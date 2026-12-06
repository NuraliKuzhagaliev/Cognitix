import { ArrowRight, Bot, Loader2, Plus, RefreshCw, Trash2, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ApiError, api, usd } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { ZoneEditor } from "../components/ZoneRule";
import { useS } from "../i18n.stages";
import type { Frame, Spec } from "../types";

const planning = new Set<string>();

export function Describe() {
  const ws = useWs();
  const s = useS();
  const p = ws.project;
  const [prompt, setPrompt] = useState(p.prompt);
  const [spec, setSpec] = useState<Spec | null>(p.spec);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [firstFrame, setFirstFrame] = useState<Frame | null>(null);
  const file = useRef<HTMLInputElement>(null);

  useEffect(() => setSpec(p.spec), [p.spec]);

  async function plan() {
    if (planning.has(p.id)) return;
    planning.add(p.id);
    setBusy(true);
    setError(null);
    try {
      if (prompt.trim() !== p.prompt) await api.patchProject(p.id, { prompt: prompt.trim() });
      const r = await api.plan(p.id);
      ws.setProject(r.project);
      ws.toast(s("describe.specReady", { cost: usd(r.cost_usd) }));
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      planning.delete(p.id);
      setBusy(false);
    }
  }

  useEffect(() => {
    if (!p.spec && p.prompt.trim()) void plan();
    // run once per project open
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const videoReady = p.video?.status === "ready";
  useEffect(() => {
    if (!videoReady) return;
    api.frames(p.id).then((r) => setFirstFrame(r.frames[0] ?? null)).catch(() => setFirstFrame(null));
  }, [p.id, videoReady, p.counts.frames]);

  async function saveSpec() {
    if (!spec) return;
    try {
      ws.setProject(await api.putSpec(p.id, spec));
      ws.toast(s("describe.specSaved"));
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function upload(f: File | undefined) {
    if (!f) return;
    try {
      await api.uploadVideo(p.id, f);
      await ws.refreshJobs();
      await ws.reload();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const ingest = ws.latestJob("ingest");
  const specDirty = JSON.stringify(spec) !== JSON.stringify(p.spec);
  const needsZone = p.spec?.event?.type === "zone_entry";

  return (
    <div className="stack" style={{ gap: 18, maxWidth: 1100 }}>
      <div className="grid-2">
        <section className="card card-pad stack">
          <h2 className="section-title">{s("describe.task")}</h2>
          <textarea className="textarea" value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={4} aria-label={s("describe.taskAria")} />
          <div className="row">
            <button className="btn sm" onClick={() => void plan()} disabled={busy || !prompt.trim()}>
              {busy ? <Loader2 size={15} className="spin" aria-hidden /> : <RefreshCw size={15} aria-hidden />}
              {p.spec ? s("describe.rebuild") : s("describe.build")}
            </button>
          </div>
        </section>
        <section className="card card-pad stack">
          <h2 className="section-title">{s("describe.video")}</h2>
          {!p.video && (
            <div className="stack">
              <p className="muted" style={{ margin: 0 }}>
                {s("describe.noVideo")}
              </p>
              <div className="row wrap">
                <button className="btn primary" onClick={() => file.current?.click()}>
                  <Upload size={16} aria-hidden /> {s("describe.upload")}
                </button>
                <button className="btn" onClick={() => void api.demoVideo(p.id).then(() => ws.refreshJobs()).then(() => ws.reload())}>
                  {s("describe.demo")}
                </button>
              </div>
            </div>
          )}
          {p.video?.status === "error" && (
            <div className="notice error stack">
              <b>{s("describe.badVideo")}</b>
              <span>{p.video.error}</span>
              <span className="muted">{s("describe.badVideoHint")}</span>
              <div>
                <button className="btn sm" onClick={() => file.current?.click()}>
                  {s("describe.uploadOther")}
                </button>
              </div>
            </div>
          )}
          {p.video && p.video.status !== "error" && (
            <dl className="kv" style={{ gridTemplateColumns: "auto 1fr" }}>
              <dt>{s("describe.file")}</dt>
              <dd>
                {p.video.filename} {p.is_demo && <span className="pill demo-badge">{s("describe.demoBadge")}</span>}
              </dd>
              {p.video.info && (
                <>
                  <dt>{s("describe.duration")}</dt>
                  <dd className="mono">{s("describe.durationVal", { n: p.video.info.duration_s.toFixed(1) })}</dd>
                  <dt>{s("describe.frameSize")}</dt>
                  <dd className="mono">
                    {p.video.info.width}×{p.video.info.height}, {p.video.info.fps.toFixed(0)} {s("describe.fps")}
                  </dd>
                  <dt>{s("describe.keyframes")}</dt>
                  <dd className="mono">{p.counts.frames}</dd>
                </>
              )}
            </dl>
          )}
          {videoReady && <VideoMeta />}
          {ingest && ingest.status !== "done" && <JobPanel job={ingest} onChanged={() => void ws.refreshJobs()} />}
          <input ref={file} type="file" accept="video/*,.mkv,.avi" hidden onChange={(e) => void upload(e.target.files?.[0])} />
        </section>
      </div>

      {error && <div className="notice error">{error}</div>}

      {busy && !p.spec && (
        <section className="card card-pad row">
          <Loader2 className="spin" aria-hidden />
          <div>
            <b>{s("describe.planning")}</b>
            <div className="muted">{s("describe.planningHint")}</div>
          </div>
        </section>
      )}

      {spec && (
        <section className="card card-pad stack" aria-labelledby="spec-h">
          <div className="row">
            <Bot size={18} color="var(--accent)" aria-hidden />
            <h2 id="spec-h" style={{ fontSize: 20 }}>
              {s("describe.understood")}
            </h2>
            <div className="spacer" />
            <span className="faint mono" style={{ fontSize: 12 }}>
              {s("describe.specVersion", { n: p.spec_version })}
            </span>
          </div>
          <div className="grid-2">
            <div className="stack">
              <div className="section-title">{s("describe.what")}</div>
              {spec.objects.map((o, i) => (
                <div key={i} className="card card-pad stack" style={{ background: "var(--bg)", gap: 8 }}>
                  <div className="row">
                    <input
                      className="input"
                      value={o.label_ru}
                      aria-label={s("describe.objName")}
                      onChange={(e) => setSpec({ ...spec, objects: spec.objects.map((x, j) => (j === i ? { ...x, label_ru: e.target.value } : x)) })}
                    />
                    <span className="pill mono">{o.name}</span>
                    {spec.objects.length > 1 && (
                      <button className="btn ghost sm" aria-label={s("describe.objDelete")} onClick={() => setSpec({ ...spec, objects: spec.objects.filter((_, j) => j !== i) })}>
                        <Trash2 size={15} />
                      </button>
                    )}
                  </div>
                  <textarea
                    className="textarea"
                    rows={2}
                    value={o.description}
                    aria-label={s("describe.objDesc")}
                    onChange={(e) => setSpec({ ...spec, objects: spec.objects.map((x, j) => (j === i ? { ...x, description: e.target.value } : x)) })}
                  />
                  <label className="field" style={{ gap: 4 }}>
                    <span className="faint" style={{ fontSize: 12 }}>{s("describe.words")}</span>
                    <input
                      className="input mono"
                      style={{ fontSize: 13 }}
                      value={(o.prompts ?? [o.name.replace(/_/g, " ")]).join(", ")}
                      aria-label={s("describe.words")}
                      onChange={(e) =>
                        setSpec({
                          ...spec,
                          objects: spec.objects.map((x, j) =>
                            j === i ? { ...x, prompts: e.target.value.split(",").map((w) => w.trimStart()) } : x,
                          ),
                        })
                      }
                    />
                  </label>
                </div>
              ))}
              <button
                className="btn sm ghost"
                style={{ justifySelf: "start" }}
                onClick={() => setSpec({ ...spec, objects: [...spec.objects, { name: "object", label_ru: s("describe.newObj"), description: "" }] })}
              >
                <Plus size={15} aria-hidden /> {s("describe.addObj")}
              </button>
            </div>
            <div className="stack">
              <div className="section-title">{s("describe.when")}</div>
              {spec.event && spec.event.type !== "none" ? (
                <>
                  <p style={{ margin: 0 }}>{spec.event.interpretation}</p>
                  <div>
                    <div className="muted" style={{ fontSize: 13, fontWeight: 700 }}>
                      {s("describe.ignore")}
                    </div>
                    <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>
                      {spec.event.ignore.map((x, i) => (
                        <li key={i}>{x}</li>
                      ))}
                    </ul>
                  </div>
                  <div className="muted" style={{ fontSize: 13 }}>
                    {s("describe.ruleHint")}
                  </div>
                </>
              ) : (
                <p className="muted">{s("describe.noEvent")}</p>
              )}
              <div className="section-title" style={{ marginTop: 8 }}>
                {s("describe.result")}
              </div>
              <p style={{ margin: 0 }}>{spec.expected_output}</p>
              {spec.assumptions.length > 0 && (
                <details>
                  <summary className="muted">{s("describe.assumptions", { n: spec.assumptions.length })}</summary>
                  <ul style={{ paddingLeft: 18 }}>
                    {spec.assumptions.map((x, i) => (
                      <li key={i}>{x}</li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          </div>
          {specDirty && (
            <div className="row">
              <span className="muted">{s("describe.unsaved")}</span>
              <div className="spacer" />
              <button className="btn sm" onClick={() => setSpec(p.spec)}>
                {s("describe.cancel")}
              </button>
              <button className="btn sm primary" onClick={() => void saveSpec()}>
                {s("describe.saveSpec")}
              </button>
            </div>
          )}
        </section>
      )}

      {needsZone && (
        <section className="card card-pad stack" aria-labelledby="q-h">
          <div className="row">
            <Bot size={18} color="var(--accent)" aria-hidden />
            <h2 id="q-h" style={{ fontSize: 18 }}>
              {p.spec?.question?.text ?? s("describe.zoneQ")}
            </h2>
            {p.zone && <span className="pill ok">{s("describe.zoneSet")}</span>}
          </div>
          {firstFrame ? (
            <ZoneEditor frame={firstFrame} onSaved={() => ws.toast(s("describe.zoneSaved"))} />
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              {s("describe.zoneLater")}
            </p>
          )}
        </section>
      )}

      {p.spec && videoReady && (
        <div className="row">
          <div className="spacer" />
          <button className="btn primary lg" onClick={() => ws.go("discover")}>
            {s("describe.next")} <ArrowRight size={18} aria-hidden />
          </button>
        </div>
      )}
    </div>
  );
}

/** Source attribution and cut points of a video glued from several clips. */
function VideoMeta() {
  const ws = useWs();
  const s = useS();
  const p = ws.project;
  const [cuts, setCuts] = useState(p.cuts.join(", "));
  const [source, setSource] = useState(p.video?.source ?? "");
  const [error, setError] = useState<string | null>(null);

  async function save() {
    setError(null);
    const parsed = cuts
      .split(/[,;\s]+/)
      .filter(Boolean)
      .map((v) => Number(v.replace(",", ".")));
    if (parsed.some((v) => Number.isNaN(v))) {
      setError(s("describe.cutsError"));
      return;
    }
    try {
      await api.putCuts(p.id, parsed);
      ws.setProject(await api.putSource(p.id, source));
      ws.toast(s("describe.metaSaved"));
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const dirty = cuts !== p.cuts.join(", ") || source !== (p.video?.source ?? "");
  return (
    <div className="stack" style={{ gap: 8 }}>
      <label className="field">
        <span>{s("describe.cuts")}</span>
        <input className="input mono" value={cuts} onChange={(e) => setCuts(e.target.value)} placeholder={s("describe.cutsPh")} />
      </label>
      <label className="field">
        <span>{s("describe.source")}</span>
        <input className="input" value={source} onChange={(e) => setSource(e.target.value)} placeholder={s("describe.sourcePh")} />
      </label>
      {dirty && (
        <div>
          <button className="btn sm" onClick={() => void save()}>
            {s("describe.save")}
          </button>
        </div>
      )}
      {error && <div className="notice error">{error}</div>}
    </div>
  );
}
