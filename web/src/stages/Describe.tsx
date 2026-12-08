import { ArrowRight, Bot, Images, Loader2, Plus, RefreshCw, Trash2, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ApiError, MAX_CLIPS, MAX_LOOSE_PHOTOS, api, isVideoFile, photosInfo, timecode, usd, videoInfo } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { ZoneEditor } from "../components/ZoneRule";
import { useS } from "../i18n.stages";
import type { Frame, Spec, Task } from "../types";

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
  const photos = useRef<HTMLInputElement>(null);
  const more = useRef<HTMLInputElement>(null);
  const [reviewed, setReviewed] = useState(true);
  const isPhotos = p.media_kind === "images";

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

  /** append: the clips are joined to the project's current video instead of replacing it. */
  async function upload(list: FileList | null, append = false) {
    const all = Array.from(list ?? []);
    if (!all.length) return;
    setError(null);
    try {
      const videos = all.filter(isVideoFile);
      if (videos.length + (append ? (p.video?.clips?.length ?? 1) : 0) > MAX_CLIPS) {
        setError(s("describe.tooManyVideos", { n: MAX_CLIPS }));
        return;
      }
      if (!videos.length && all.length > MAX_LOOSE_PHOTOS) {
        setError(s("describe.tooMany"));
        return;
      }
      if (append) await api.uploadVideos(p.id, videos, true);
      else if (videos.length === 1) await api.uploadVideo(p.id, videos[0]);
      else if (videos.length) await api.uploadVideos(p.id, videos, false);
      else await api.uploadPhotos(p.id, all, reviewed);
      await ws.refreshJobs();
      await ws.reload();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const ingest = ws.latestJob(isPhotos ? "photos" : "ingest");
  const specDirty = JSON.stringify(spec) !== JSON.stringify(p.spec);
  const classify = spec?.task === "classification";
  // Detection: a zone for the entry rule (video). Classification and segmentation: the planner asks for a zone when
  // only part of the frame matters (the classified area, the area the spill is measured in).
  const needsZone =
    p.spec?.task === "classification" || p.spec?.task === "segmentation"
      ? p.spec.question?.answer_by_action === "draw_zone"
      : !isPhotos && p.spec?.event?.type === "zone_entry";
  const vInfo = videoInfo(p.video);
  const clips = p.video?.clips ?? [];
  const pInfo = photosInfo(p.video);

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
          <h2 className="section-title">{s("describe.media")}</h2>
          {!p.video && (
            <div className="stack">
              <p className="muted" style={{ margin: 0 }}>
                {s("describe.noMedia")}
              </p>
              <div className="row wrap">
                <button className="btn primary" onClick={() => file.current?.click()}>
                  <Upload size={16} aria-hidden /> {s("describe.upload")}
                </button>
                <button className="btn" onClick={() => photos.current?.click()}>
                  <Images size={16} aria-hidden /> {s("describe.uploadPhotos")}
                </button>
                <button className="btn" onClick={() => void api.demoVideo(p.id).then(() => ws.refreshJobs()).then(() => ws.reload())}>
                  {s("describe.demo")}
                </button>
              </div>
            </div>
          )}
          {p.video?.status === "error" && (
            <div className="notice error stack">
              <b>{isPhotos ? s("describe.badPhotos") : s("describe.badVideo")}</b>
              <span>{p.video.error}</span>
              {!isPhotos && <span className="muted">{s("describe.badVideoHint")}</span>}
              <div className="row wrap">
                <button className="btn sm" onClick={() => file.current?.click()}>
                  {s("describe.uploadOther")}
                </button>
                <button className="btn sm" onClick={() => photos.current?.click()}>
                  {s("describe.uploadPhotos")}
                </button>
              </div>
            </div>
          )}
          {(!p.video || p.video.status === "error") && (
            <label className="row" style={{ gap: 8, alignItems: "flex-start", fontSize: 14 }}>
              <input type="checkbox" checked={reviewed} onChange={(e) => setReviewed(e.target.checked)} style={{ marginTop: 3 }} />
              <span>
                {s("describe.reviewed")}
                <span className="faint" style={{ display: "block", fontSize: 13 }}>
                  {s("describe.reviewedHint")}
                </span>
              </span>
            </label>
          )}
          {p.video && p.video.status !== "error" && (
            <dl className="kv" style={{ gridTemplateColumns: "auto 1fr" }}>
              <dt>{s("describe.file")}</dt>
              <dd>
                {p.video.filename} {p.is_demo && <span className="pill demo-badge">{s("describe.demoBadge")}</span>}
              </dd>
              {vInfo && (
                <>
                  <dt>{s("describe.duration")}</dt>
                  <dd className="mono">{s("describe.durationVal", { n: vInfo.duration_s.toFixed(1) })}</dd>
                  <dt>{s("describe.frameSize")}</dt>
                  <dd className="mono">
                    {vInfo.width}×{vInfo.height}, {vInfo.fps.toFixed(0)} {s("describe.fps")}
                  </dd>
                  <dt>{s("describe.keyframes")}</dt>
                  <dd className="mono">{p.counts.frames}</dd>
                  {clips.length > 1 && (
                    <>
                      <dt>{s("describe.clips")}</dt>
                      <dd>
                        <ul className="clip-list">
                          {clips.map((c) => (
                            <li key={c.start_frame}>
                              <span className="clip-name" title={c.name}>
                                {c.name}
                              </span>
                              <span className="mono faint">
                                {timecode(c.start_s)} · {s("describe.durationVal", { n: c.duration_s.toFixed(1) })}
                              </span>
                            </li>
                          ))}
                        </ul>
                      </dd>
                    </>
                  )}
                </>
              )}
              {pInfo && (
                <>
                  <dt>{s("describe.images")}</dt>
                  <dd className="mono">{pInfo.images}</dd>
                  <dt>{s("describe.labelFormat")}</dt>
                  <dd>
                    {pInfo.label_format
                      ? s("describe.importedBoxes", { n: pInfo.imported_boxes, fmt: pInfo.label_format.toUpperCase() })
                      : s("describe.noLabels")}
                  </dd>
                </>
              )}
            </dl>
          )}
          {videoReady && !isPhotos && !(ingest && ingest.status !== "done") && (
            <div className="stack" style={{ gap: 4 }}>
              <div className="row wrap">
                <button className="btn sm" onClick={() => more.current?.click()}>
                  <Plus size={15} aria-hidden /> {s("describe.addVideos")}
                </button>
              </div>
              <span className="faint" style={{ fontSize: 13 }}>
                {s("describe.addVideosHint")}
              </span>
            </div>
          )}
          {videoReady && !isPhotos && <VideoMeta />}
          {ingest && ingest.status !== "done" && <JobPanel job={ingest} onChanged={() => void ws.refreshJobs()} />}
          <input ref={file} type="file" accept="video/*,.mkv,.avi" multiple hidden onChange={(e) => void upload(e.target.files)} />
          <input
            ref={more}
            type="file"
            accept="video/*,.mkv,.avi"
            multiple
            hidden
            onChange={(e) => {
              void upload(e.target.files, true);
              e.target.value = "";
            }}
          />
          <input
            ref={photos}
            type="file"
            accept="image/jpeg,image/png,image/webp,image/bmp,.zip"
            multiple
            hidden
            onChange={(e) => void upload(e.target.files)}
          />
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
          <label className="row wrap" style={{ gap: 8 }}>
            <span className="muted">{s("describe.taskType")}</span>
            <select
              className="select"
              style={{ width: "auto", maxWidth: "100%" }}
              value={spec.task ?? "detection"}
              onChange={(e) => setSpec({ ...spec, task: e.target.value as Task })}
            >
              <option value="detection">{s("describe.taskDetection")}</option>
              <option value="classification">{s("describe.taskClassification")}</option>
              <option value="segmentation">{s("describe.taskSegmentation")}</option>
            </select>
          </label>
          <div className="grid-2">
            <div className="stack">
              <div className="section-title">{classify ? s("describe.classes") : s("describe.what")}</div>
              {classify && (
                <p className="faint" style={{ margin: 0, fontSize: 13 }}>
                  {s("describe.classesHint")}
                </p>
              )}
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
                  {!classify && (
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
                  )}
                </div>
              ))}
              <button
                className="btn sm ghost"
                style={{ justifySelf: "start" }}
                onClick={() => setSpec({ ...spec, objects: [...spec.objects, { name: "object", label_ru: s("describe.newObj"), description: "" }] })}
              >
                <Plus size={15} aria-hidden /> {classify ? s("describe.addClass") : s("describe.addObj")}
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
                <p className="muted">{classify ? s("describe.noEventCls") : s("describe.noEvent")}</p>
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
          <button
            className="btn primary lg"
            onClick={() => ws.go(isPhotos && pInfo?.labels_reviewed ? "validate" : "discover")}
          >
            {isPhotos && pInfo?.labels_reviewed ? s("describe.nextPhotos") : s("describe.next")} <ArrowRight size={18} aria-hidden />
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
