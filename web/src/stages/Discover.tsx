import { ArrowRight, Cpu, Sparkles } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, frameLabel, usd } from "../api";
import { useWs } from "../components/context";
import { JobPanel } from "../components/JobPanel";
import { isActive } from "../hooks";
import { useS } from "../i18n.stages";
import type { Estimate, Frame, LabelTilesMode } from "../types";

export function Discover() {
  const ws = useWs();
  const s = useS();
  const p = ws.project;
  const [frames, setFrames] = useState<Frame[] | null>(null);
  const [est, setEst] = useState<Estimate | null>(null);
  const [limit, setLimit] = useState<string>(p.budget_limit_usd?.toString() ?? "");
  const [error, setError] = useState<string | null>(null);
  const [count, setCount] = useState(16);
  const label = ws.latestJob("label");
  const kf = ws.latestJob("keyframes");
  const pre = ws.latestJob("prelabel");

  const load = useCallback(async () => {
    if (p.video?.status !== "ready") return;
    try {
      const [f, e] = await Promise.all([api.frames(p.id), p.spec ? api.estimate(p.id) : Promise.resolve(null)]);
      setFrames(f.frames);
      setEst(e);
    } catch (err) {
      setError((err as ApiError).message);
    }
  }, [p.id, p.video?.status, p.spec]);

  useEffect(() => {
    void load();
  }, [load, p.counts.frames_proposed, label?.status, label?.progress.done, kf?.status, pre?.status]);

  async function reselect() {
    setError(null);
    try {
      await api.reselectKeyframes(p.id, count);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function saveLimit() {
    const v = limit.trim();
    try {
      const next = v === "" ? await api.patchProject(p.id, { clear_budget: true }) : await api.patchProject(p.id, { budget_limit_usd: Number(v) });
      ws.setProject(next);
      setEst(await api.estimate(p.id));
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function setTiles(mode: LabelTilesMode) {
    setError(null);
    try {
      await api.setLabelTiles(p.id, mode);
      setEst(await api.estimate(p.id));
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function prelabel() {
    setError(null);
    try {
      await api.prelabel(p.id);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  async function start() {
    setError(null);
    try {
      await api.startLabeling(p.id);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  if (p.video?.status !== "ready") {
    return (
      <div className="card empty">
        <h2>{s("discover.needVideo")}</h2>
        <p className="muted">{s("discover.needVideoHint")}</p>
        <button className="btn primary" onClick={() => ws.go("describe")}>
          {s("discover.toDescribe")}
        </button>
      </div>
    );
  }

  const words = (p.spec?.objects ?? []).flatMap((o) => o.prompts ?? [o.name.replace(/_/g, " ")]);
  const overLimit = est && p.budget_limit_usd !== null && est.project_spent_usd + est.estimate_usd > p.budget_limit_usd;
  const overKey = est && est.estimate_usd > est.key_remaining_usd;
  return (
    <div className="stack" style={{ gap: 18 }}>
      <div className="grid-3">
        <section className="card card-pad stack" style={{ gridColumn: "span 2" }}>
          <div className="row">
            <h2 style={{ fontSize: 20 }}>{s("discover.title")}</h2>
            <div className="spacer" />
            <span className="pill">{s("discover.nFrames", { n: frames?.length ?? 0 })}</span>
          </div>
          <p className="muted" style={{ margin: 0 }}>
            {s("discover.intro")}
          </p>
          {p.media_kind !== "images" && p.counts.frames_proposed + p.counts.frames_validated === 0 && (
            <div className="row wrap">
              <label className="row" style={{ gap: 8 }}>
                <span className="muted">{s("discover.howMany")}</span>
                <input className="input mono" style={{ width: 90 }} type="number" min={4} max={120} value={count} onChange={(e) => setCount(Number(e.target.value))} />
              </label>
              <button className="btn sm" onClick={() => void reselect()} disabled={isActive(kf)}>
                {s("discover.reselect")}
              </button>
            </div>
          )}
          {kf && kf.status !== "done" && <JobPanel job={kf} onChanged={() => void ws.refreshJobs()} />}
          {frames && frames.length === 0 && <p className="muted">{s("discover.noFrames")}</p>}
          <div className="frames-grid">
            {frames?.map((f) => (
              <figure key={f.id}>
                <img src={f.url} alt={s("discover.frameAlt", { n: f.frame_no })} loading="lazy" />
                <figcaption>
                  <span className="mono">{frameLabel(f, p.media_kind, p.video?.clips)}</span>
                  <span className={`pill ${f.status === "validated" ? "ok" : f.disputed ? "warn" : ""}`} style={{ fontSize: 11 }}>
                    {f.status === "pending" ? s("discover.pending") : f.status === "validated" ? s("discover.validated") : f.disputed ? s("discover.disputed") : s("discover.proposed")}
                  </span>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
        <section className="card card-pad stack" aria-labelledby="cost-h" style={{ alignContent: "start" }}>
          <h2 id="cost-h" className="section-title">
            {s("discover.before")}
          </h2>
          {!p.spec && <p className="muted">{s("discover.needSpec")}</p>}
          {est && (
            <>
              {p.task !== "classification" && <FreeDetector est={est} running={isActive(pre)} words={words} onRun={() => void prelabel()} />}
              {pre && pre.status !== "done" && <JobPanel job={pre} onChanged={() => void ws.refreshJobs()} />}
              <div className="grid-2" style={{ gap: 10 }}>
                <div className="stat">
                  <b>{est.frames_to_pay}</b>
                  <span>{s("discover.toPay")}</span>
                </div>
                <div className="stat">
                  <b>{usd(est.estimate_usd)}</b>
                  <span>{s("discover.estimate")}</span>
                </div>
              </div>
              {est.frames_check > 0 && (
                <p className="faint" style={{ margin: 0, fontSize: 12 }}>
                  {s("discover.check.note", { n: est.frames_check, max: usd(est.max_usd) })}
                </p>
              )}
              {est.detector_check && (
                <div className={`notice ${est.detector_check.passed ? "ok" : "warn"}`} style={{ fontSize: 13 }}>
                  {s(est.detector_check.passed ? "discover.check.passed" : "discover.check.failed", {
                    exact: est.detector_check.exact,
                    n: est.detector_check.checked,
                  })}
                </div>
              )}
              {est.label_tiles.large_frames > 0 && p.task !== "classification" && (
                <div className="stack" style={{ gap: 6 }}>
                  <label className="field">
                    <span>{s("discover.tiles")}</span>
                    <select
                      className="input"
                      value={est.label_tiles.mode}
                      onChange={(e) => void setTiles(e.target.value as LabelTilesMode)}
                    >
                      <option value="auto">{s("discover.tiles.auto")}</option>
                      <option value="on">{s("discover.tiles.on", { n: est.label_tiles.tiles_per_frame })}</option>
                      <option value="off">{s("discover.tiles.off")}</option>
                    </select>
                  </label>
                  <p className="faint" style={{ margin: 0, fontSize: 12 }}>
                    {s(`discover.tiles.why.${est.label_tiles.reason}`, {
                      n: est.label_tiles.tiles_per_frame,
                      k: est.label_tiles.tiles_per_frame + 1,
                    })}
                  </p>
                </div>
              )}
              <dl className="kv">
                <dt>{s("discover.selected")}</dt>
                <dd className="mono">{est.frames_selected}</dd>
                <dt>{s("discover.cached")}</dt>
                <dd className="mono">{s("discover.free", { n: est.frames_cached })}</dd>
                <dt>{s("discover.perFrame")}</dt>
                <dd className="mono">≈{usd(est.per_frame_usd)}</dd>
                <dt>{s("discover.model")}</dt>
                <dd className="mono">{est.model}</dd>
                <dt>{s("discover.key")}</dt>
                <dd>
                  {s("discover.keySlot", { n: est.key_slot })} <span className="mono">{usd(est.key_remaining_usd)}</span>
                </dd>
                <dt>{s("discover.spent")}</dt>
                <dd className="mono">{usd(est.project_spent_usd)}</dd>
              </dl>
              <label className="field">
                <span>{s("discover.limit")}</span>
                <div className="row">
                  <input className="input mono" inputMode="decimal" value={limit} onChange={(e) => setLimit(e.target.value)} placeholder={s("discover.limitPh")} />
                  <button className="btn sm" onClick={() => void saveLimit()}>
                    {s("discover.set")}
                  </button>
                </div>
              </label>
              {overLimit && <div className="notice warn">{s("discover.overLimit")}</div>}
              {overKey && <div className="notice error">{s("discover.overKey", { n: est.key_slot })}</div>}
              <button
                className="btn primary lg"
                disabled={isActive(label) || (est.frames_selected === 0 && est.frames_check === 0)}
                onClick={() => void start()}
              >
                <Sparkles size={18} aria-hidden />
                {est.frames_selected === 0 && est.frames_check > 0
                  ? s("discover.check.run", { n: est.frames_check })
                  : est.frames_selected === 0
                  ? s("discover.allDone")
                  : est.frames_to_pay === 0
                    ? s("discover.fromCache")
                    : s("discover.labelN", { n: est.frames_selected + est.frames_check })}
              </button>
              <p className="faint" style={{ margin: 0, fontSize: 12 }}>
                {s("discover.cacheNote")}
              </p>
            </>
          )}
        </section>
      </div>
      {error && <div className="notice error">{error}</div>}
      {label && label.status !== "done" && (
        <JobPanel
          job={label}
          onChanged={() => void ws.refreshJobs()}
          onRaiseLimit={() => document.querySelector<HTMLInputElement>("input[inputmode=decimal]")?.focus()}
        />
      )}
      {p.counts.frames_proposed + p.counts.frames_validated > 0 && (
        <div className="row">
          <span className="muted">
            {s("discover.ready", { objects: p.counts.objects_proposed, disputed: p.counts.frames_disputed_open })}
          </span>
          <div className="spacer" />
          <button className="btn primary lg" onClick={() => ws.go("validate")}>
            {s("discover.toValidate")} <ArrowRight size={18} aria-hidden />
          </button>
        </div>
      )}
    </div>
  );
}

function FreeDetector({ est, running, words, onRun }: { est: Estimate; running: boolean; words: string[]; onRun: () => void }) {
  const s = useS();
  const pl = est.prelabel;
  if (pl.frames_todo === 0 && pl.detector_boxes === 0 && est.frames_selected === 0) return null;
  if (!pl.available) {
    return <p className="faint" style={{ margin: 0, fontSize: 13 }}>{s("discover.free.missing")}</p>;
  }
  return (
    <div className="card card-pad stack free-detector" style={{ gap: 8 }}>
      <div className="row" style={{ gap: 8 }}>
        <Cpu size={16} color="var(--accent)" aria-hidden />
        <b style={{ fontSize: 14 }}>{s("discover.free.title")}</b>
        <span className="pill mono" style={{ fontSize: 11 }}>
          {pl.model.replace(".pt", "")}
        </span>
      </div>
      {pl.frames_todo > 0 ? (
        <>
          <p className="muted" style={{ margin: 0, fontSize: 13 }}>
            {s("discover.free.intro")}
          </p>
          <p className="faint" style={{ margin: 0, fontSize: 12 }}>
            {s("discover.free.words", { words: words.join(", ") })}
          </p>
          <button className="btn sm" disabled={running} onClick={onRun} style={{ justifySelf: "start" }}>
            <Cpu size={15} aria-hidden /> {s("discover.free.run", { n: pl.frames_todo })}
          </button>
        </>
      ) : (
        <p className="muted" style={{ margin: 0, fontSize: 13 }}>
          {pl.detector_boxes > 0 ? s("discover.free.done", { boxes: pl.detector_boxes }) : s("discover.free.none")}
        </p>
      )}
    </div>
  );
}
