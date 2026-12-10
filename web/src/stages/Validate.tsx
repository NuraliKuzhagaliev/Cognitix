import { Brush, Check, ChevronLeft, ChevronRight, Database, Download, Pencil, Plus, ScanSearch, Shapes, SquareDashedMousePointer, Undo2, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, api, frameLabel, timecode, videoInfo } from "../api";
import { useWs } from "../components/context";
import { FrameCanvas, STATE_STYLE, stateWord } from "../components/FrameCanvas";
import { JobPanel } from "../components/JobPanel";
import { MaskEditor } from "../components/MaskEditor";
import { isActive } from "../hooks";
import { useLang, useT } from "../i18n";
import { type StageKey, type StageT, useS } from "../i18n.stages";
import type { Box, Dataset, Finding, Frame, LabelObject, Revision } from "../types";

const ACTION_TEXT: Record<string, StageKey> = {
  accept: "validate.act.accept",
  correct: "validate.act.correct",
  reject: "validate.act.reject",
  add: "validate.act.add",
  mark_reviewed: "validate.act.mark_reviewed",
  mask: "validate.act.mask",
  remask: "validate.act.remask",
};

function describeRevision(r: Revision, labels: Record<string, string>, s: StageT): string {
  const obj = (r.after ?? r.before) as Partial<LabelObject> | null;
  const who = obj?.cls ? labels[obj.cls] ?? obj.cls : s("validate.frame");
  const key = ACTION_TEXT[r.action];
  return `${who}: ${key ? s(key) : r.action}`;
}

export function Validate() {
  const ws = useWs();
  const p = ws.project;
  const [frames, setFrames] = useState<Frame[]>([]);
  const [queue, setQueue] = useState<string[]>([]);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [mode, setMode] = useState<"select" | "draw">("select");
  const [error, setError] = useState<string | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState(false);
  const [maskBusy, setMaskBusy] = useState(false);
  // The object whose mask is open in the editor, as it was when opened (a reload must not resize the canvas).
  const [editing, setEditing] = useState<{ id: string; box: Box; mask: number[][] | null; updatedAt: number; frameId: string } | null>(null);
  const classes = p.spec?.objects ?? [];
  const classify = p.task === "classification";
  const [showMasks, setShowMasks] = useState(true);
  const masksJob = ws.latestJob("masks");
  const [drawCls, setDrawCls] = useState(classes[0]?.name ?? "");
  const labels = useMemo(() => Object.fromEntries(classes.map((c) => [c.name, c.label_ru])), [classes]);
  const duration = videoInfo(p.video)?.duration_s ?? Math.max(1, ...frames.map((f) => f.t));
  const timelineFrames = frames.filter((f) => !f.origin); // device frames have no place on the video's timeline
  const currentId = ws.selection.frameId ?? ws.routeFrame;
  const t = useT();
  const s = useS();
  const lang = useLang();
  const [findings, setFindings] = useState<Finding[]>([]);
  const [auditorOnly, setAuditorOnly] = useState(false);
  const [findingBusy, setFindingBusy] = useState<string | null>(null);

  const loadFindings = useCallback(async () => {
    try {
      setFindings(await api.findings(p.id));
    } catch (e) {
      // 404 = agents API not deployed yet: Validate works without findings.
      if ((e as ApiError).status !== 404) setError((e as ApiError).message);
    }
  }, [p.id]);

  useEffect(() => {
    void loadFindings();
    const id = window.setInterval(() => void loadFindings(), 10000);
    return () => window.clearInterval(id);
  }, [loadFindings]);

  const openFindings = findings.filter((f) => f.status === "open");
  const flaggedIds = new Set(openFindings.map((f) => f.frame_id));
  const frameFindings = openFindings.filter((f) => f.frame_id === currentId);
  useEffect(() => {
    if (openFindings.length === 0) setAuditorOnly(false);
  }, [openFindings.length]);

  const loadList = useCallback(async () => {
    const r = await api.frames(p.id);
    setFrames(r.frames);
    setQueue(r.queue);
    return r;
  }, [p.id]);

  useEffect(() => {
    loadList()
      .then((r) => {
        if (!currentId) {
          const first = r.queue[0] ?? r.frames[0]?.id ?? null;
          if (first) ws.select({ frameId: first });
        }
      })
      .catch((e: ApiError) => setError(e.message));
    api.datasets(p.id).then(setDatasets).catch(() => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.id]);

  useEffect(() => {
    if (!currentId) return;
    api
      .frame(p.id, currentId)
      .then((f) => {
        setFrame(f);
        const firstOpen = f.objects?.find((o) => o.state === "proposed");
        setSelected(firstOpen?.id ?? f.objects?.[0]?.id ?? null);
      })
      .catch((e: ApiError) => setError(e.message));
  }, [p.id, currentId]);

  useEffect(() => {
    ws.select({ objectId: selected });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected]);

  const visibleFrames = auditorOnly
    ? frames.filter((f) => flaggedIds.has(f.id))
    : ws.disputedOnly
      ? frames.filter((f) => f.disputed)
      : frames;

  function goFrame(fid: string | null | undefined) {
    if (!fid || editing) return; // the mask editor is open: save or cancel first
    setMode("select");
    ws.go("validate", fid);
  }

  const nextInQueue = useCallback(() => {
    if (auditorOnly) {
      const flagged = frames.filter((f) => flaggedIds.has(f.id)).map((f) => f.id);
      const i = flagged.indexOf(currentId ?? "");
      const rest = [...flagged.slice(i + 1), ...flagged.slice(0, Math.max(0, i))];
      return rest.find((id) => id !== currentId) ?? null;
    }
    const open = queue.filter((id) => id !== currentId);
    const pool = ws.disputedOnly ? open.filter((id) => frames.find((f) => f.id === id)?.disputed) : open;
    return pool[0] ?? null;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queue, currentId, frames, ws.disputedOnly, auditorOnly, findings]);

  function step(delta: number) {
    const idx = visibleFrames.findIndex((f) => f.id === currentId);
    const next = visibleFrames[Math.min(visibleFrames.length - 1, Math.max(0, idx + delta))];
    goFrame(next?.id);
  }

  /** Runs one label change; resolves true when it was saved. */
  async function mutate(fn: () => Promise<{ frame: Frame; counts: typeof p.counts; object?: LabelObject | null }>, keepSelection = false): Promise<boolean> {
    if (pending) return false;
    setPending(true);
    setError(null);
    try {
      const r = await fn();
      setFrame(r.frame);
      ws.setProject({ ...p, counts: r.counts });
      if (!keepSelection) {
        const nextOpen = r.frame.objects?.find((o) => o.state === "proposed");
        setSelected(nextOpen?.id ?? r.object?.id ?? selected);
      }
      const l = await loadList();
      void l;
      return true;
    } catch (e) {
      setError((e as ApiError).message);
      return false;
    } finally {
      setPending(false);
    }
  }

  const obj = frame?.objects?.find((o) => o.id === selected) ?? null;
  const accept = () => obj && obj.state !== "accepted" && void mutate(() => api.objectAction(p.id, obj.id, "accept"));
  const reject = () => obj && obj.state !== "rejected" && void mutate(() => api.objectAction(p.id, obj.id, "reject"));
  const undo = () => void mutate(() => api.undo(p.id), true);
  const commitBox = (id: string, box: Box) => void mutate(() => api.objectAction(p.id, id, "correct", { box }), true);
  const addBox = (box: Box) => {
    if (!frame || !drawCls) return;
    setMode("select");
    void mutate(() => api.addObject(p.id, frame.id, drawCls, box));
  };
  const markReviewed = () => frame && void mutate(() => api.markReviewed(p.id, frame.id), true);
  // Masks from boxes: the local segmenter runs on the CPU, a few seconds per frame.
  const makeMasks = (objectIds?: string[], redo = false) => {
    if (!frame || pending) return;
    let made: { masks: number; model_ms: number } | null = null;
    setMaskBusy(true);
    void mutate(async () => {
      const r = await api.frameMasks(p.id, frame.id, { object_ids: objectIds, redo });
      made = r;
      return r;
    }, true).then((saved) => {
      setMaskBusy(false);
      if (!saved || !made) return;
      if (made.masks > 0) ws.toast(s("validate.maskDone", { n: made.masks, s: (made.model_ms / 1000).toFixed(1) }));
      else ws.toast(s(redo ? "validate.maskKept" : "validate.maskNone"));
    });
  };
  function openEditor(o: LabelObject) {
    if (!frame || pending) return;
    setMode("select");
    setEditing({ id: o.id, box: o.box, mask: o.mask, updatedAt: o.updated_at, frameId: frame.id });
  }
  const saveMask = (png: string) => {
    if (!editing) return;
    let saved: LabelObject | null | undefined;
    void mutate(async () => {
      const r = await api.saveMask(p.id, editing.id, editing.box, png, editing.updatedAt);
      saved = r.object;
      return r;
    }, true).then((ok) => {
      if (!ok) return;
      setEditing(null);
      ws.toast(s(saved?.mask ? "validate.maskSaved" : "validate.maskRemoved"));
    });
  };
  // Another frame (browser back, a link) or the object gone (undo in another tab): the editor closes.
  useEffect(() => {
    if (editing && (editing.frameId !== currentId || (frame && !frame.objects?.some((o) => o.id === editing.id && o.state !== "rejected"))))
      setEditing(null);
  }, [editing, currentId, frame]);
  async function startProjectMasks() {
    setError(null);
    try {
      await api.startMasks(p.id);
      await ws.refreshJobs();
    } catch (e) {
      setError((e as ApiError).message);
    }
  }
  useEffect(() => {
    if (masksJob?.status === "done") void loadList().then(() => (currentId ? api.frame(p.id, currentId).then(setFrame) : undefined));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [masksJob?.status]);
  // Classification: one label per frame; the first decision on an open frame moves on to the next open one.
  const frameLabelObj = frame?.objects?.find((o) => o.state !== "rejected") ?? null;
  const setClass = (cls: string) => {
    if (!frame || pending) return;
    const advance = frame.status !== "validated" ? nextInQueue() : null;
    void mutate(() => api.setFrameClass(p.id, frame.id, cls), true).then((saved) => saved && goFrame(advance));
  };
  const openCount = frame?.objects?.filter((o) => o.state === "proposed").length ?? 0;

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const t = e.target as HTMLElement;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)) return;
      if (editing) return; // the mask editor has its own keys
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && k === "z") {
        e.preventDefault();
        undo();
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return; // leave browser shortcuts (Ctrl+R, Ctrl+A) alone
      if (pending) return; // one request at a time
      if (k === "n" || k === "j") goFrame(nextInQueue());
      else if (k === "arrowright") step(1);
      else if (k === "arrowleft" || k === "k") step(-1);
      else if (classify && /^[1-9]$/.test(k)) {
        const c = classes[Number(k) - 1];
        if (c) setClass(c.name);
      } else if (classify && k === "a") {
        if (frameLabelObj) setClass(frameLabelObj.cls);
      } else if (classify && (k === "b" || k === "r" || k === "m" || k === "e" || k === "delete" || k === "tab" || k === "enter")) return; // a class, not boxes, decides the frame
      else if (k === "a") accept();
      else if (k === "m" && obj && obj.state !== "rejected") makeMasks([obj.id], !!obj.mask);
      else if (k === "e" && obj && obj.state !== "rejected") openEditor(obj);
      else if (k === "r" || k === "delete") reject();
      else if (k === "b") setMode((m) => (m === "draw" ? "select" : "draw"));
      else if (k === "escape") setMode("select");
      else if (k === "enter" && openCount === 0 && frame?.status !== "validated") markReviewed();
      else if (k === "tab" && frame?.objects?.length) {
        e.preventDefault();
        const list = frame.objects;
        const i = list.findIndex((o) => o.id === selected);
        setSelected(list[(i + (e.shiftKey ? list.length - 1 : 1)) % list.length].id);
      } else return;
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  async function resolveFinding(f: Finding, action: "apply" | "dismiss") {
    setFindingBusy(f.id);
    setError(null);
    try {
      const updated = await api.resolveFinding(f.id, action);
      setFindings((prev) => prev.map((x) => (x.id === updated.id ? updated : x)));
      if (action === "apply") {
        const fr = await api.frame(p.id, f.frame_id);
        if (fr.id === currentId) setFrame(fr);
        await Promise.all([loadList(), ws.reload()]);
      }
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setFindingBusy(null);
    }
  }

  async function buildDataset() {
    setBusy(true);
    setError(null);
    try {
      const d = await api.createDataset(p.id);
      setDatasets([d, ...datasets]);
      ws.toast(s(classify ? "validate.datasetBuiltCls" : "validate.datasetBuilt", { v: d.version, n: (classify ? d.stats.images : d.stats.boxes) ?? 0 }));
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setBusy(false);
    }
  }

  if (frames.length === 0 && !error) {
    return (
      <div className="card empty">
        <h2>{s("validate.noFrames")}</h2>
        <p className="muted">{s("validate.noFramesHint")}</p>
        <button className="btn primary" onClick={() => ws.go("discover")}>
          {s("validate.toKeyframes")}
        </button>
      </div>
    );
  }

  const openFrames = queue.length;
  const disputedOpen = p.counts.frames_disputed_open;
  return (
    <div className="validate">
      <div style={{ minWidth: 0 }}>
        <div className="row wrap" style={{ marginBottom: 10 }}>
          <button className="btn sm" onClick={() => step(-1)} disabled={!!editing} aria-label={s("validate.prev")} title={s("validate.prevTitle")}>
            <ChevronLeft size={16} />
          </button>
          <button className="btn sm" onClick={() => step(1)} disabled={!!editing} aria-label={s("validate.next")} title={s("validate.nextTitle")}>
            <ChevronRight size={16} />
          </button>
          <button className="btn sm primary" onClick={() => goFrame(nextInQueue())} disabled={!!editing || !nextInQueue()}>
            {s("validate.nextQueue")} <span className="kbd">N</span>
          </button>
          <label className="row" style={{ gap: 6, fontSize: 14 }}>
            <input type="checkbox" checked={ws.disputedOnly} onChange={(e) => ws.setDisputedOnly(e.target.checked)} />
            {s("validate.disputedOnly")}
          </label>
          {openFindings.length > 0 && (
            <label className="row" style={{ gap: 6, fontSize: 14 }} title={`${openFindings.length} ${t("findings.open")}`}>
              <input
                type="checkbox"
                checked={auditorOnly}
                onChange={(e) => {
                  setAuditorOnly(e.target.checked);
                  if (e.target.checked && currentId && !flaggedIds.has(currentId)) goFrame(openFindings[0]?.frame_id);
                }}
              />
              <ScanSearch size={15} aria-hidden /> {t("findings.filter")}
              <span className="pill violet mono">{openFindings.length}</span>
            </label>
          )}
          <div className="spacer" />
          {!classify && (
          <button className={`btn sm ${mode === "draw" ? "primary" : ""}`} onClick={() => setMode(mode === "draw" ? "select" : "draw")} aria-pressed={mode === "draw"} disabled={!!editing}>
            <SquareDashedMousePointer size={15} aria-hidden /> {s("validate.addMissed")} <span className="kbd">B</span>
          </button>
          )}
          {mode === "draw" && classes.length > 1 && (
            <select className="select" style={{ width: "auto" }} value={drawCls} onChange={(e) => setDrawCls(e.target.value)} aria-label={s("validate.newCls")}>
              {classes.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.label_ru}
                </option>
              ))}
            </select>
          )}
          {!classify && p.counts.objects_masked > 0 && (
            <label className="row" style={{ gap: 6, fontSize: 14 }}>
              <input type="checkbox" checked={showMasks} onChange={(e) => setShowMasks(e.target.checked)} />
              {s("validate.showMasks")}
            </label>
          )}
          <button className="btn sm" onClick={undo} disabled={!!editing} title={s("validate.undoTitle")}>
            <Undo2 size={15} aria-hidden /> {s("validate.undo")} <span className="kbd">Ctrl+Z</span>
          </button>
        </div>
        {frame?.origin && (
          <div className="notice" style={{ marginBottom: 10, fontSize: 14 }}>
            <span className="icon" aria-hidden>
              ↩
            </span>
            <span>
              {s("validate.fromDevice", {
                device: frame.origin.device,
                camera: frame.origin.camera,
                v: frame.origin.package_version || "?",
                cls: frame.origin.reason.cls || "?",
                conf: frame.origin.reason.conf.toFixed(2),
              })}
            </span>
          </div>
        )}
        {frame && !frame.origin && (frame.dispute_reason || frame.note) && (
          <div className={`notice ${frame.disputed && frame.status !== "validated" ? "warn" : ""}`} style={{ marginBottom: 10, fontSize: 14 }}>
            <span className="icon" aria-hidden>
              {frame.disputed ? "⚠" : "ℹ"}
            </span>
            <span>
              {frame.disputed && <b>{s("validate.disputedFrame")}</b>}
              {frame.dispute_reason ?? ""} {frame.note ? `· ${frame.note}` : ""}
            </span>
          </div>
        )}
        {frame && editing && (
          <MaskEditor
            key={editing.id}
            src={frame.url}
            width={frame.width}
            height={frame.height}
            alt={s("validate.frameAlt", { n: frame.frame_no, t: frameLabel(frame, p.media_kind, p.video?.clips) })}
            box={editing.box}
            mask={editing.mask}
            color={STATE_STYLE[frame.objects?.find((o) => o.id === editing.id)?.state ?? "accepted"].color}
            label={labels[frame.objects?.find((o) => o.id === editing.id)?.cls ?? ""] ?? ""}
            saving={pending}
            onSave={saveMask}
            onCancel={() => setEditing(null)}
          />
        )}
        {frame && !editing && (
          <FrameCanvas
            src={frame.url}
            width={frame.width}
            height={frame.height}
            alt={s("validate.frameAlt", { n: frame.frame_no, t: frameLabel(frame, p.media_kind, p.video?.clips) })}
            mode={mode}
            objects={(frame.objects ?? []).map((o) => ({
              id: o.id,
              box: o.box,
              state: o.state,
              label: labels[o.cls] ?? o.cls,
              originalBox: o.original_box,
              fromDetector: o.source === "detector",
              mask: o.mask,
            }))}
            selectedId={selected}
            showMasks={showMasks}
            onSelect={setSelected}
            onBoxCommit={classify ? undefined : commitBox}
            onDraw={classify ? undefined : addBox}
            zone={p.zone?.points ?? null}
            suggestions={frameFindings
              .filter((f) => f.kind === "box_fix" && f.proposed_box)
              .map((f) => ({ id: f.id, box: f.proposed_box as Box, label: t("findings.boxLabel") }))}
            hud={
              <>
                <span className="hud-chip mono">{frameLabel(frame, p.media_kind, p.video?.clips)}</span>
                <span className="hud-chip mono">{s("validate.hudFrame", { n: frame.frame_no })}</span>
                <span className="hud-chip">{frame.status === "validated" ? s("validate.hudReviewed") : s("validate.hudOpen", { n: openCount })}</span>
                {mode === "draw" && <span className="hud-chip">{s("validate.hudDraw")}</span>}
              </>
            }
          />
        )}
        <div className="timeline" role="group" aria-label={s("validate.timeline")}>
          {timelineFrames.map((f) => (
            <button
              key={f.id}
              className={`tl-mark ${f.status === "validated" ? "validated" : f.disputed ? "disputed" : ""} ${f.id === currentId ? "current" : ""}`}
              style={{ left: `calc(8px + (100% - 16px) * ${f.t / duration})` }}
              onClick={() => goFrame(f.id)}
              disabled={!!editing}
              title={`${frameLabel(f, p.media_kind, p.video?.clips)} · ${f.status === "validated" ? s("validate.stReviewed") : f.disputed ? s("validate.stDisputed") : s("validate.stWaiting")}`}
              aria-label={s("validate.frameAria", { t: frameLabel(f, p.media_kind, p.video?.clips), st: f.status === "validated" ? s("validate.stReviewed") : f.disputed ? s("validate.stDisputed") : s("validate.stWaiting") })}
            />
          ))}
          <span className="tl-time mono" style={{ left: 0 }}>
            {p.media_kind === "images" ? "1" : "00:00"}
          </span>
          <span className="tl-time mono" style={{ right: 0 }}>
            {p.media_kind === "images" ? frames.length : timecode(duration)}
          </span>
        </div>
        <div className="thumbs" aria-label={s("validate.thumbs")}>
          {visibleFrames.map((f) => (
            <button key={f.id} className={`thumb ${f.id === currentId ? "current" : ""} ${flaggedIds.has(f.id) ? "flagged" : ""}`} onClick={() => goFrame(f.id)} disabled={!!editing} aria-label={s("validate.openFrame", { t: frameLabel(f, p.media_kind, p.video?.clips) })}>
              <img src={f.url} alt="" loading="lazy" />
              <span className="thumb-meta">
                <span className="mono">{frameLabel(f, p.media_kind, p.video?.clips)}</span>
                <span>{f.status === "validated" ? "✓" : f.disputed ? "⚠" : f.counts?.proposed ? `${f.counts.proposed}?` : "·"}</span>
              </span>
            </button>
          ))}
        </div>
      </div>

      <aside className="side" aria-label={s("validate.panel")}>
        {frameFindings.length > 0 && (
          <section className="card card-pad stack" aria-label={t("findings.auditor")}>
            <div className="row" style={{ gap: 8 }}>
              <ScanSearch size={15} aria-hidden style={{ color: "#c9adff" }} />
              <span className="section-title">{t("findings.auditor")}</span>
              <span className="spacer" />
              <span className="pill violet mono">{frameFindings.length}</span>
            </div>
            {frameFindings.map((f) => (
              <div key={f.id} className="finding">
                <span>
                  <b>{t("findings.auditor")}:</b> {f.reason}
                </span>
                <span className="faint" style={{ fontSize: 12 }}>
                  {f.kind === "box_fix" ? t("findings.boxFix") : t("findings.flag")}
                </span>
                <div className="row wrap" style={{ gap: 6 }}>
                  {f.kind === "box_fix" && f.proposed_box && (
                    <button className="btn sm ok" onClick={() => void resolveFinding(f, "apply")} disabled={findingBusy !== null}>
                      <Check size={14} aria-hidden /> {t("findings.apply")}
                    </button>
                  )}
                  <button className="btn sm" onClick={() => void resolveFinding(f, "dismiss")} disabled={findingBusy !== null}>
                    <X size={14} aria-hidden /> {t("findings.dismiss")}
                  </button>
                </div>
              </div>
            ))}
          </section>
        )}
        <section className="card card-pad">
          <div className="section-title">{s("validate.queue")}</div>
          <div className="row" style={{ alignItems: "baseline", gap: 8 }}>
            <span className="counter mono">{p.counts.objects_proposed}</span>
            <span className="muted">{s("validate.awaiting")}</span>
          </div>
          <div className="muted" style={{ fontSize: 13 }}>
            {s("validate.queueStats", { open: openFrames, disputed: disputedOpen, done: p.counts.frames_validated, total: p.counts.frames })}
          </div>
          <div className="row wrap" style={{ marginTop: 8, gap: 6, fontSize: 12 }}>
            <span className="pill ok">✓ {p.counts.objects_accepted}</span>
            <span className="pill info">✎ {p.counts.objects_corrected}</span>
            <span className="pill info">+ {p.counts.objects_added}</span>
            <span className="pill danger">✕ {p.counts.objects_rejected}</span>
          </div>
        </section>

        {classify && frame && (
          <section className="card card-pad stack" aria-label={s("validate.classTitle")}>
            <div className="section-title">{s("validate.classTitle")}</div>
            <div className="class-choice" role="group" aria-label={s("validate.classTitle")}>
              {classes.map((c, i) => {
                const current = frameLabelObj?.cls === c.name;
                const decided = current && frameLabelObj?.state !== "proposed";
                return (
                  <button
                    key={c.name}
                    className={`btn ${decided ? "primary" : ""} ${current && !decided ? "guess" : ""}`}
                    aria-pressed={decided}
                    disabled={pending}
                    onClick={() => setClass(c.name)}
                  >
                    {i < 9 && <span className="kbd">{i + 1}</span>} {c.label_ru}
                  </button>
                );
              })}
            </div>
            {!frameLabelObj && <p className="muted" style={{ margin: 0, fontSize: 13 }}>{s("validate.noClass")}</p>}
            {frameLabelObj?.source === "claude" && frameLabelObj.state !== "corrected" && (
              <div style={{ fontSize: 13 }}>
                <span className="mono">
                  {s("validate.claudeGuess", {
                    cls: labels[frameLabelObj.cls] ?? frameLabelObj.cls,
                    conf: frameLabelObj.confidence !== null ? frameLabelObj.confidence.toFixed(2) : "—",
                  })}
                </span>
                {frameLabelObj.note && <div className="muted">{frameLabelObj.note}</div>}
              </div>
            )}
            <p className="faint" style={{ margin: 0, fontSize: 12 }}>
              {s("validate.classHint", { n: Math.min(9, classes.length) })} {s("validate.regionHint")}
            </p>
            {frame.status === "validated" && nextInQueue() && (
              <button className="btn primary" onClick={() => goFrame(nextInQueue())} disabled={!!editing}>
                {s("validate.nextOpen")} <span className="kbd">N</span>
              </button>
            )}
          </section>
        )}
        {!classify && (
        <section className="card card-pad stack" aria-label={s("validate.selected")}>
          <div className="section-title">{s("validate.objects")}</div>
          {(frame?.objects ?? []).length === 0 && <p className="muted" style={{ margin: 0 }}>{s("validate.nothing")}</p>}
          <div className="stack" style={{ gap: 6 }}>
            {(frame?.objects ?? []).map((o) => {
              const st = STATE_STYLE[o.state];
              return (
                <button key={o.id} className={`obj-row ${o.id === selected ? "selected" : ""}`} onClick={() => setSelected(o.id)}>
                  <span style={{ color: st.color, fontWeight: 800, width: 14 }}>{st.glyph}</span>
                  <span>{labels[o.cls] ?? o.cls}</span>
                  <span className="spacer" />
                  <span className="faint" style={{ fontSize: 12 }}>
                    {stateWord(o.state, lang)}
                  </span>
                </button>
              );
            })}
          </div>
          {obj && (
            <>
              <dl className="kv">
                <dt>{s("validate.cls")}</dt>
                <dd>
                  <select
                    className="select"
                    style={{ padding: "4px 8px" }}
                    value={obj.cls}
                    onChange={(e) => void mutate(() => api.objectAction(p.id, obj.id, "correct", { cls: e.target.value }), true)}
                    aria-label={s("validate.clsAria")}
                  >
                    {classes.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.label_ru}
                      </option>
                    ))}
                  </select>
                </dd>
                <dt>{s("validate.mask")}</dt>
                <dd>{obj.mask ? s("validate.maskYes", { n: obj.mask.reduce((a, r) => a + r.length / 2, 0) }) : s("validate.maskNo")}</dd>
                <dt>{s("validate.source")}</dt>
                <dd>
                  {obj.source === "claude"
                    ? `Claude · ${obj.provenance?.model ?? ""} · ${s("validate.key")} ${obj.provenance?.key_slot ?? "?"}${obj.provenance?.cached ? s("validate.cached") : ""}`
                    : obj.source === "detector"
                      ? s("validate.detector", { model: obj.provenance?.model ?? "", word: obj.provenance?.prompt ?? "" })
                      : s("validate.manual")}
                </dd>
                <dt>{s("validate.frameLabel")}</dt>
                <dd className="mono">
                  #{frame?.frame_no} · {frame ? frameLabel(frame, p.media_kind, p.video?.clips) : ""}
                </dd>
                {obj.confidence !== null && (
                  <>
                    <dt>{s("validate.confidence")}</dt>
                    <dd className="mono">{obj.confidence.toFixed(2)}</dd>
                  </>
                )}
                {obj.note && (
                  <>
                    <dt>{s("validate.note")}</dt>
                    <dd>{obj.note}</dd>
                  </>
                )}
                {obj.original_box && obj.state === "corrected" && (
                  <>
                    <dt>{s("validate.was")}</dt>
                    <dd className="mono" style={{ fontSize: 12 }}>
                      {obj.original_box.map((v) => v.toFixed(3)).join(", ")}
                    </dd>
                    <dt>{s("validate.now")}</dt>
                    <dd className="mono" style={{ fontSize: 12 }}>
                      {obj.box.map((v) => v.toFixed(3)).join(", ")}
                    </dd>
                  </>
                )}
              </dl>
              <div className="row wrap" style={{ gap: 6 }}>
                <button className="btn sm ok" onClick={accept} disabled={!!editing || obj.state === "accepted"}>
                  <Check size={15} aria-hidden /> {s("validate.accept")} <span className="kbd">A</span>
                </button>
                <button
                  className="btn sm"
                  onClick={() => ws.toast(s("validate.fixToast"))}
                  title={s("validate.fixTitle")}
                >
                  <Pencil size={15} aria-hidden /> {s("validate.fix")}
                </button>
                <button className="btn sm danger" onClick={reject} disabled={!!editing || obj.state === "rejected"}>
                  <X size={15} aria-hidden /> {s("validate.reject")} <span className="kbd">R</span>
                </button>
                <button className="btn sm" onClick={() => makeMasks([obj.id], !!obj.mask)} disabled={pending || !!editing || obj.state === "rejected"} title={s("validate.maskTitle")}>
                  <Shapes size={15} aria-hidden /> {maskBusy ? s("validate.maskBusy") : obj.mask ? s("validate.maskRedo") : s("validate.maskMake")} <span className="kbd">M</span>
                </button>
                <button className="btn sm" onClick={() => openEditor(obj)} disabled={pending || !!editing || obj.state === "rejected"} title={s("validate.maskEditTitle")}>
                  <Brush size={15} aria-hidden /> {s("validate.maskEdit")} <span className="kbd">E</span>
                </button>
              </div>
            </>
          )}
          {(frame?.objects ?? []).some((o) => o.state !== "rejected" && !o.mask) && (
            <button className="btn sm ghost" style={{ justifySelf: "start" }} onClick={() => makeMasks()} disabled={pending || !!editing}>
              <Shapes size={14} aria-hidden /> {s("validate.masksFrame")}
            </button>
          )}
          {frame && openCount === 0 && frame.status !== "validated" && (
            <button className="btn primary" onClick={markReviewed} disabled={!!editing}>
              <Check size={16} aria-hidden /> {s("validate.reviewed")} <span className="kbd">Enter</span>
            </button>
          )}
          {frame?.status === "validated" && nextInQueue() && (
            <button className="btn primary" onClick={() => goFrame(nextInQueue())} disabled={!!editing}>
              {s("validate.nextOpen")} <span className="kbd">N</span>
            </button>
          )}
        </section>
        )}

        <section className="card card-pad stack" aria-label={s("validate.history")}>
          <div className="section-title">{s("validate.saved")}</div>
          {(frame?.history ?? []).length === 0 ? (
            <p className="muted" style={{ margin: 0, fontSize: 14 }}>
              {s("validate.noEdits")}
            </p>
          ) : (
            <ul className="history">
              {(frame?.history ?? []).map((r) => (
                <li key={r.id} style={{ opacity: r.undone ? 0.5 : 1 }}>
                  <span className="mono faint" style={{ fontSize: 11 }}>
                    {new Date(r.at * 1000).toLocaleTimeString(lang === "ru" ? "ru-RU" : "en-GB")}
                  </span>{" "}
                  {describeRevision(r, labels, s)}
                  {r.undone ? s("validate.undone") : ""}
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="card card-pad stack" aria-label={s("validate.dataset")}>
          <div className="section-title">{s("validate.version")}</div>
          <p className="muted" style={{ margin: 0, fontSize: 13 }}>
            {s("validate.datasetHint")}
          </p>
          {!classify && (
            <div className="stack" style={{ gap: 6 }}>
              {p.task === "segmentation" && (
                <p style={{ margin: 0, fontSize: 13 }}>
                  <b>{s("validate.masksSeg")}</b>
                </p>
              )}
              <p className="muted" style={{ margin: 0, fontSize: 13 }}>
                {s("validate.masksHint")} {s("validate.masksCount", { m: p.counts.objects_masked, n: p.counts.objects_accepted + p.counts.objects_corrected + p.counts.objects_added })}
              </p>
              <button className="btn sm" style={{ justifySelf: "start" }} onClick={() => void startProjectMasks()} disabled={isActive(masksJob) || p.counts.frames_validated === 0}>
                <Shapes size={15} aria-hidden /> {s("validate.masksProject")}
              </button>
              {masksJob && masksJob.status !== "done" && <JobPanel job={masksJob} onChanged={() => void ws.refreshJobs()} />}
              {masksJob?.status === "done" && Array.isArray(masksJob.result?.skipped_frames) && masksJob.result.skipped_frames.length > 0 && (
                <p role="status" style={{ margin: 0, fontSize: 13, color: "var(--warn)" }} title={(masksJob.result.skipped_frames as string[]).join("\n")}>
                  {s("validate.masksSkipped", { n: masksJob.result.skipped_frames.length })}
                </p>
              )}
            </div>
          )}
          <button className="btn" onClick={() => void buildDataset()} disabled={busy || p.counts.frames_validated === 0}>
            <Database size={16} aria-hidden /> {s("validate.build")}
          </button>
          {datasets.map((d) => (
            <div key={d.id} className="row" style={{ fontSize: 13 }}>
              <span className="pill accent mono">v{d.version}</span>
              <span className="muted">
                {d.stats.per_class
                  ? s("validate.dsStatsCls", {
                      train: d.stats.train,
                      val: d.stats.val,
                      per: Object.entries(d.stats.per_class)
                        .map(([c, n]) => `${labels[c] ?? c} ${n.train + n.val}`)
                        .join(", "),
                      corrected: d.stats.corrected,
                    })
                  : d.stats.task === "segmentation"
                    ? s("validate.dsStatsSeg", {
                        train: d.stats.mask_images_train ?? 0,
                        val: d.stats.mask_images_val ?? 0,
                        masks: d.stats.masks ?? 0,
                        corrected: d.stats.corrected,
                      })
                    : s("validate.dsStats", { train: d.stats.train, val: d.stats.val, boxes: d.stats.boxes ?? 0, corrected: d.stats.corrected })}
              </span>
              <div className="spacer" />
              <a className="btn sm ghost" href={d.download_url} download aria-label={s("validate.download", { v: d.version })}>
                <Download size={15} />
              </a>
            </div>
          ))}
          {datasets.length > 0 && (
            <button className="btn sm ghost" style={{ justifySelf: "start" }} onClick={() => ws.go("train")}>
              <Plus size={14} aria-hidden /> {s("validate.toTrain")}
            </button>
          )}
        </section>
        {error && (
          <div className="notice error" role="alert">
            {error}
          </div>
        )}
      </aside>
    </div>
  );
}
