import { Timer, Undo2, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, api } from "../api";
import { useT } from "../i18n";
import type { Box, Frame, ValueMetrics } from "../types";
import { FrameCanvas } from "./FrameCanvas";
import { MATCH_IOU, scoreFrame, spreadPick } from "./trialScore";

const TRIAL_FRAMES = 10;
const TRUTH_STATES = new Set(["accepted", "corrected", "added"]);

interface TrialFrame {
  frame: Frame;
  truth: Box[];
}

interface Result {
  metrics: ValueMetrics;
  frames: number;
  secondsPerFrame: number;
  meanIou: number | null;
  matched: number;
  missed: number;
  extra: number;
  truthTotal: number;
}

type Phase =
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "empty" }
  | { kind: "running" }
  | { kind: "saving" }
  | { kind: "done"; result: Result };

function preload(url: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve();
    img.onerror = () => reject(new Error(url));
    img.src = url;
  });
}

function errText(e: unknown): string {
  return e instanceof ApiError || e instanceof Error ? e.message : String(e);
}

export function ManualTrial({ pid, onClose, onSaved }: { pid: string; onClose: () => void; onSaved: (m: ValueMetrics) => void }) {
  const t = useT();
  const [phase, setPhase] = useState<Phase>({ kind: "loading" });
  const [frames, setFrames] = useState<TrialFrame[]>([]);
  const [idx, setIdx] = useState(0);
  const [drawn, setDrawn] = useState<Box[]>([]);
  // Per finished frame: what the user drew and how long it took (ms). Kept in memory only.
  const done = useRef<{ boxes: Box[]; ms: number }[]>([]);
  const startedAt = useRef<number | null>(null);
  const [start, setStart] = useState<number | null>(null);
  const [now, setNow] = useState(0);

  // Load the sample: validated frames, their validated boxes, and the images (so the timer never counts network time).
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const list = await api.frames(pid);
        const pick = spreadPick(
          list.frames.filter((f) => f.status === "validated"),
          TRIAL_FRAMES,
        );
        if (pick.length === 0) {
          if (alive) setPhase({ kind: "empty" });
          return;
        }
        const details = await Promise.all(pick.map((f) => api.frame(pid, f.id)));
        await Promise.all(details.map((f) => preload(f.url)));
        if (!alive) return;
        setFrames(
          details.map((f) => ({
            frame: f,
            truth: (f.objects ?? []).filter((o) => TRUTH_STATES.has(o.state)).map((o) => o.box),
          })),
        );
        setPhase({ kind: "running" });
      } catch (e) {
        if (alive) setPhase({ kind: "error", message: errText(e) });
      }
    })();
    return () => {
      alive = false;
    };
  }, [pid]);

  // The image is already decoded, so the clock starts when the frame is on screen.
  useEffect(() => {
    if (phase.kind !== "running") return;
    const t0 = performance.now();
    startedAt.current = t0;
    setStart(t0);
    setNow(t0);
    const id = window.setInterval(() => setNow(performance.now()), 100);
    return () => window.clearInterval(id);
  }, [phase.kind, idx]);

  const finish = useCallback(async () => {
    const all = done.current;
    let ious: number[] = [];
    let missed = 0;
    let extra = 0;
    let truthTotal = 0;
    all.forEach((d, i) => {
      const s = scoreFrame(d.boxes, frames[i].truth);
      ious = ious.concat(s.ious);
      missed += s.missed;
      extra += s.extra;
      truthTotal += frames[i].truth.length;
    });
    const secondsPerFrame = all.reduce((a, d) => a + d.ms, 0) / 1000 / all.length;
    const meanIou = ious.length ? ious.reduce((a, v) => a + v, 0) / ious.length : null;
    setPhase({ kind: "saving" });
    try {
      const metrics = await api.manualTrial(pid, {
        frames: all.length,
        seconds_per_frame: secondsPerFrame,
        mean_iou: meanIou,
        missed,
        extra,
      });
      onSaved(metrics);
      setPhase({
        kind: "done",
        result: { metrics, frames: all.length, secondsPerFrame, meanIou, matched: ious.length, missed, extra, truthTotal },
      });
    } catch (e) {
      setPhase({ kind: "error", message: errText(e) });
    }
  }, [frames, pid, onSaved]);

  const next = useCallback(() => {
    if (phase.kind !== "running" || startedAt.current === null) return;
    done.current.push({ boxes: drawn, ms: performance.now() - startedAt.current });
    startedAt.current = null;
    setDrawn([]);
    if (idx + 1 >= frames.length) void finish();
    else setIdx(idx + 1);
  }, [phase.kind, drawn, idx, frames.length, finish]);

  const undo = useCallback(() => setDrawn((d) => d.slice(0, -1)), []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (phase.kind !== "running") return;
      if (e.key === "Enter" && !(e.target instanceof HTMLButtonElement)) {
        e.preventDefault();
        next();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [phase.kind, next, undo, onClose]);

  const cur = frames[idx];
  const elapsed = start === null ? 0 : Math.max(0, now - start) / 1000;

  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-labelledby="trial-h">
      <div className="card card-pad modal trial stack">
        <div className="trial-head">
          <div>
            <h2 id="trial-h" className="trial-title">
              <Timer size={18} aria-hidden /> {t("trial.title")}
            </h2>
            <p className="faint trial-sub">{t("trial.sub")}</p>
          </div>
          <button className="btn ghost sm" onClick={onClose} aria-label={t("trial.cancel")}>
            <X size={16} aria-hidden /> {phase.kind === "done" ? t("agents.close") : t("trial.cancel")}
          </button>
        </div>

        {phase.kind === "loading" && <div className="muted">{t("trial.loading")}</div>}
        {phase.kind === "empty" && <div className="notice">{t("trial.empty")}</div>}
        {phase.kind === "error" && (
          <div className="notice error" role="alert">
            {phase.message}
          </div>
        )}
        {phase.kind === "saving" && <div className="muted">{t("trial.saving")}</div>}

        {phase.kind === "running" && cur && (
          <>
            <div className="trial-bar">
              <span className="pill accent mono">
                {t("trial.frame")} {idx + 1} / {frames.length}
              </span>
              <span className="mono trial-clock" aria-live="off">
                {elapsed.toFixed(1)} s
              </span>
              <span className="faint">
                {t("trial.drawn")}: <span className="mono">{drawn.length}</span>
              </span>
              <span className="trial-actions">
                <button className="btn sm" onClick={undo} disabled={drawn.length === 0}>
                  <Undo2 size={14} aria-hidden /> {t("trial.undo")} <span className="kbd">Ctrl+Z</span>
                </button>
                <button className="btn primary sm" onClick={next}>
                  {idx + 1 >= frames.length ? t("trial.finish") : t("trial.next")} <span className="kbd">Enter</span>
                </button>
              </span>
            </div>
            <FrameCanvas
              key={cur.frame.id}
              src={cur.frame.url}
              width={cur.frame.width}
              height={cur.frame.height}
              mode="draw"
              onDraw={(b) => setDrawn((d) => [...d, b])}
              suggestions={drawn.map((b, i) => ({ id: String(i), box: b, label: String(i + 1) }))}
              alt={t("trial.alt")}
            />
            <p className="faint trial-hint">{t("trial.hint")}</p>
          </>
        )}

        {phase.kind === "done" && <TrialResult r={phase.result} />}
      </div>
    </div>
  );
}

function TrialResult({ r }: { r: Result }) {
  const t = useT();
  const review = r.metrics.review_seconds_per_frame;
  const ratio = review !== null && review > 0 ? r.secondsPerFrame / review : null;
  // Show the stored (server-rounded) IoU so the modal and the Value panel never disagree in the last digit.
  const meanIou = r.metrics.manual_trial?.mean_iou ?? r.meanIou;
  return (
    <div className="stack">
      <div className="trial-result">
        <div className="value-cell">
          <div className="value-label">{t("value.manual")}</div>
          <div className="value-big mono">{r.secondsPerFrame.toFixed(1)} s</div>
          <div className="faint value-foot">
            {r.frames} {t("value.trialFrames")}
          </div>
        </div>
        <div className="value-cell">
          <div className="value-label">{t("value.review")}</div>
          <div className="value-big mono">{review === null ? <span className="value-nm faint">{t("value.notMeasured")}</span> : `${review.toFixed(1)} s`}</div>
          <div className="faint value-foot">{t("trial.reviewSrc")}</div>
        </div>
        <div className="value-cell">
          <div className="value-label">{t("trial.quality")}</div>
          <div className="value-big mono">{meanIou === null ? "—" : meanIou.toFixed(2)}</div>
          <div className="faint value-foot mono">
            {t("trial.matched")} {r.matched}/{r.truthTotal} · {t("trial.missed")} {r.missed} · {t("trial.extra")} {r.extra}
          </div>
        </div>
      </div>
      {ratio !== null ? (
        <p className="trial-verdict">
          {ratio >= 1
            ? `${t("trial.verdictFaster")} ${ratio.toFixed(1)}×`
            : `${t("trial.verdictSlower")} ${(1 / ratio).toFixed(1)}×`}
        </p>
      ) : (
        <p className="faint">{t("trial.noCompare")}</p>
      )}
      <p className="faint trial-hint">
        {t("trial.method")} IoU ≥ {MATCH_IOU}.
      </p>
    </div>
  );
}
