import { useEffect, useRef, useState } from "react";
import { useLang, type Lang } from "../i18n";
import { partText } from "../i18n.parts";
import type { Box, ObjectState } from "../types";

export interface CanvasObject {
  id: string;
  box: Box;
  state: ObjectState;
  label: string;
  originalBox?: Box | null;
  fromDetector?: boolean;
  /** Mask polygons normalised 0..1 ([x1, y1, x2, y2, ...] per ring), drawn filled under the box. */
  mask?: number[][] | null;
}

type Mode = "select" | "draw" | "zone" | "line";
export type LinePts = [number, number][];
type Handle = "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w";

interface Props {
  src: string;
  width: number;
  height: number;
  objects?: CanvasObject[];
  selectedId?: string | null;
  onSelect?: (id: string | null) => void;
  onBoxCommit?: (id: string, box: Box) => void;
  onDraw?: (box: Box) => void;
  mode?: Mode;
  zone?: [number, number][] | null;
  onZoneChange?: (points: [number, number][]) => void;
  /** In zone mode: clicks on the frame append polygon points (drawing a new zone). */
  zoneAppend?: boolean;
  hud?: React.ReactNode;
  alt: string;
  /** Read-only suggestion boxes (e.g. the label auditor's proposed fix), drawn dashed in violet. */
  suggestions?: { id: string; box: Box; label: string }[];
  /** Draw object masks (default true). */
  showMasks?: boolean;
  /** A rule's line (0, 1 or 2 points). In line mode clicks place its ends and the ends can be dragged. */
  line?: LinePts | null;
  onLineChange?: (points: LinePts) => void;
}

const LINE_COLOR = "#38d6ff";

const SUGGESTION_COLOR = "#b48cff";

export const STATE_STYLE: Record<ObjectState, { color: string; dash: string; glyph: string; word: string }> = {
  proposed: { color: "#ff8a3d", dash: "8 5", glyph: "?", word: "предложено" },
  accepted: { color: "#4cc38a", dash: "", glyph: "✓", word: "принято" },
  corrected: { color: "#6cb6ff", dash: "", glyph: "✎", word: "исправлено" },
  added: { color: "#6cb6ff", dash: "14 4 3 4", glyph: "+", word: "добавлено" },
  rejected: { color: "#ff6b5e", dash: "2 5", glyph: "✕", word: "отклонено" },
};

/** Localized state word. STATE_STYLE.word stays the Russian label for existing callers. */
export const STATE_WORD: Record<Lang, Record<ObjectState, string>> = {
  en: { proposed: "proposed", accepted: "accepted", corrected: "corrected", added: "added", rejected: "rejected" },
  ru: { proposed: "предложено", accepted: "принято", corrected: "исправлено", added: "добавлено", rejected: "отклонено" },
};

export function stateWord(state: ObjectState, lang: Lang): string {
  return STATE_WORD[lang][state];
}

const HANDLES: Handle[] = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];

function clamp(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function normBox(b: Box): Box {
  return [Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3])];
}

function handlePos(b: Box, h: Handle): [number, number] {
  const cx = (b[0] + b[2]) / 2;
  const cy = (b[1] + b[3]) / 2;
  const x = h.includes("w") ? b[0] : h.includes("e") ? b[2] : cx;
  const y = h.includes("n") ? b[1] : h.includes("s") ? b[3] : cy;
  return [x, y];
}

type Drag =
  | { kind: "move"; id: string; start: [number, number]; orig: Box }
  | { kind: "handle"; id: string; handle: Handle; orig: Box }
  | { kind: "draw"; start: [number, number] }
  | { kind: "vertex"; index: number }
  | { kind: "lineEnd"; index: number };

export function FrameCanvas(p: Props) {
  const lang = useLang();
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<Drag | null>(null);
  const [draft, setDraft] = useState<{ id: string; box: Box } | null>(null);
  const [drawBox, setDrawBox] = useState<Box | null>(null);
  const [zoneDraft, setZoneDraft] = useState<[number, number][] | null>(null);
  const [lineDraft, setLineDraft] = useState<LinePts | null>(null);
  const mode = p.mode ?? "select";
  const W = p.width;
  const H = p.height;
  // Image pixels per screen pixel: keeps labels, strokes and handles a constant on-screen size at any width.
  const [px, setPx] = useState(W / 900);
  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      const w = el.getBoundingClientRect().width;
      if (w > 0) setPx(W / w);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [W]);
  const stroke = 2 * px;
  const hs = 10 * px;
  const font = 13 * px;

  function point(e: React.PointerEvent): [number, number] {
    const r = svg.current!.getBoundingClientRect();
    return [clamp((e.clientX - r.left) / r.width), clamp((e.clientY - r.top) / r.height)];
  }

  function down(e: React.PointerEvent, target: Drag | null) {
    e.stopPropagation();
    svg.current?.setPointerCapture(e.pointerId);
    drag.current = target;
  }

  function onBackgroundDown(e: React.PointerEvent) {
    const pt = point(e);
    if (mode === "draw") {
      down(e, { kind: "draw", start: pt });
      setDrawBox([pt[0], pt[1], pt[0], pt[1]]);
    } else if (mode === "zone") {
      if (p.zoneAppend) p.onZoneChange?.([...(p.zone ?? []), pt]);
    } else if (mode === "line") {
      const cur = p.line ?? [];
      if (cur.length < 2) p.onLineChange?.([...cur, pt]); // a finished line is moved by its ends, not replaced
    } else {
      p.onSelect?.(null);
    }
  }

  function move(e: React.PointerEvent) {
    const d = drag.current;
    if (!d) return;
    const [x, y] = point(e);
    if (d.kind === "draw") {
      setDrawBox([d.start[0], d.start[1], x, y]);
    } else if (d.kind === "move") {
      const dx = x - d.start[0];
      const dy = y - d.start[1];
      const w = d.orig[2] - d.orig[0];
      const h = d.orig[3] - d.orig[1];
      const x1 = Math.min(1 - w, Math.max(0, d.orig[0] + dx));
      const y1 = Math.min(1 - h, Math.max(0, d.orig[1] + dy));
      setDraft({ id: d.id, box: [x1, y1, x1 + w, y1 + h] });
    } else if (d.kind === "handle") {
      const b: Box = [...d.orig];
      if (d.handle.includes("w")) b[0] = x;
      if (d.handle.includes("e")) b[2] = x;
      if (d.handle.includes("n")) b[1] = y;
      if (d.handle.includes("s")) b[3] = y;
      setDraft({ id: d.id, box: normBox(b) });
    } else if (d.kind === "vertex" && p.zone) {
      const next = p.zone.map((v, i) => (i === d.index ? ([x, y] as [number, number]) : v));
      setZoneDraft(next);
    } else if (d.kind === "lineEnd" && p.line) {
      setLineDraft(p.line.map((v, i) => (i === d.index ? ([x, y] as [number, number]) : v)));
    }
  }

  function up() {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    if (d.kind === "draw" && drawBox) {
      const b = normBox(drawBox);
      setDrawBox(null);
      if (b[2] - b[0] > 0.01 && b[3] - b[1] > 0.01) p.onDraw?.(b);
    } else if ((d.kind === "move" || d.kind === "handle") && draft) {
      const changed = draft.box.some((v, i) => Math.abs(v - d.orig[i]) > 0.001);
      if (changed) p.onBoxCommit?.(draft.id, draft.box);
      setDraft(null);
    } else if (d.kind === "vertex" && zoneDraft) {
      p.onZoneChange?.(zoneDraft);
      setZoneDraft(null);
    } else if (d.kind === "lineEnd" && lineDraft) {
      p.onLineChange?.(lineDraft);
      setLineDraft(null);
    }
  }

  const zonePts = zoneDraft ?? p.zone ?? null;
  const linePts = lineDraft ?? p.line ?? null;
  const sx = (v: number) => v * W;
  const sy = (v: number) => v * H;
  const editable = mode === "select" && !!p.onBoxCommit;

  return (
    <div className="frame-stage">
      <img src={p.src} alt={p.alt} width={W} height={H} draggable={false} />
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        onPointerDown={onBackgroundDown}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
        style={{ cursor: mode === "draw" || mode === "zone" || mode === "line" ? "crosshair" : "default" }}
      >
        {zonePts && zonePts.length > 0 && (
          <g>
            <polygon
              points={zonePts.map(([x, y]) => `${sx(x)},${sy(y)}`).join(" ")}
              fill="rgba(255,138,61,0.16)"
              stroke="#ff8a3d"
              strokeWidth={stroke * 1.4}
              strokeDasharray={zonePts.length < 3 ? "10 6" : undefined}
            />
            {mode === "zone" &&
              zonePts.map(([x, y], i) => (
                <circle
                  key={i}
                  cx={sx(x)}
                  cy={sy(y)}
                  r={hs * 0.9}
                  fill="#141518"
                  stroke="#ff8a3d"
                  strokeWidth={stroke}
                  style={{ cursor: "grab" }}
                  onPointerDown={(e) => down(e, { kind: "vertex", index: i })}
                />
              ))}
          </g>
        )}
        {linePts && linePts.length > 0 && (
          <g>
            {linePts.length === 2 && (() => {
              const [[ax, ay], [bx, by]] = linePts;
              const mx = sx((ax + bx) / 2);
              const my = sy((ay + by) / 2);
              const dx = sx(bx - ax);
              const dy = sy(by - ay);
              const len = Math.hypot(dx, dy) || 1;
              // "forward" = towards the right-hand side of point 1 -> point 2 (image coordinates, y down).
              const nx = (-dy / len) * 28 * px;
              const ny = (dx / len) * 28 * px;
              return (
                <>
                  <line x1={sx(ax)} y1={sy(ay)} x2={sx(bx)} y2={sy(by)} stroke={LINE_COLOR} strokeWidth={stroke * 1.8} />
                  <line x1={mx} y1={my} x2={mx + nx} y2={my + ny} stroke={LINE_COLOR} strokeWidth={stroke * 1.4} markerEnd="url(#fc-arrow)" />
                </>
              );
            })()}
            <defs>
              <marker id="fc-arrow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
                <path d="M0,0 L10,5 L0,10 z" fill={LINE_COLOR} />
              </marker>
            </defs>
            {linePts.map(([x, y], i) => (
              <g key={i}>
                <circle
                  cx={sx(x)}
                  cy={sy(y)}
                  r={hs * 0.9}
                  fill="#141518"
                  stroke={LINE_COLOR}
                  strokeWidth={stroke}
                  style={{ cursor: mode === "line" ? "grab" : "default" }}
                  pointerEvents={mode === "line" ? "all" : "none"}
                  onPointerDown={(e) => down(e, { kind: "lineEnd", index: i })}
                />
                <text x={sx(x) + hs} y={sy(y) - hs * 0.4} className="box-label" fill={LINE_COLOR} fontSize={font} strokeWidth={3 * px} pointerEvents="none">
                  {i + 1}
                </text>
              </g>
            ))}
          </g>
        )}
        {(p.objects ?? []).map((o) => {
          const st = STATE_STYLE[o.state];
          const box = draft?.id === o.id ? draft.box : o.box;
          const sel = p.selectedId === o.id;
          const [x1, y1, x2, y2] = box;
          return (
            <g key={o.id} opacity={o.state === "rejected" && !sel ? 0.55 : 1}>
              {o.mask && o.mask.length > 0 && p.showMasks !== false && draft?.id !== o.id && (
                <path
                  d={o.mask.map((ring) => ring.reduce((acc, v, i) => acc + (i % 2 === 0 ? `${i === 0 ? "M" : "L"}${sx(v)},` : `${sy(v)} `), "") + "Z").join(" ")}
                  fill={st.color}
                  fillOpacity={sel ? 0.4 : 0.28}
                  fillRule="evenodd"
                  stroke={st.color}
                  strokeWidth={stroke * 0.6}
                  pointerEvents="none"
                />
              )}
              {o.originalBox && (o.state === "corrected" || sel) && o.originalBox.some((v, i) => Math.abs(v - box[i]) > 0.001) && (
                <g>
                  <rect
                    x={sx(o.originalBox[0])}
                    y={sy(o.originalBox[1])}
                    width={sx(o.originalBox[2] - o.originalBox[0])}
                    height={sy(o.originalBox[3] - o.originalBox[1])}
                    fill="none"
                    stroke="#ffffff"
                    strokeOpacity={0.75}
                    strokeWidth={stroke * 0.7}
                    strokeDasharray="4 4"
                  />
                  <text x={sx(o.originalBox[0]) + 4} y={sy(o.originalBox[3]) - 6} className="box-label" fill="#ffffff" fontSize={font * 0.9} strokeWidth={3 * px}>
                    {partText(lang, o.fromDetector ? "fc.originalDetector" : "fc.original")}
                  </text>
                </g>
              )}
              <rect
                x={sx(x1)}
                y={sy(y1)}
                width={sx(x2 - x1)}
                height={sy(y2 - y1)}
                fill={sel ? "rgba(255,255,255,0.06)" : "transparent"}
                stroke={st.color}
                strokeWidth={sel ? stroke * 1.6 : stroke}
                strokeDasharray={st.dash || undefined}
                style={{ cursor: editable ? "move" : "pointer" }}
                onPointerDown={(e) => {
                  if (mode !== "select") return;
                  p.onSelect?.(o.id);
                  if (editable && o.state !== "rejected") down(e, { kind: "move", id: o.id, start: point(e), orig: o.box });
                  else e.stopPropagation();
                }}
              />
              <text x={sx(x1) + 2} y={Math.max(sy(y1) - 6 * px, font)} className="box-label" fill={st.color} fontSize={font} strokeWidth={3 * px}>
                {st.glyph} {o.label} · {stateWord(o.state, lang)}
              </text>
              {sel &&
                editable &&
                o.state !== "rejected" &&
                HANDLES.map((h) => {
                  const [hx, hy] = handlePos(box, h);
                  return (
                    <rect
                      key={h}
                      x={sx(hx) - hs / 2}
                      y={sy(hy) - hs / 2}
                      width={hs}
                      height={hs}
                      fill="#141518"
                      stroke={st.color}
                      strokeWidth={stroke}
                      style={{ cursor: `${h}-resize` }}
                      onPointerDown={(e) => down(e, { kind: "handle", id: o.id, handle: h, orig: o.box })}
                    />
                  );
                })}
            </g>
          );
        })}
        {(p.suggestions ?? []).map((g) => (
          <g key={g.id} pointerEvents="none">
            <rect
              x={sx(g.box[0])}
              y={sy(g.box[1])}
              width={sx(g.box[2] - g.box[0])}
              height={sy(g.box[3] - g.box[1])}
              fill="rgba(180,140,255,0.08)"
              stroke={SUGGESTION_COLOR}
              strokeWidth={stroke * 1.3}
              strokeDasharray={`${6 * px} ${4 * px}`}
            />
            <text x={sx(g.box[0]) + 2} y={Math.min(sy(g.box[3]) + font + 2 * px, H - 4 * px)} className="box-label" fill={SUGGESTION_COLOR} fontSize={font} strokeWidth={3 * px}>
              {g.label}
            </text>
          </g>
        ))}
        {drawBox && (
          <rect
            x={sx(Math.min(drawBox[0], drawBox[2]))}
            y={sy(Math.min(drawBox[1], drawBox[3]))}
            width={sx(Math.abs(drawBox[2] - drawBox[0]))}
            height={sy(Math.abs(drawBox[3] - drawBox[1]))}
            fill="rgba(108,182,255,0.12)"
            stroke="#6cb6ff"
            strokeWidth={stroke}
          />
        )}
      </svg>
      {p.hud && <div className="frame-hud">{p.hud}</div>}
    </div>
  );
}
