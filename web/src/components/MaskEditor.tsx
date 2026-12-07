import { Brush, Eraser, PenTool, Redo2, Save, Scissors, Trash2, Undo2, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useP } from "../i18n.parts";
import type { Box } from "../types";

type Tool = "brush" | "eraser" | "poly" | "cut";
type Pt = [number, number];

interface Props {
  src: string;
  width: number;
  height: number;
  alt: string;
  box: Box;
  mask: number[][] | null;
  color: string;
  label: string;
  saving: boolean;
  onSave: (pngBase64: string) => void;
  onCancel: () => void;
}

/** Pixel rectangle [x0, y0, x1, y1) of a normalised box; the same rule as masks.box_region on the server, so the PNG
 * sent back has exactly the size the server expects. */
export function boxRegion(box: Box, w: number, h: number): [number, number, number, number] {
  const x0 = Math.max(0, Math.floor(box[0] * w));
  const y0 = Math.max(0, Math.floor(box[1] * h));
  const x1 = Math.min(w, Math.ceil(box[2] * w));
  const y1 = Math.min(h, Math.ceil(box[3] * h));
  return [x0, y0, Math.max(x0 + 1, x1), Math.max(y0 + 1, y1)];
}

const HISTORY_BYTES = 256 * 1024 * 1024; // undo snapshots of the box region; the oldest go first past this
const SIZES = { min: 2, max: 120, step: 2 };

/**
 * Hand editing of one object's mask inside its box: brush, eraser, polygon (add) and polygon (cut), own undo/redo.
 * The mask lives in a canvas the size of the box region at the frame's full resolution; painting outside the box
 * does nothing. Saving sends the canvas as a PNG (painted pixels opaque).
 */
export function MaskEditor(p: Props) {
  const t = useP();
  const W = p.width;
  const H = p.height;
  const [x0, y0, x1, y1] = boxRegion(p.box, W, H);
  const cw = x1 - x0;
  const ch = y1 - y0;
  const canvas = useRef<HTMLCanvasElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const undoStack = useRef<ImageData[]>([]);
  const redoStack = useRef<ImageData[]>([]);
  const stroke = useRef<Pt | null>(null);
  const [tool, setTool] = useState<Tool>("brush");
  const [size, setSize] = useState(18); // screen pixels
  const [px, setPx] = useState(W / 900); // frame pixels per screen pixel
  const [cursor, setCursor] = useState<Pt | null>(null);
  const [poly, setPoly] = useState<Pt[]>([]);
  const [hist, setHist] = useState({ undo: 0, redo: 0 });
  const [dirty, setDirty] = useState(false);
  const [escArmed, setEscArmed] = useState(false);

  const ctx = useCallback(() => canvas.current?.getContext("2d", { willReadFrequently: true }) ?? null, []);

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

  // The existing mask (even-odd rings, as stored) is the starting point.
  useEffect(() => {
    const c = ctx();
    if (!c) return;
    c.clearRect(0, 0, cw, ch);
    if (!p.mask?.length) return;
    // Ring vertices sit on pixel indices (OpenCV contours) while the canvas fills continuous geometry: shift by half
    // a pixel and also stroke a 1-px outline, so the boundary pixels come back fully painted, as cv2.fillPoly paints
    // them. Without this every open-and-save shrank the mask by 2-3%.
    const path = new Path2D();
    for (const ring of p.mask) {
      for (let i = 0; i + 1 < ring.length; i += 2) {
        const x = ring[i] * W - x0 + 0.5;
        const y = ring[i + 1] * H - y0 + 0.5;
        if (i === 0) path.moveTo(x, y);
        else path.lineTo(x, y);
      }
      path.closePath();
    }
    c.fillStyle = p.color;
    c.strokeStyle = p.color;
    c.lineWidth = 1;
    c.fill(path, "evenodd");
    c.stroke(path);
    // Opened once per object: later prop updates (a frame reload) must not wipe the edits.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function snapshot() {
    const c = ctx();
    if (!c) return;
    undoStack.current.push(c.getImageData(0, 0, cw, ch));
    while (undoStack.current.length > 1 && undoStack.current.length * cw * ch * 4 > HISTORY_BYTES) undoStack.current.shift();
    redoStack.current = [];
    setHist({ undo: undoStack.current.length, redo: 0 });
  }

  function restore(from: ImageData[], to: ImageData[]) {
    const c = ctx();
    const img = from.pop();
    if (!c || !img) return;
    to.push(c.getImageData(0, 0, cw, ch));
    c.putImageData(img, 0, 0);
    setHist({ undo: undoStack.current.length, redo: redoStack.current.length });
    setDirty(true);
  }
  const undo = () => (poly.length ? setPoly((v) => v.slice(0, -1)) : restore(undoStack.current, redoStack.current));
  const redo = () => restore(redoStack.current, undoStack.current);

  function paint(erase: boolean, draw: (c: CanvasRenderingContext2D) => void) {
    const c = ctx();
    if (!c) return;
    c.save();
    c.globalCompositeOperation = erase ? "destination-out" : "source-over";
    c.fillStyle = p.color;
    c.strokeStyle = p.color;
    c.translate(-x0, -y0);
    draw(c);
    c.restore();
  }

  const width = () => Math.max(1, size * px);

  function dab(a: Pt, b: Pt) {
    paint(tool === "eraser", (c) => {
      c.lineWidth = width();
      c.lineCap = "round";
      c.lineJoin = "round";
      c.beginPath();
      c.moveTo(a[0], a[1]);
      c.lineTo(b[0], b[1]);
      c.stroke();
      c.beginPath();
      c.arc(b[0], b[1], width() / 2, 0, Math.PI * 2);
      c.fill();
    });
  }

  function closePoly(points: Pt[], cut: boolean) {
    const pts = points.filter((q, i) => i === 0 || Math.hypot(q[0] - points[i - 1][0], q[1] - points[i - 1][1]) > 0.5);
    setPoly([]);
    if (pts.length < 3) return;
    snapshot();
    paint(cut, (c) => {
      c.beginPath();
      pts.forEach(([x, y], i) => (i === 0 ? c.moveTo(x, y) : c.lineTo(x, y)));
      c.closePath();
      c.fill();
    });
    setDirty(true);
  }

  function point(e: React.PointerEvent | React.MouseEvent): Pt {
    const r = svg.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
  }

  function onDown(e: React.PointerEvent) {
    if (e.button !== 0) return;
    // The second press of a double-click: the double-click itself closes the polygon, no extra point.
    if (e.detail >= 2 && (tool === "poly" || tool === "cut")) return;
    const pt = point(e);
    setEscArmed(false);
    if (tool === "brush" || tool === "eraser") {
      svg.current?.setPointerCapture(e.pointerId);
      snapshot();
      stroke.current = pt;
      dab(pt, pt);
      return;
    }
    const first = poly[0];
    if (first && poly.length >= 3 && Math.hypot(pt[0] - first[0], pt[1] - first[1]) < 10 * px) closePoly(poly, tool === "cut");
    else setPoly((v) => [...v, pt]);
  }

  function onMove(e: React.PointerEvent) {
    const pt = point(e);
    setCursor(pt);
    if (stroke.current) {
      dab(stroke.current, pt);
      stroke.current = pt;
    }
  }

  function onUp() {
    if (stroke.current) setDirty(true);
    stroke.current = null;
  }

  function save() {
    if (p.saving) return;
    let changed = dirty;
    if (poly.length >= 3) {
      closePoly(poly, tool === "cut"); // a polygon still being drawn is part of what the user sees: keep it
      changed = true;
    }
    if (!changed) {
      p.onCancel(); // nothing to save: no request, no revision
      return;
    }
    const data = canvas.current?.toDataURL("image/png");
    if (data) p.onSave(data.slice(data.indexOf(",") + 1));
  }

  function clear() {
    const c = ctx();
    if (!c) return;
    snapshot();
    c.clearRect(0, 0, cw, ch);
    setDirty(true);
  }

  // The editor owns the keyboard while it is open (Validate's own keys are off).
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const el = e.target as HTMLElement;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName) && e.key !== "Escape") return;
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && (k === "z" || k === "y")) {
        e.preventDefault();
        if (k === "y" || e.shiftKey) redo();
        else undo();
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tools: Record<string, Tool> = { "1": "brush", "2": "eraser", "3": "poly", "4": "cut" };
      if (tools[k]) {
        setTool(tools[k]);
        setPoly([]);
      } else if (k === "[") setSize((v) => Math.max(SIZES.min, v - SIZES.step));
      else if (k === "]") setSize((v) => Math.min(SIZES.max, v + SIZES.step));
      else if (k === "backspace" && poly.length) setPoly((v) => v.slice(0, -1));
      else if (k === "enter") {
        e.preventDefault();
        if (poly.length >= 3) closePoly(poly, tool === "cut");
        else save();
      } else if (k === "escape") {
        if (poly.length) setPoly([]);
        else if (!dirty || escArmed) p.onCancel();
        else setEscArmed(true);
      } else return;
      e.preventDefault();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const toolButtons: { id: Tool; icon: React.ReactNode; key: string }[] = [
    { id: "brush", icon: <Brush size={15} aria-hidden />, key: "1" },
    { id: "eraser", icon: <Eraser size={15} aria-hidden />, key: "2" },
    { id: "poly", icon: <PenTool size={15} aria-hidden />, key: "3" },
    { id: "cut", icon: <Scissors size={15} aria-hidden />, key: "4" },
  ];
  const sx = (v: number) => `${(v / W) * 100}%`;
  const sy = (v: number) => `${(v / H) * 100}%`;
  const brushTool = tool === "brush" || tool === "eraser";

  return (
    <div className="mask-editor">
      <div className="mask-toolbar" role="toolbar" aria-label={t("me.toolbar")}>
        <div className="mask-tools">
          {toolButtons.map((b) => (
            <button
              key={b.id}
              className={`btn sm${tool === b.id ? " active" : ""}`}
              aria-pressed={tool === b.id}
              onClick={() => {
                setTool(b.id);
                setPoly([]);
              }}
            >
              {b.icon} {t(`me.${b.id}`)} <span className="kbd">{b.key}</span>
            </button>
          ))}
        </div>
        <label className="mask-size">
          <span>{t("me.size")}</span>
          <input type="range" min={SIZES.min} max={SIZES.max} step={SIZES.step} value={size} onChange={(e) => setSize(Number(e.target.value))} disabled={!brushTool} />
          <span className="mono">{Math.round(width())} px</span>
        </label>
        <div className="mask-tools">
          <button className="btn sm ghost" onClick={undo} disabled={!hist.undo && !poly.length} title="Ctrl+Z">
            <Undo2 size={15} aria-hidden /> {t("me.undo")}
          </button>
          <button className="btn sm ghost" onClick={redo} disabled={!hist.redo} title="Ctrl+Shift+Z">
            <Redo2 size={15} aria-hidden /> {t("me.redo")}
          </button>
          <button className="btn sm ghost" onClick={clear}>
            <Trash2 size={15} aria-hidden /> {t("me.clear")}
          </button>
        </div>
        <div className="mask-tools mask-actions">
          <button className="btn sm ghost" onClick={p.onCancel} disabled={p.saving}>
            <X size={15} aria-hidden /> {t("me.cancel")} <span className="kbd">Esc</span>
          </button>
          <button className="btn sm primary" onClick={save} disabled={p.saving}>
            <Save size={15} aria-hidden /> {p.saving ? t("me.saving") : t("me.save")} <span className="kbd">Enter</span>
          </button>
        </div>
      </div>
      <div className="frame-stage">
        <img src={p.src} alt={p.alt} width={W} height={H} draggable={false} />
        <canvas
          ref={canvas}
          width={cw}
          height={ch}
          className="mask-canvas"
          role="img"
          aria-label={t("me.canvas", { label: p.label })}
          style={{ left: sx(x0), top: sy(y0), width: sx(cw), height: sy(ch) }}
        />
        <svg
          ref={svg}
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
          onPointerCancel={onUp}
          onPointerLeave={() => setCursor(null)}
          onDoubleClick={() => !brushTool && poly.length >= 3 && closePoly(poly, tool === "cut")}
          style={{ cursor: brushTool ? "none" : "crosshair" }}
        >
          <path d={`M0,0H${W}V${H}H0Z M${x0},${y0}V${y1}H${x1}V${y0}Z`} fill="rgba(5,6,8,0.55)" fillRule="evenodd" pointerEvents="none" />
          <rect x={x0} y={y0} width={cw} height={ch} fill="none" stroke={p.color} strokeWidth={2 * px} strokeDasharray={`${8 * px} ${5 * px}`} pointerEvents="none" />
          {poly.length > 0 && (
            <g pointerEvents="none">
              <polyline
                points={[...poly, ...(cursor ? [cursor] : [])].map(([x, y]) => `${x},${y}`).join(" ")}
                fill={tool === "cut" ? "rgba(255,107,94,0.18)" : "rgba(255,255,255,0.14)"}
                stroke={tool === "cut" ? "#ff6b5e" : "#ffffff"}
                strokeWidth={2 * px}
              />
              {poly.map(([x, y], i) => (
                <circle key={i} cx={x} cy={y} r={(i === 0 ? 6 : 3.5) * px} fill="#141518" stroke={tool === "cut" ? "#ff6b5e" : "#ffffff"} strokeWidth={2 * px} />
              ))}
            </g>
          )}
          {brushTool && cursor && (
            <g pointerEvents="none">
              <circle cx={cursor[0]} cy={cursor[1]} r={width() / 2} fill="none" stroke="#0b0c0e" strokeWidth={3 * px} />
              <circle cx={cursor[0]} cy={cursor[1]} r={width() / 2} fill="none" stroke={tool === "eraser" ? "#ff6b5e" : "#ffffff"} strokeWidth={1.4 * px} />
            </g>
          )}
        </svg>
        <div className="frame-hud">
          <span className="hud-chip">{t("me.editing", { label: p.label })}</span>
        </div>
      </div>
      <p className="muted mask-hint" role="status">
        {escArmed ? t("me.escAgain") : brushTool ? t("me.hintBrush") : t("me.hintPoly")}
      </p>
    </div>
  );
}
