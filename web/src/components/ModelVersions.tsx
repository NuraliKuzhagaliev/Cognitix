import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  api,
  type DriftInfo,
  type DriftPoint,
  type PackageGate,
  type RegistryInfo,
} from "../api";
import { useLocale, useP } from "../i18n.parts";
import { useWs } from "./context";

/** Deploy: every package version (the model behind it, where it runs, where it failed) and the share of frames the
 * model was unsure of on the devices, per day and version: a rising share is the first sign the scene has drifted
 * away from what the model learned. */

const CURRENT = "#338ced"; // the version devices run now (dataviz dark slot 1, validated on --surface)
const OTHER = "#868b93"; // older versions: context, in the faint text gray
const POLL_MS = 60_000;

export function ModelVersions({ refreshKey }: { refreshKey?: string }) {
  const t = useP();
  const locale = useLocale();
  const pid = useWs().project.id;
  const [reg, setReg] = useState<RegistryInfo | null>(null);
  const [drift, setDrift] = useState<DriftInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [releasing, setReleasing] = useState<string | null>(null);
  const [releaseError, setReleaseError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      // The registry is shown even when the drift numbers fail to load, and the other way round.
      const [r, d] = await Promise.allSettled([
        api.registry(pid),
        api.drift(pid, 30),
      ]);
      if (r.status === "fulfilled") setReg(r.value);
      if (d.status === "fulfilled") setDrift(d.value);
      const failed = [r, d].find(
        (x): x is PromiseRejectedResult => x.status === "rejected",
      );
      if (failed) throw failed.reason;
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  }, [pid]);

  useEffect(() => {
    void load();
    const id = window.setInterval(() => {
      if (!document.hidden) void load();
    }, POLL_MS);
    return () => window.clearInterval(id);
  }, [load, refreshKey]);

  const release = async (version: string) => {
    if (!window.confirm(t("versions.releaseConfirm", { version }))) return;
    setReleasing(version);
    setReleaseError(null);
    try {
      await api.releasePackage(pid, version);
    } catch (e) {
      setReleaseError(t("versions.releaseFailed", { version, error: e instanceof ApiError ? e.message : String(e) }));
    } finally {
      setReleasing(null);
      await load(); // what the server says now, whether the release went through or not
    }
  };

  if (!reg) return error ? <div className="notice warn">{error}</div> : null;
  if (reg.versions.length === 0) return null;
  const newest = reg.versions[0]?.version ?? null;
  const current = reg.target ?? newest;
  // A held package older than the version devices follow is superseded: releasing it would change nothing.
  const currentAt = reg.versions.find((v) => v.version === current)?.created_at ?? 0;
  const pct = (v: number | null | undefined) =>
    v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`;
  const metricName =
    reg.metric === "map50_95"
      ? "mAP50-95"
      : reg.metric === "miou"
        ? "mIoU"
        : t("versions.balAcc");

  return (
    <section className="card card-pad stack" aria-labelledby="versions-h">
      <h2 id="versions-h" style={{ fontSize: 20 }}>
        {t("versions.title")}
      </h2>
      <p className="muted" style={{ margin: 0, fontSize: 14 }}>
        {t("versions.about")}
      </p>
      {error && (
        <div className="notice warn" role="alert">
          {t("versions.stale", { error })}
        </div>
      )}
      <div style={{ overflowX: "auto" }}>
        <table
          className="cls-table versions-table"
          style={{ display: "table", width: "100%" }}
        >
          <thead>
            <tr>
              <th scope="col" style={{ textAlign: "left" }}>
                {t("versions.colVersion")}
              </th>
              <th
                scope="col"
                className="wide-only"
                style={{ textAlign: "left" }}
              >
                {t("versions.colModel")}
              </th>
              <th scope="col" className="wide-only">
                {t("versions.colDataset")}
              </th>
              <th scope="col" className="wide-only">{metricName}</th>
              <th scope="col" className="wide-only">
                {t("versions.colMs")}
              </th>
              <th scope="col" style={{ textAlign: "left" }}>
                {t("versions.colDevices")}
              </th>
              <th scope="col">{t("versions.colUnsure")}</th>
            </tr>
          </thead>
          <tbody>
            {reg.versions.map((v) => (
              <tr key={v.version}>
                <th scope="row" className="mono">
                  {v.version}
                  {v.version === current && (
                    <span className="pill ok" style={{ marginLeft: 6 }}>
                      {t("versions.current")}
                    </span>
                  )}
                  {v.gate?.status === "held" && (
                    <span className="pill warn" style={{ marginLeft: 6 }}>
                      {t("versions.held")}
                    </span>
                  )}
                  {v.gate?.status === "released" && (
                    <span className="pill" style={{ marginLeft: 6 }}>
                      {t("versions.released")}
                    </span>
                  )}
                </th>
                <td className="wide-only" style={{ textAlign: "left" }}>
                  <span className="mono">
                    {v.arch ?? "?"}
                    {v.imgsz ? ` · ${v.imgsz}` : ""}
                  </span>
                  <span className="faint"> · {v.model.toUpperCase()}</span>
                  <div className="faint" style={{ fontSize: 12 }}>
                    {new Date(v.created_at * 1000).toLocaleString(locale)}
                    {!v.downloadable && ` · ${t("versions.deleted")}`}
                  </div>
                </td>
                <td className="mono wide-only">v{v.dataset_version ?? "?"}</td>
                <td className="mono wide-only">
                  {v.score === null ? "—" : v.score.toFixed(3)}
                </td>
                <td className="mono wide-only">
                  {v.mean_ms === null ? "—" : v.mean_ms.toFixed(1)}
                </td>
                <td style={{ textAlign: "left", fontSize: 13 }}>
                  {v.running_on.length > 0 ? (
                    v.running_on.join(", ")
                  ) : (
                    <span className="faint">—</span>
                  )}
                  {v.failed_on.length > 0 && (
                    <div style={{ color: "var(--danger)", fontSize: 12 }}>
                      {t("versions.failedOn", {
                        names: v.failed_on.join(", "),
                      })}
                    </div>
                  )}
                </td>
                <td className="mono">{v.field ? pct(v.field.share) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {releaseError && (
        <div className="notice warn" role="alert">
          {releaseError}
        </div>
      )}
      {reg.versions
        .filter((v) => v.gate?.status === "held" && (v.version === current || v.created_at > currentAt))
        .map((v) => (
          <div key={v.version} className="notice warn row wrap" style={{ gap: 10, alignItems: "center" }}>
            <span style={{ flex: "1 1 280px" }}>
              {t(v.version === current ? "versions.heldPinned" : "versions.heldWhy", {
                version: v.version,
                why: gateText(v.gate as PackageGate, t),
              })}
            </span>
            {v.version !== current && (
              <button
                type="button"
                className="btn"
                disabled={releasing !== null}
                onClick={() => void release(v.version)}
              >
                {releasing === v.version ? t("versions.releasing") : t("versions.release", { version: v.version })}
              </button>
            )}
          </div>
        ))}
      <p className="faint" style={{ margin: 0, fontSize: 13 }}>
        {t("versions.scoreNote", { metric: metricName })} {t("versions.gateNote")}
      </p>
      {drift && <DriftChart drift={drift} current={current} pct={pct} />}
    </section>
  );
}

const METRIC_LABEL: Record<string, Parameters<ReturnType<typeof useP>>[0]> = {
  map50: "versions.mMap50",
  precision: "versions.mPrecision",
  recall: "versions.mRecall",
  balanced_accuracy: "versions.mBalanced",
  miou: "versions.mMiou",
};

/** Why the gate held a package, in the reader's language, with the numbers it compared. */
function gateText(g: PackageGate, t: ReturnType<typeof useP>): string {
  const against = g.against ?? "?";
  if (g.code === "worse") {
    const keys = Object.keys(g.candidate ?? {}).filter((k) => k !== "images" && k !== "objects" && k !== "model");
    const nums = keys
      .map((k) => {
        const a = g.candidate?.[k];
        const b = g.current?.[k];
        const label = METRIC_LABEL[k] ? t(METRIC_LABEL[k]) : k;
        return typeof a === "number" && typeof b === "number" ? `${label} ${a.toFixed(3)} / ${b.toFixed(3)}` : null;
      })
      .filter(Boolean)
      .join(", ");
    return t("versions.gateWorse", { against, frames: g.images ?? "?", nums });
  }
  const key = {
    classes_changed: "versions.gateClasses",
    no_dataset: "versions.gateNoDataset",
    no_boxes: "versions.gateNoBoxes",
    not_comparable: "versions.gateNotComparable",
    no_score: "versions.gateNoScore",
    no_baseline: "versions.gateNoBaseline",
  }[g.code as string];
  return key ? t(key as Parameters<typeof t>[0], { against }) : g.reason;
}

const H = 220;
const PAD = { l: 44, r: 64, t: 14, b: 30 };

function DriftChart({
  drift,
  current,
  pct,
}: {
  drift: DriftInfo;
  current: string | null;
  pct: (v: number | null) => string;
}) {
  const t = useP();
  const locale = useLocale();
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  const [hover, setHover] = useState<number | null>(null);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) =>
      setWidth(Math.max(280, Math.round(e.contentRect.width))),
    );
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  if (drift.points.length === 0) {
    return (
      <div className="stack" style={{ gap: 6 }}>
        <h3 style={{ fontSize: 16, margin: 0 }}>
          {t("versions.driftTitle", { days: drift.days })}
        </h3>
        <p className="faint" style={{ margin: 0 }}>
          {t("versions.driftEmpty")}
        </p>
      </div>
    );
  }

  const days = dayRange(drift.points.map((p) => p.day).sort()[0], drift.today);
  const versions = [...new Set(drift.points.map((p) => p.version))].sort(
    cmpVersion,
  );
  const top = niceTop(Math.max(...drift.points.map((p) => p.share ?? 0)));
  const plotW = width - PAD.l - PAD.r;
  const plotH = H - PAD.t - PAD.b;
  const x = (i: number) =>
    PAD.l + (days.length === 1 ? plotW / 2 : (i / (days.length - 1)) * plotW);
  const y = (share: number) => PAD.t + plotH - (share / top) * plotH;
  const byVersion = new Map<string, DriftPoint[]>(
    versions.map((v) => [v, drift.points.filter((p) => p.version === v)]),
  );
  const colorOf = (v: string) => (v === current ? CURRENT : OTHER);
  const ticks = [0, top / 2, top];
  const labelEvery = Math.max(
    1,
    Math.ceil(days.length / Math.max(2, Math.floor(plotW / 70))),
  );
  const fmtDay = (d: string) =>
    new Date(`${d}T12:00:00`).toLocaleDateString(locale, {
      day: "numeric",
      month: "short",
    });

  // Up to 4 versions: names at each line's last point, nudged apart and kept inside the plot. More: a legend.
  const legend = versions.length > MAX_END_LABELS;
  const ends = legend
    ? []
    : versions
        .map((v) => {
          const pts = byVersion.get(v) ?? [];
          const last = pts[pts.length - 1];
          return { v, x: x(days.indexOf(last.day)), y: y(last.share ?? 0) };
        })
        .sort((a, b) => b.y - a.y);
  for (let i = 1; i < ends.length; i++) {
    if (
      ends[i - 1].y - ends[i].y < 14 &&
      Math.abs(ends[i].x - ends[i - 1].x) < 70
    )
      ends[i].y = ends[i - 1].y - 14;
  }
  // Labels pushed up past the top come back down, below the one before them (4 labels fit the plot height).
  for (let i = ends.length - 1; i >= 0; i--) {
    const above = i < ends.length - 1 ? ends[i + 1].y : null;
    ends[i].y = Math.max(ends[i].y, PAD.t + 8);
    if (above !== null && Math.abs(ends[i].x - ends[i + 1].x) < 70)
      ends[i].y = Math.max(ends[i].y, above + 14);
  }
  const move = (h: number | null) =>
    setHover(h === null ? null : Math.min(days.length - 1, Math.max(0, h)));
  const hoverText =
    hover === null
      ? ""
      : `${fmtDay(days[hover])}: ` +
        versions
          .map((v) => {
            const p = drift.points.find(
              (q) => q.day === days[hover] && q.version === v,
            );
            return p ? `${v} ${pct(p.share)}` : null;
          })
          .filter(Boolean)
          .join(", ");

  const pick = (clientX: number) => {
    const rect = box.current?.getBoundingClientRect();
    if (!rect) return;
    const px = clientX - rect.left;
    let best = 0;
    days.forEach((_, i) => {
      if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) best = i;
    });
    setHover(best);
  };
  const hoverDay = hover === null ? null : days[hover];

  return (
    <div className="stack" style={{ gap: 6 }}>
      <h3 style={{ fontSize: 16, margin: 0 }}>
        {t("versions.driftTitle", { days: drift.days })}
      </h3>
      <div
        ref={box}
        style={{ position: "relative" }}
        tabIndex={0}
        role="group"
        aria-label={t("versions.driftAria")}
        onPointerMove={(e) => pick(e.clientX)}
        onPointerLeave={() => setHover(null)}
        onFocus={() => setHover(days.length - 1)}
        onBlur={() => setHover(null)}
        onKeyDown={(e) => {
          const go = {
            ArrowLeft: (hover ?? days.length) - 1,
            ArrowRight: (hover ?? -1) + 1,
            Home: 0,
            End: days.length - 1,
          }[e.key];
          if (go !== undefined) {
            e.preventDefault();
            move(go);
          }
        }}
      >
        <svg width={width} height={H} aria-hidden style={{ display: "block" }}>
          {ticks.map((v) => (
            <g key={v}>
              <line
                x1={PAD.l}
                x2={PAD.l + plotW}
                y1={y(v)}
                y2={y(v)}
                stroke={v === 0 ? "#474747" : "#303030"}
                strokeWidth={1}
              />
              <text
                x={PAD.l - 6}
                y={y(v) + 4}
                textAnchor="end"
                fontSize={11}
                fill="var(--text-faint)"
              >
                {`${(v * 100).toFixed(Number.isInteger(Math.round(v * 1e6) / 1e4) ? 0 : 1)}%`}
              </text>
            </g>
          ))}
          {days.map((d, i) =>
            i % labelEvery === 0 || i === days.length - 1 ? (
              <text
                key={d}
                x={x(i)}
                y={H - 8}
                textAnchor="middle"
                fontSize={11}
                fill="var(--text-faint)"
              >
                {fmtDay(d)}
              </text>
            ) : null,
          )}
          {hoverDay !== null && hover !== null && (
            <line
              x1={x(hover)}
              x2={x(hover)}
              y1={PAD.t}
              y2={PAD.t + plotH}
              stroke="var(--border-strong)"
              strokeWidth={1}
            />
          )}
          {versions
            .slice()
            .sort((a, b) => Number(a === current) - Number(b === current)) // the current version on top
            .map((v) => {
              const pts = byVersion.get(v) ?? [];
              const path = pts
                .map(
                  (p, i) =>
                    `${i ? "L" : "M"}${x(days.indexOf(p.day))},${y(p.share ?? 0)}`,
                )
                .join(" ");
              return (
                <g key={v}>
                  {pts.length > 1 && (
                    <path
                      d={path}
                      fill="none"
                      stroke={colorOf(v)}
                      strokeWidth={2}
                      strokeLinejoin="round"
                    />
                  )}
                  {pts.map((p) => (
                    <circle
                      key={p.day}
                      cx={x(days.indexOf(p.day))}
                      cy={y(p.share ?? 0)}
                      r={4.5}
                      fill={colorOf(v)}
                      stroke="var(--surface)"
                      strokeWidth={2}
                    />
                  ))}
                </g>
              );
            })}
          {ends.map((e) => (
            <text
              key={e.v}
              x={Math.min(e.x + 9, width - PAD.r + 4)}
              y={e.y + 4}
              fontSize={12}
              fill="var(--text-muted)"
              className="mono"
            >
              <title>{e.v}</title>
              {short(e.v)}
            </text>
          ))}
        </svg>
        <div className="sr-only" aria-live="polite">
          {hoverText}
        </div>
        {hoverDay !== null && hover !== null && (
          <div
            className="chart-tip"
            style={{
              left: Math.min(Math.max(8, x(hover) + 10), width - 200),
              top: PAD.t,
            }}
            aria-hidden
          >
            <div className="faint" style={{ fontSize: 12 }}>
              {fmtDay(hoverDay)}
            </div>
            {versions.map((v) => {
              const p = drift.points.find(
                (q) => q.day === hoverDay && q.version === v,
              );
              if (!p) return null;
              return (
                <div
                  key={v}
                  className="row"
                  style={{ gap: 6, alignItems: "center" }}
                >
                  <span
                    style={{
                      width: 12,
                      height: 2,
                      background: colorOf(v),
                      display: "inline-block",
                    }}
                    aria-hidden
                  />
                  <b className="mono">{pct(p.share)}</b>
                  <span className="faint mono" style={{ fontSize: 12 }}>
                    {v} ·{" "}
                    {t("versions.ofFrames", {
                      n: p.samples.toLocaleString(locale),
                    })}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
      {legend && (
        <div className="row wrap" style={{ gap: 12, fontSize: 13 }}>
          {versions.map((v) => (
            <span
              key={v}
              className="row"
              style={{ gap: 6, alignItems: "center" }}
            >
              <span
                style={{
                  width: 14,
                  height: 2,
                  background: colorOf(v),
                  display: "inline-block",
                }}
                aria-hidden
              />
              <span className="mono faint">{v}</span>
            </span>
          ))}
        </div>
      )}
      <p className="faint" style={{ margin: 0, fontSize: 13, fontVariantLigatures: "none" }}>
        {t(
          drift.bands.length > 1
            ? "versions.driftNoteMixed"
            : "versions.driftNote",
          { bands: drift.bands.map((b) => b.replace(":", "–")).join(", ") },
        )}
      </p>
      <details>
        <summary className="faint" style={{ fontSize: 13 }}>
          {t("versions.asTable")}
        </summary>
        <div style={{ overflowX: "auto" }}>
          <table
            className="cls-table versions-table"
            style={{ display: "table", width: "100%", marginTop: 6 }}
          >
            <thead>
              <tr>
                <th scope="col" style={{ textAlign: "left" }}>
                  {t("versions.colDay")}
                </th>
                <th scope="col" style={{ textAlign: "left" }}>
                  {t("versions.colVersion")}
                </th>
                <th scope="col">{t("versions.colFrames")}</th>
                <th scope="col">{t("versions.colUnsureN")}</th>
                <th scope="col">{t("versions.colUnsure")}</th>
              </tr>
            </thead>
            <tbody>
              {drift.points.map((p) => (
                <tr key={`${p.day}-${p.version}`}>
                  <td style={{ textAlign: "left" }}>{fmtDay(p.day)}</td>
                  <td className="mono" style={{ textAlign: "left" }}>
                    {p.version}
                  </td>
                  <td className="mono">{p.samples.toLocaleString(locale)}</td>
                  <td className="mono">{p.unsure.toLocaleString(locale)}</td>
                  <td className="mono">{pct(p.share)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

const MAX_END_LABELS = 4;

function short(v: string): string {
  return v.length > 8 ? `${v.slice(0, 7)}…` : v; // PAD.r holds about 8 monospace characters
}

function dayRange(first: string, last: string): string[] {
  const out: string[] = [];
  const d = new Date(`${first}T12:00:00`);
  const end = new Date(`${last < first ? first : last}T12:00:00`);
  while (d <= end && out.length < 400) {
    out.push(
      `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`,
    );
    d.setDate(d.getDate() + 1);
  }
  return out;
}

function niceTop(max: number): number {
  if (max <= 0) return 0.1;
  for (const step of [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1])
    if (max <= step) return step;
  return 1;
}

function cmpVersion(a: string, b: string): number {
  const pa = a.split(".").map(Number);
  const pb = b.split(".").map(Number);
  for (let i = 0; i < 3; i++) if (pa[i] !== pb[i]) return pa[i] - pb[i];
  return 0;
}
