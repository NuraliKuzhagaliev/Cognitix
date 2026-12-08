import { AlertTriangle, CheckCircle2, Info, Stethoscope } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api } from "../api";
import { type PartKey, type PartVars, useP } from "../i18n.parts";
import type { DatasetHealth, HealthCode, HealthFinding } from "../types";

/** Codes this bundle can word; a newer backend's other codes are left out rather than shown as keys. */
const KNOWN_CODES = new Set<HealthCode>(["small_train", "small_val", "rare_class", "imbalance", "class_missing_val",
  "no_empty", "mostly_empty", "tiny_boxes", "unreadable", "val_similar_video", "val_leak", "val_leak_few", "duplicates"]);

const AUG_NAMES = new Set(["mosaic", "close_mosaic", "hsv", "translate", "scale", "flip_lr", "flipud", "degrees", "mixup", "copy_paste",
  "random_resized_crop", "color_jitter", "crop", "brightness_contrast", "ultralytics_defaults"]);

function percent(x: unknown): string {
  return `${Math.round(Number(x) * 100)}%`;
}

/** The finding's sentence: class names in the project's language, shares as percent. */
function findingText(f: HealthFinding, t: (k: PartKey, v?: PartVars) => string, label: (c: string) => string,
                     task: DatasetHealth["task"]): string {
  const p = f.params;
  const names = (key: string) => ((p[key] as string[] | undefined) ?? []).map(label).join(", ");
  switch (f.code) {
    case "rare_class": {
      const counts = (p.counts as Record<string, number> | undefined) ?? {};
      return t("health.f.rare_class", {
        classes: Object.entries(counts).map(([c, n]) => `${label(c)} (${n})`).join(", "),
        min: String(p.min),
      });
    }
    case "imbalance":
      return t("health.f.imbalance", { most: label(String(p.most)), least: label(String(p.least)), ratio: String(p.ratio) });
    case "class_missing_val":
      return t("health.f.class_missing_val", { classes: names("classes") });
    case "mostly_empty":
      return t("health.f.mostly_empty", { share: percent(p.share) });
    case "tiny_boxes":
      return t(task === "segmentation" ? "health.f.tiny_regions" : p.tiling ? "health.f.tiny_boxes_tiles" : "health.f.tiny_boxes", {
        share: percent(p.share), px: String(p.px), imgsz: String(p.imgsz),
      });
    default:
      return t(`health.f.${f.code}` as PartKey, Object.fromEntries(Object.entries(p).map(([k, v]) => [k, String(v)])));
  }
}

/** The health check of the dataset version training will use, shown before training starts. */
export function DatasetHealthCard({ pid, version, labels, onValidate }: {
  pid: string;
  version: number;
  labels: Record<string, string | undefined>;
  onValidate: () => void;
}) {
  const t = useP();
  const [health, setHealth] = useState<DatasetHealth | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let live = true;
    setHealth(null);
    setError(null);
    api.datasetHealth(pid, version)
      .then((h) => live && setHealth(h))
      .catch((e: ApiError) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [pid, version, attempt]);

  const label = (c: string) => labels[c] ?? c;
  const known = health?.findings.filter((f) => KNOWN_CODES.has(f.code)) ?? [];
  const warns = known.filter((f) => f.level === "warn");
  const infos = known.filter((f) => f.level === "info");
  const leak = known.some((f) => f.code === "val_leak");
  const grouped = health?.summary.near_duplicates;
  return (
    <section className="card card-pad stack" aria-labelledby="health-title" aria-busy={!health && !error}>
      <div className="row wrap">
        <Stethoscope size={18} aria-hidden />
        <h2 id="health-title" className="section-title" style={{ margin: 0 }}>
          {t("health.title", { v: version })}
        </h2>
        <div className="spacer" />
        {health &&
          (warns.length ? (
            <span className="pill warn">{t("health.warnCount", { n: warns.length })}</span>
          ) : (
            <span className="pill ok">{t("health.ok")}</span>
          ))}
      </div>
      <p className="faint" style={{ margin: 0 }} role="status">
        {!health && !error ? t("health.loading") : ""}
      </p>
      {error && (
        <div className="notice error row wrap" role="alert">
          <span>{error}</span>
          <button className="btn sm" onClick={() => setAttempt((n) => n + 1)}>
            {t("health.retry")}
          </button>
        </div>
      )}
      {health && (
        <>
          {known.length > 0 ? (
            <ul className="health-list">
              {[...warns, ...infos].map((f) => (
                <li key={f.code} className={`health-item ${f.level}`}>
                  {f.level === "warn" ? <AlertTriangle size={16} aria-hidden className="icon" /> : <Info size={16} aria-hidden className="icon" />}
                  <span>
                    <span className="sr-only">{f.level === "warn" ? t("health.warn") : t("health.info")}: </span>
                    {findingText(f, t, label, health.task)}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              <CheckCircle2 size={16} aria-hidden style={{ verticalAlign: -3, color: "var(--ok)" }} /> {t("health.none")}
            </p>
          )}
          {leak &&
            (grouped === "could_not_separate" ? (
              <p className="faint" style={{ margin: 0, fontSize: 14 }}>{t("health.cannotSeparate")}</p>
            ) : grouped !== "kept_together" ? (
              <div className="row wrap">
                <span className="faint" style={{ fontSize: 14 }}>{t("health.rebuild")}</span>
                <button className="btn sm" onClick={onValidate}>
                  {t("train.toValidate")}
                </button>
              </div>
            ) : null)}
          <details className="plan-defaults">
            <summary>{t("health.details")}</summary>
            <div className="health-details">
              <div>
                <h3 className="health-sub">{health.task === "classification" ? t("health.perClassImages") : t("health.perClassObjects")}</h3>
                <table className="cls-table">
                  <thead>
                    <tr>
                      <th scope="col">{t("health.class")}</th>
                      <th scope="col">{t("health.train")}</th>
                      <th scope="col">{t("health.val")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(health.summary.classes).map(([c, n]) => (
                      <tr key={c}>
                        <th scope="row">{label(c)}</th>
                        <td className="mono">{n.train}</td>
                        <td className={`mono${n.train > 0 && n.val === 0 ? " miss" : ""}`}>{n.val}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="faint health-facts">
                  {t("health.facts", { train: health.summary.train, val: health.summary.val })}
                  {health.task !== "classification" && ` · ${t("health.empty", { n: health.summary.empty_images })}`}
                  {health.summary.tiny_share !== null &&
                    ` · ${t(health.task === "segmentation" ? "health.tinyRegions" : "health.tiny", { share: percent(health.summary.tiny_share), px: health.summary.tiny_px, imgsz: health.imgsz })}`}
                  {` · ${t("health.dups", { n: health.summary.duplicates.images_with_duplicate, bits: health.summary.duplicates.max_bits })}`}
                </p>
              </div>
              <div>
                <h3 className="health-sub">{t("health.aug")}</h3>
                <p className="faint" style={{ margin: "0 0 6px", fontSize: 13 }}>{t("health.augAbout")}</p>
                <ul className="health-aug">
                  {health.augmentations.map((a) => (
                    <li key={a.name}>
                      <b>{AUG_NAMES.has(a.name) ? t(`health.aug.${a.name}` as PartKey) : a.name}</b> <span className="mono faint">{a.value}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </details>
        </>
      )}
    </section>
  );
}
