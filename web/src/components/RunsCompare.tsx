import { Award, Package } from "lucide-react";
import { type PartKey, useLocale, useP } from "../i18n.parts";
import type { CompareRun, RunsCompare as Compare } from "../types";

/** The validation score in the form each task reports it: mAP as a fraction, accuracies and IoU as percent. */
export function formatScore(metric: Compare["metric"], score: number | null): string {
  if (score === null) return "—";
  return metric === "map50_95" ? score.toFixed(3) : `${(score * 100).toFixed(1)}%`;
}

export function runLabel(r: CompareRun): string {
  return `${r.arch ?? "?"}${r.imgsz ? ` · ${r.imgsz} px` : ""}`;
}

/** The project's models side by side; the best of the current dataset is marked. */
export function RunsCompareTable({ compare }: { compare: Compare }) {
  const t = useP();
  const locale = useLocale();
  if (compare.runs.length < 2) return null; // one model: the run card says it all
  const metricName = t(`cmp.metric.${compare.metric}` as PartKey);
  return (
    <div className="stack" style={{ gap: 8 }}>
      <h3 className="section-title" style={{ margin: 0 }}>
        {t("cmp.title")}
      </h3>
      <p className="faint" style={{ margin: 0, fontSize: 13 }}>
        {t("cmp.about", { metric: metricName, v: compare.dataset_version ?? "—" })}
      </p>
      <div className="cmp-wrap">
        <table className="cmp-table">
          <thead>
            <tr>
              <th scope="col">{t("cmp.model")}</th>
              <th scope="col">{metricName}</th>
              <th scope="col">{t("cmp.dataset")}</th>
              <th scope="col">{t("cmp.trained")}</th>
              <th scope="col">{t("cmp.package")}</th>
            </tr>
          </thead>
          <tbody>
            {compare.runs.map((r) => (
              <tr key={r.id} className={r.best ? "cmp-best" : !r.current_dataset || !r.same_task ? "cmp-dim" : undefined}>
                <th scope="row">
                  <span className="mono">{runLabel(r)}</span>
                  <span className="cmp-tags">
                    <span className="pill">{t(`cmp.src.${r.source}` as PartKey)}</span>
                    {r.best && (
                      <span className="pill ok">
                        <Award size={12} aria-hidden /> {t("cmp.best")}
                      </span>
                    )}
                    {r.packaged_latest && (
                      <span className="pill accent">
                        <Package size={12} aria-hidden /> {t("cmp.packaged")}
                      </span>
                    )}
                  </span>
                </th>
                <td className="mono">{r.same_task ? (r.score === null ? t("cmp.noScore") : formatScore(compare.metric, r.score)) : t("cmp.otherTask")}</td>
                <td>
                  <span className="mono">v{r.dataset_version ?? "?"}</span>
                  {!r.current_dataset && <span className="faint"> · {t("cmp.older")}</span>}
                </td>
                <td>
                  {new Date(r.created_at * 1000).toLocaleDateString(locale)}
                  {r.duration_s !== null && (
                    <span className="faint">
                      {" "}
                      · {r.duration_s < 600 ? `${Math.round(r.duration_s)} ${t("train.seconds")}` : `${Math.round(r.duration_s / 60)} ${t("train.minutes")}`}
                      {r.device ? ` · ${r.device === "cpu" ? "CPU" : "GPU"}` : ""}
                    </span>
                  )}
                </td>
                <td className="mono">
                  {r.package?.mean_ms != null
                    ? `${r.package.mean_ms.toFixed(1)} ${t("deploy.ms")}${r.package.size_bytes ? ` · ${(r.package.size_bytes / 1e6).toFixed(1)} ${t("deploy.mb")}` : ""}`
                    : t("cmp.notPackaged")}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
