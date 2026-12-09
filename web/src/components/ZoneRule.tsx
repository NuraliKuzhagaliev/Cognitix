import { Eraser, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api } from "../api";
import type { Frame } from "../types";
import { useWs } from "./context";
import { useP } from "../i18n.parts";
import { FrameCanvas } from "./FrameCanvas";

/** Draw / adjust the zone polygon on a real frame. Saving re-checks events on cached tracks (no retraining). */
export function ZoneEditor({ frame, onSaved }: { frame: Frame; onSaved?: (recheck: Record<string, unknown>) => void }) {
  const ws = useWs();
  const saved = ws.project.zone?.points ?? null;
  const [points, setPoints] = useState<[number, number][]>(saved ?? []);
  const [drawing, setDrawing] = useState(!saved);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const t = useP();

  useEffect(() => {
    setPoints(ws.project.zone?.points ?? []);
    setDrawing(!ws.project.zone);
  }, [ws.project.zone]);

  const dirty = JSON.stringify(points) !== JSON.stringify(saved ?? []);

  async function save() {
    setBusy(true);
    try {
      const r = await api.putZone(ws.project.id, points, ws.project.spec?.event?.zone_name);
      ws.setProject(r.project);
      setDrawing(false);
      setError(null);
      onSaved?.(r.recheck);
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="stack">
      <FrameCanvas
        src={frame.url}
        width={frame.width}
        height={frame.height}
        alt={t("zone.alt", { n: frame.frame_no })}
        mode="zone"
        zone={points}
        zoneAppend={drawing}
        onZoneChange={setPoints}
        hud={
          <span className="hud-chip">
            {drawing
              ? `${t("zone.clickCorners", { n: points.length })} ${points.length >= 3 ? t("zone.canSave") : t("zone.needThree")}`
              : t("zone.drag")}
          </span>
        }
      />
      <div className="row wrap">
        <button
          className="btn sm"
          onClick={() => {
            setPoints([]);
            setDrawing(true);
          }}
        >
          <Eraser size={15} aria-hidden /> {t("zone.redraw")}
        </button>
        {drawing && points.length > 0 && (
          <button className="btn sm ghost" onClick={() => setPoints(points.slice(0, -1))}>
            {t("zone.undo")}
          </button>
        )}
        <div className="spacer" />
        {ws.project.zone && <span className="faint mono" style={{ fontSize: 12 }}>{t("zone.version", { v: ws.project.zone_version })}</span>}
        <button className="btn sm primary" disabled={points.length < 3 || !dirty || busy} onClick={() => void save()}>
          <Save size={15} aria-hidden /> {t("zone.save")}
        </button>
      </div>
      {error && <div className="notice error">{error}</div>}
    </div>
  );
}
