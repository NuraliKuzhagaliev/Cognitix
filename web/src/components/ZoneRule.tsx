import { Eraser, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api } from "../api";
import type { Frame, Rule } from "../types";
import { useWs } from "./context";
import { FrameCanvas } from "./FrameCanvas";

/** Draw / adjust the zone polygon on a real frame. Saving re-checks events on cached tracks (no retraining). */
export function ZoneEditor({ frame, onSaved }: { frame: Frame; onSaved?: (recheck: Record<string, unknown>) => void }) {
  const ws = useWs();
  const saved = ws.project.zone?.points ?? null;
  const [points, setPoints] = useState<[number, number][]>(saved ?? []);
  const [drawing, setDrawing] = useState(!saved);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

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
        alt={`Кадр ${frame.frame_no}: разметка зоны`}
        mode="zone"
        zone={points}
        zoneAppend={drawing}
        onZoneChange={setPoints}
        hud={
          <span className="hud-chip">
            {drawing
              ? `Щёлкайте по углам зоны: ${points.length} ${points.length >= 3 ? "— можно сохранить" : "(нужно минимум 3)"}`
              : "Перетаскивайте углы, чтобы изменить границу"}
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
          <Eraser size={15} aria-hidden /> Нарисовать заново
        </button>
        {drawing && points.length > 0 && (
          <button className="btn sm ghost" onClick={() => setPoints(points.slice(0, -1))}>
            Убрать последнюю точку
          </button>
        )}
        <div className="spacer" />
        {ws.project.zone && <span className="faint mono" style={{ fontSize: 12 }}>версия зоны {ws.project.zone_version}</span>}
        <button className="btn sm primary" disabled={points.length < 3 || !dirty || busy} onClick={() => void save()}>
          <Save size={15} aria-hidden /> Сохранить зону
        </button>
      </div>
      {error && <div className="notice error">{error}</div>}
    </div>
  );
}

const ANCHOR_LABEL = { bottom_center: "Точка у пола (низ рамки)", center: "Центр рамки" };

export function RuleEditor({ onSaved }: { onSaved?: (recheck: Record<string, unknown>) => void }) {
  const ws = useWs();
  const [rule, setRule] = useState<Rule>(ws.project.rule);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setRule(ws.project.rule), [ws.project.rule]);
  const dirty = JSON.stringify(rule) !== JSON.stringify(ws.project.rule);
  const ev = ws.project.spec?.event;
  const objName = ws.project.spec?.objects.find((o) => o.name === rule.object_class)?.label_ru ?? rule.object_class;

  async function save() {
    try {
      const r = await api.putRule(ws.project.id, rule);
      ws.setProject(r.project);
      setError(null);
      onSaved?.(r.recheck);
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  const num = (k: keyof Rule, v: string) => setRule({ ...rule, [k]: Number(v) });
  return (
    <div className="stack">
      <p style={{ margin: 0 }}>
        <b>Как Cognitix понял правило:</b> событие возникает, когда у объекта «{objName}» {ANCHOR_LABEL[rule.anchor].toLowerCase()}{" "}
        переходит <b>снаружи внутрь</b> зоны: сначала {rule.min_outside_frames} кадр(а) снаружи, затем {rule.min_inside_frames}{" "}
        кадр(а) внутри. Стоянка внутри зоны не создаёт новых событий; повтор для того же объекта не раньше чем через{" "}
        {rule.cooldown_s} с. Объект, который уже стоял в зоне в начале видео, событием не считается.
      </p>
      {ev?.interpretation && <p className="muted" style={{ margin: 0, fontSize: 14 }}>Claude: {ev.interpretation}</p>}
      <div className="grid-2">
        <label className="field">
          <span>Какая точка объекта решает «внутри»</span>
          <select className="select" value={rule.anchor} onChange={(e) => setRule({ ...rule, anchor: e.target.value as Rule["anchor"] })}>
            <option value="bottom_center">{ANCHOR_LABEL.bottom_center}</option>
            <option value="center">{ANCHOR_LABEL.center}</option>
          </select>
        </label>
        <label className="field">
          <span>Пауза до повторного события, с</span>
          <input className="input mono" type="number" min={0} max={600} step={1} value={rule.cooldown_s} onChange={(e) => num("cooldown_s", e.target.value)} />
        </label>
        <label className="field">
          <span>Кадров снаружи перед въездом</span>
          <input className="input mono" type="number" min={1} max={30} value={rule.min_outside_frames} onChange={(e) => num("min_outside_frames", e.target.value)} />
        </label>
        <label className="field">
          <span>Кадров внутри для подтверждения</span>
          <input className="input mono" type="number" min={1} max={30} value={rule.min_inside_frames} onChange={(e) => num("min_inside_frames", e.target.value)} />
        </label>
        <label className="field">
          <span>Минимальное движение (доля кадра)</span>
          <input className="input mono" type="number" min={0} max={0.5} step={0.005} value={rule.min_motion} onChange={(e) => num("min_motion", e.target.value)} />
        </label>
      </div>
      <div className="row">
        <span className="faint mono" style={{ fontSize: 12 }}>версия правила {ws.project.rule_version}</span>
        <div className="spacer" />
        <button className="btn sm primary" disabled={!dirty} onClick={() => void save()}>
          <Save size={15} aria-hidden /> Сохранить правило
        </button>
      </div>
      {error && <div className="notice error">{error}</div>}
    </div>
  );
}
