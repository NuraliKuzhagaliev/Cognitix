import { Pencil, Plus, Save, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api } from "../api";
import type { CvEvent, Frame, RuleDef, RuleType } from "../types";
import { useWs } from "./context";
import { useP, type PartKey } from "../i18n.parts";
import { FrameCanvas, type LinePts } from "./FrameCanvas";

/** "Only while it moves": 0.02 of the frame per second (normalised x and y). Parked vehicles in the warehouse benchmark's
 * ground truth move 0; detector jitter on a parked vehicle is not measured yet (docs/BENCHMARK_EVENTS.md). */
const MOVING_SPEED = 0.02;

export const RULE_TYPES: RuleType[] = ["zone_entry", "dwell", "line_cross", "count", "missing", "proximity"];

/** Same defaults as the backend (events.parse_rule), so a new rule shows the numbers it will run with. */
const DEFAULTS: Record<RuleType, Partial<RuleDef>> = {
  zone_entry: { anchor: "bottom_center", min_outside_frames: 2, min_inside_frames: 2, min_motion: 0.01, cooldown_s: 5 },
  dwell: { anchor: "bottom_center", min_seconds: 30 },
  line_cross: { anchor: "bottom_center", line: [[0.1, 0.6], [0.9, 0.6]], direction: "both", cooldown_s: 2 },
  count: { min_count: 2, area: "zone", confirm_s: 2 },
  missing: { part: "top", area: "frame", anchor: "bottom_center", confirm_s: 2, cooldown_s: 60 },
  proximity: { max_distance: 0.05, area: "frame", anchor: "bottom_center", confirm_s: 0.5, cooldown_s: 10 },
};

export function needsZone(r: RuleDef): boolean {
  return r.type === "zone_entry" || r.type === "dwell" || r.area === "zone";
}

function freeId(rules: RuleDef[]): string {
  const used = new Set(rules.map((r) => r.id));
  let n = 1;
  while (used.has(`r${n}`)) n += 1;
  return `r${n}`;
}

function fresh(type: RuleType, base: { id: string; name: string; object_class: string }, classes: string[]): RuleDef {
  const other = classes.find((c) => c !== base.object_class) ?? "";
  const rule: RuleDef = { ...base, type, ...DEFAULTS[type] };
  if (type === "missing") rule.required_class = other;
  if (type === "proximity") rule.other_class = other;
  return rule;
}

type T = ReturnType<typeof useP>;

/** What an event's pill says: the rule's name, or its kind. */
export function eventRuleLabel(e: CvEvent, rules: RuleDef[], t: T): string {
  const rule = rules.find((r) => r.id === e.rule_id);
  if (rule?.name) return rule.name;
  return t(`rules.t.${e.type ?? rule?.type ?? "zone_entry"}` as PartKey);
}

/** The event's numbers in a few words (seconds in the zone, direction, how many, what is missing or near). */
export function eventDetail(e: CvEvent, label: (c: string | undefined) => string, t: T): string {
  const d = e.detail;
  switch (e.type) {
    case "dwell":
      return t("rules.ev.dwell", { sec: Math.round(Number(d.seconds ?? 0)) });
    case "line_cross":
      return t("rules.ev.line_cross", { dir: t(`rules.d.${d.direction === "backward" ? "backward" : "forward"}` as PartKey).toLowerCase() });
    case "count":
      return t("rules.ev.count", { n: Number(d.count ?? 0) });
    case "missing":
      return t("rules.ev.missing", { req: label(d.required as string | undefined) });
    case "proximity":
      return t("rules.ev.proximity", { other: label(d.other_class as string | undefined), dist: Math.round(Number(d.distance ?? 0) * 100) });
    default:
      return "";
  }
}

type Num = "min_outside_frames" | "min_inside_frames" | "min_motion" | "cooldown_s" | "min_seconds" | "min_count" | "confirm_s";

const NUMBERS: Record<RuleType, (keyof RuleDef)[]> = {
  zone_entry: ["min_outside_frames", "min_inside_frames", "min_motion", "cooldown_s"],
  dwell: ["min_seconds"],
  line_cross: ["cooldown_s"],
  count: ["min_count", "confirm_s"],
  missing: ["confirm_s", "cooldown_s"],
  proximity: ["max_distance", "confirm_s", "cooldown_s"],
};

const isNum = (v: unknown) => typeof v === "number" && Number.isFinite(v);

/** What keeps the list from being saved, checked before the request (the server checks the ranges again). */
export function rulesProblem(rules: RuleDef[]): PartKey | null {
  for (const r of rules) {
    if (NUMBERS[r.type].some((k) => !isNum(r[k]))) return "rules.fillNumbers";
    const second = r.type === "missing" ? r.required_class : r.type === "proximity" ? r.other_class : undefined;
    if ((r.type === "missing" || r.type === "proximity") && (!second || second === r.object_class)) return "rules.needOther";
    if (r.type === "line_cross" && (r.line?.length ?? 0) !== 2) return "rules.lineNeedTwo";
  }
  return null;
}

const pct = (v: number) => Math.round(v * 1000) / 10;

/** The project's rule list: add, remove, change the kind and numbers of each rule, draw a line rule's line on a frame.
 * Saving re-checks events on cached tracks (no retraining). */
export function RulesEditor({ frame, onSaved }: { frame: Frame | null; onSaved?: (recheck: Record<string, unknown>) => void }) {
  const ws = useWs();
  const t = useP();
  const saved = ws.project.rules;
  const [rules, setRules] = useState<RuleDef[]>(saved);
  const [lineFor, setLineFor] = useState<string | null>(null);
  const [addType, setAddType] = useState<RuleType>("dwell");
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // Only a new rule version replaces the list: other project updates (a saved zone, a finished job) keep unsaved edits.
  useEffect(() => setRules(ws.project.rules), [ws.project.id, ws.project.rule_version]);

  const objects = ws.project.spec?.objects ?? [];
  const classes = objects.map((o) => o.name);
  const label = (c: string | undefined) => objects.find((o) => o.name === c)?.label_ru ?? c ?? "?";
  const hasZone = !!ws.project.zone;
  const dirty = JSON.stringify(rules) !== JSON.stringify(saved);
  const problem = rulesProblem(rules);
  const twoKinds = classes.length >= 2; // "missing" and "too close" need a second class

  const update = (i: number, patch: Partial<RuleDef>) => setRules(rules.map((r, k) => (k === i ? { ...r, ...patch } : r)));
  const changeType = (i: number, type: RuleType) => {
    const r = rules[i];
    setRules(rules.map((x, k) => (k === i ? fresh(type, { id: r.id, name: r.name, object_class: r.object_class }, classes) : x)));
    if (type === "line_cross") setLineFor(r.id);
  };

  async function save() {
    setBusy(true);
    try {
      const r = await api.putRules(ws.project.id, rules);
      ws.setProject(r.project);
      setError(null);
      setLineFor(null);
      const per = (r.recheck.per_rule ?? {}) as Record<string, number>;
      const list = r.project.rules.filter((x) => x.id in per).map((x) => `${x.name || t(`rules.t.${x.type}` as PartKey)} — ${per[x.id]}`);
      setNote(list.length ? t("rules.saved", { list: list.join(", ") }) : null);
      onSaved?.(r.recheck);
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setBusy(false);
    }
  }

  function explain(r: RuleDef): string {
    const obj = label(r.object_class);
    const sec = r.type === "dwell" ? r.min_seconds : r.confirm_s;
    const anchor = t(r.anchor === "center" ? "rule.anchorCenter" : "rule.anchorBottom").toLowerCase();
    return t(`rules.x.${r.type}` as PartKey, {
      obj,
      sec: isNum(sec) ? (sec as number) : "?",
      dir: t(`rules.dir.${r.direction ?? "both"}` as PartKey),
      n: isNum(r.min_count) ? (r.min_count as number) : "?",
      area: t(r.area === "frame" ? "rules.areaWordFrame" : "rules.areaWordZone"),
      req: label(r.required_class),
      part: t(r.part === "whole" ? "rules.partWordWhole" : "rules.partWordTop"),
      cd: isNum(r.cooldown_s) ? (r.cooldown_s as number) : "?",
      other: label(r.other_class),
      dist: isNum(r.max_distance) ? pct(r.max_distance as number) : "?",
      anchor,
    });
  }

  if (!objects.length) return <p className="muted">{t("rules.noObjects")}</p>;

  const num = (i: number, k: Num, labelKey: PartKey, min: number, max: number, step = 1) => (
    <label className="field">
      <span>{t(labelKey)}</span>
      <input
        className="input mono"
        type="number"
        min={min}
        max={max}
        step={step}
        value={rules[i][k] ?? ""}
        aria-invalid={!isNum(rules[i][k])}
        onChange={(e) => update(i, { [k]: e.target.value === "" ? undefined : Number(e.target.value) })}
      />
    </label>
  );
  const classSelect = (i: number, k: "object_class" | "required_class" | "other_class", labelKey: PartKey) => (
    <label className="field">
      <span>{t(labelKey)}</span>
      <select className="select" value={rules[i][k] ?? ""} onChange={(e) => update(i, { [k]: e.target.value })}
        aria-invalid={k !== "object_class" && (!rules[i][k] || rules[i][k] === rules[i].object_class)}>
        {k !== "object_class" && !rules[i][k] && <option value="">—</option>}
        {classes.map((c) => (
          <option key={c} value={c}>
            {label(c)}
          </option>
        ))}
      </select>
    </label>
  );
  const anchorSelect = (i: number) => (
    <label className="field">
      <span>{t(rules[i].type === "line_cross" ? "rules.anchorLine" : "rule.anchor")}</span>
      <select className="select" value={rules[i].anchor ?? "bottom_center"} onChange={(e) => update(i, { anchor: e.target.value as RuleDef["anchor"] })}>
        <option value="bottom_center">{t("rule.anchorBottom")}</option>
        <option value="center">{t("rule.anchorCenter")}</option>
      </select>
    </label>
  );
  const areaSelect = (i: number) => (
    <label className="field">
      <span>{t("rules.area")}</span>
      <select className="select" value={rules[i].area ?? "frame"} onChange={(e) => update(i, { area: e.target.value as RuleDef["area"] })}>
        <option value="zone">{t("rules.areaZone")}</option>
        <option value="frame">{t("rules.areaFrame")}</option>
      </select>
    </label>
  );

  return (
    <div className="stack">
      <p className="muted" style={{ margin: 0, fontSize: 14 }}>
        {t("rules.intro")}
      </p>
      {ws.project.spec?.event?.interpretation && (
        <p className="muted" style={{ margin: 0, fontSize: 14 }}>
          Claude: {ws.project.spec.event.interpretation}
        </p>
      )}
      {rules.length === 0 && <p className="muted">{t("rules.empty")}</p>}
      {rules.map((r, i) => (
        <fieldset key={r.id} className="rule-card">
          <legend>
            {t("rules.card", { n: i + 1 })} · {r.name || t(`rules.t.${r.type}` as PartKey)}
          </legend>
          <p style={{ margin: 0 }}>{explain(r)}</p>
          {needsZone(r) && !hasZone && <div className="notice warn">{t("rules.needsZone")}</div>}
          <div className="grid-2">
            <label className="field">
              <span>{t("rules.type")}</span>
              <select className="select" value={r.type} onChange={(e) => changeType(i, e.target.value as RuleType)}>
                {RULE_TYPES.map((k) => (
                  <option key={k} value={k} disabled={!twoKinds && (k === "missing" || k === "proximity")}>
                    {t(`rules.t.${k}` as PartKey)}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>{t("rules.name")}</span>
              <input className="input" maxLength={80} placeholder={t("rules.namePh")} value={r.name} onChange={(e) => update(i, { name: e.target.value })} />
            </label>
            {classSelect(i, "object_class", "rules.object")}
            {r.type === "zone_entry" && (
              <>
                {anchorSelect(i)}
                {num(i, "min_outside_frames", "rule.minOutside", 1, 30)}
                {num(i, "min_inside_frames", "rule.minInside", 1, 30)}
                {num(i, "min_motion", "rule.minMotion", 0, 0.5, 0.005)}
                {num(i, "cooldown_s", "rule.cooldown", 0, 600)}
              </>
            )}
            {r.type === "dwell" && (
              <>
                {num(i, "min_seconds", "rules.minSeconds", 1, 86400)}
                {anchorSelect(i)}
              </>
            )}
            {r.type === "line_cross" && (
              <>
                <label className="field">
                  <span>{t("rules.direction")}</span>
                  <select className="select" value={r.direction ?? "both"} onChange={(e) => update(i, { direction: e.target.value as RuleDef["direction"] })}>
                    <option value="both">{t("rules.d.both")}</option>
                    <option value="forward">{t("rules.d.forward")}</option>
                    <option value="backward">{t("rules.d.backward")}</option>
                  </select>
                </label>
                {anchorSelect(i)}
                {num(i, "cooldown_s", "rule.cooldown", 0, 600)}
              </>
            )}
            {r.type === "count" && (
              <>
                {num(i, "min_count", "rules.minCount", 1, 1000)}
                {areaSelect(i)}
                {num(i, "confirm_s", "rules.confirm", 0, 600, 0.5)}
              </>
            )}
            {r.type === "missing" && (
              <>
                {classSelect(i, "required_class", "rules.required")}
                <label className="field">
                  <span>{t("rules.part")}</span>
                  <select className="select" value={r.part ?? "top"} onChange={(e) => update(i, { part: e.target.value as RuleDef["part"] })}>
                    <option value="top">{t("rules.partTop")}</option>
                    <option value="whole">{t("rules.partWhole")}</option>
                  </select>
                </label>
                {areaSelect(i)}
                {num(i, "confirm_s", "rules.confirm", 0, 600, 0.5)}
                {num(i, "cooldown_s", "rule.cooldown", 0, 86400)}
              </>
            )}
            {r.type === "proximity" && (
              <>
                {classSelect(i, "other_class", "rules.other")}
                <label className="field">
                  <span>{t("rules.maxDistance")}</span>
                  <input
                    className="input mono"
                    type="number"
                    min={0}
                    max={50}
                    step={0.5}
                    value={r.max_distance === undefined ? "" : pct(r.max_distance)}
                    aria-invalid={!isNum(r.max_distance)}
                    onChange={(e) => update(i, { max_distance: e.target.value === "" ? undefined : Number(e.target.value) / 100 })}
                  />
                </label>
                {anchorSelect(i)}
                {areaSelect(i)}
                {num(i, "confirm_s", "rules.confirm", 0, 600, 0.5)}
                {num(i, "cooldown_s", "rule.cooldown", 0, 86400)}
                <label className="row">
                  <input
                    type="checkbox"
                    checked={(r.other_min_speed ?? 0) > 0}
                    onChange={(e) => update(i, { other_min_speed: e.target.checked ? MOVING_SPEED : 0 })}
                  />
                  <span>{r.other_class ? t("rules.otherMoving", { other: label(r.other_class) }) : t("rules.otherMovingAny")}</span>
                </label>
              </>
            )}
          </div>
          {r.type === "line_cross" && frame && (
            <div className="stack" style={{ gap: 8 }}>
              {lineFor === r.id ? (
                <FrameCanvas
                  src={frame.url}
                  width={frame.width}
                  height={frame.height}
                  alt={t("zone.alt", { n: frame.frame_no })}
                  mode="line"
                  zone={ws.project.zone?.points ?? null}
                  line={(r.line ?? []) as LinePts}
                  onLineChange={(pts) => update(i, { line: pts })}
                  hud={<span className="hud-chip">{(r.line?.length ?? 0) < 2 ? t("rules.lineClick") : t("rules.lineHint")}</span>}
                />
              ) : null}
              {lineFor === r.id && (r.line?.length ?? 0) === 2 && (
                <fieldset className="line-coords">
                  <legend>{t("rules.lineCoords")}</legend>
                  {([0, 1] as const).flatMap((end) =>
                    ([0, 1] as const).map((axis) => (
                      <label className="field" key={`${end}${axis}`}>
                        <span>{t(axis === 0 ? "rules.lineX" : "rules.lineY", { n: end + 1 })}</span>
                        <input
                          className="input mono"
                          type="number"
                          min={0}
                          max={100}
                          step={0.5}
                          value={pct(r.line![end][axis])}
                          onChange={(e) => {
                            const v = Math.min(100, Math.max(0, Number(e.target.value) || 0)) / 100;
                            const line = r.line!.map((pt) => [...pt] as [number, number]);
                            line[end][axis] = v;
                            update(i, { line });
                          }}
                        />
                      </label>
                    )),
                  )}
                </fieldset>
              )}
              <div className="row wrap">
                <button className="btn sm" onClick={() => setLineFor(lineFor === r.id ? null : r.id)} aria-expanded={lineFor === r.id}>
                  <Pencil size={14} aria-hidden /> {lineFor === r.id ? t("rules.lineDone") : t("rules.drawLine")}
                </button>
                {lineFor === r.id && (
                  <button className="btn sm ghost" onClick={() => update(i, { line: [] })}>
                    {t("rules.lineRedraw")}
                  </button>
                )}
                {(r.line?.length ?? 0) !== 2 && <span className="faint" style={{ fontSize: 13 }}>{t("rules.lineNeedTwo")}</span>}
              </div>
            </div>
          )}
          <div className="row">
            <span className="faint mono" style={{ fontSize: 12 }}>id {r.id}</span>
            <div className="spacer" />
            <button className="btn sm ghost danger" onClick={() => setRules(rules.filter((_, k) => k !== i))} aria-label={t("rules.remove", { n: i + 1 })}>
              <Trash2 size={14} aria-hidden /> {t("rules.remove", { n: i + 1 })}
            </button>
          </div>
        </fieldset>
      ))}
      <div className="row wrap">
        <label className="field" style={{ minWidth: 220 }}>
          <span>{t("rules.type")}</span>
          <select className="select" value={addType} onChange={(e) => setAddType(e.target.value as RuleType)}>
            {RULE_TYPES.map((k) => (
              <option key={k} value={k}>
                {t(`rules.t.${k}` as PartKey)}
              </option>
            ))}
          </select>
        </label>
        <button
          className="btn sm"
          style={{ alignSelf: "flex-end" }}
          disabled={rules.length >= 20}
          onClick={() => {
            const id = freeId(rules);
            setRules([...rules, fresh(addType, { id, name: "", object_class: classes[0] }, classes)]);
            if (addType === "line_cross") setLineFor(id);
          }}
        >
          <Plus size={15} aria-hidden /> {t("rules.add")}
        </button>
        <div className="spacer" />
        <span className="faint mono" style={{ fontSize: 12 }}>
          {t("rule.version", { v: ws.project.rule_version })}
        </span>
        {dirty && problem && (
          <span className="faint" style={{ fontSize: 13, alignSelf: "flex-end" }} role="status">
            {t(problem)}
          </span>
        )}
        <button className="btn sm primary" style={{ alignSelf: "flex-end" }} disabled={!dirty || !!problem || busy} onClick={() => void save()}>
          <Save size={15} aria-hidden /> {t("rules.save")}
        </button>
      </div>
      {note && !dirty && (
        <div className="notice" role="status">
          {note}
        </div>
      )}
      {error && (
        <div className="notice error" role="alert">
          {error}
        </div>
      )}
    </div>
  );
}
