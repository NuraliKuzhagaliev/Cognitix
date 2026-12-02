import { Check, ChevronLeft, ChevronRight, Database, Download, Pencil, Plus, ScanSearch, SquareDashedMousePointer, Undo2, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, api, timecode } from "../api";
import { useWs } from "../components/context";
import { FrameCanvas, STATE_STYLE } from "../components/FrameCanvas";
import { useT } from "../i18n";
import type { Box, Dataset, Finding, Frame, LabelObject, Revision } from "../types";

const ACTION_TEXT: Record<string, string> = {
  accept: "принято предложение",
  correct: "исправлена рамка/класс",
  reject: "отклонено",
  add: "добавлен пропущенный объект",
  mark_reviewed: "кадр отмечен проверенным",
};

function describeRevision(r: Revision, labels: Record<string, string>): string {
  const obj = (r.after ?? r.before) as Partial<LabelObject> | null;
  const who = obj?.cls ? labels[obj.cls] ?? obj.cls : "кадр";
  return `${who}: ${ACTION_TEXT[r.action] ?? r.action}`;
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
  const classes = p.spec?.objects ?? [];
  const [drawCls, setDrawCls] = useState(classes[0]?.name ?? "");
  const labels = useMemo(() => Object.fromEntries(classes.map((c) => [c.name, c.label_ru])), [classes]);
  const duration = p.video?.info?.duration_s ?? Math.max(1, ...frames.map((f) => f.t));
  const currentId = ws.selection.frameId ?? ws.routeFrame;
  const t = useT();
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
    if (!fid) return;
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

  async function mutate(fn: () => Promise<{ frame: Frame; counts: typeof p.counts; object?: LabelObject | null }>, keepSelection = false) {
    if (pending) return;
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
    } catch (e) {
      setError((e as ApiError).message);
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
  const openCount = frame?.objects?.filter((o) => o.state === "proposed").length ?? 0;

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const t = e.target as HTMLElement;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)) return;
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
      else if (k === "a") accept();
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
      ws.toast(`Датасет v${d.version} собран: ${d.stats.boxes} рамок`);
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setBusy(false);
    }
  }

  if (frames.length === 0 && !error) {
    return (
      <div className="card empty">
        <h2>Нет кадров для проверки</h2>
        <p className="muted">Получите предложения Claude на этапе Discover.</p>
        <button className="btn primary" onClick={() => ws.go("discover")}>
          К ключевым кадрам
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
          <button className="btn sm" onClick={() => step(-1)} aria-label="Предыдущий кадр" title="Предыдущий кадр (←)">
            <ChevronLeft size={16} />
          </button>
          <button className="btn sm" onClick={() => step(1)} aria-label="Следующий кадр" title="Следующий кадр (→)">
            <ChevronRight size={16} />
          </button>
          <button className="btn sm primary" onClick={() => goFrame(nextInQueue())} disabled={!nextInQueue()}>
            Следующий в очереди <span className="kbd">N</span>
          </button>
          <label className="row" style={{ gap: 6, fontSize: 14 }}>
            <input type="checkbox" checked={ws.disputedOnly} onChange={(e) => ws.setDisputedOnly(e.target.checked)} />
            Только спорные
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
          <button className={`btn sm ${mode === "draw" ? "primary" : ""}`} onClick={() => setMode(mode === "draw" ? "select" : "draw")} aria-pressed={mode === "draw"}>
            <SquareDashedMousePointer size={15} aria-hidden /> Добавить пропущенный <span className="kbd">B</span>
          </button>
          {mode === "draw" && classes.length > 1 && (
            <select className="select" style={{ width: "auto" }} value={drawCls} onChange={(e) => setDrawCls(e.target.value)} aria-label="Класс нового объекта">
              {classes.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.label_ru}
                </option>
              ))}
            </select>
          )}
          <button className="btn sm" onClick={undo} title="Отменить последнее действие (Ctrl+Z)">
            <Undo2 size={15} aria-hidden /> Отменить <span className="kbd">Ctrl+Z</span>
          </button>
        </div>
        {frame && (frame.dispute_reason || frame.note) && (
          <div className={`notice ${frame.disputed && frame.status !== "validated" ? "warn" : ""}`} style={{ marginBottom: 10, fontSize: 14 }}>
            <span className="icon" aria-hidden>
              {frame.disputed ? "⚠" : "ℹ"}
            </span>
            <span>
              {frame.disputed && <b>Спорный кадр: </b>}
              {frame.dispute_reason ?? ""} {frame.note ? `· ${frame.note}` : ""}
            </span>
          </div>
        )}
        {frame && (
          <FrameCanvas
            src={frame.url}
            width={frame.width}
            height={frame.height}
            alt={`Кадр ${frame.frame_no}, ${timecode(frame.t)}`}
            mode={mode}
            objects={(frame.objects ?? []).map((o) => ({
              id: o.id,
              box: o.box,
              state: o.state,
              label: labels[o.cls] ?? o.cls,
              originalBox: o.original_box,
            }))}
            selectedId={selected}
            onSelect={setSelected}
            onBoxCommit={commitBox}
            onDraw={addBox}
            zone={p.zone?.points ?? null}
            suggestions={frameFindings
              .filter((f) => f.kind === "box_fix" && f.proposed_box)
              .map((f) => ({ id: f.id, box: f.proposed_box as Box, label: t("findings.boxLabel") }))}
            hud={
              <>
                <span className="hud-chip mono">{timecode(frame.t)}</span>
                <span className="hud-chip mono">кадр {frame.frame_no}</span>
                <span className="hud-chip">{frame.status === "validated" ? "✓ проверен" : `${openCount} ждут решения`}</span>
                {mode === "draw" && <span className="hud-chip">Протяните рамку вокруг пропущенного объекта · Esc — отмена</span>}
              </>
            }
          />
        )}
        <div className="timeline" role="group" aria-label="Таймлайн ключевых кадров">
          {frames.map((f) => (
            <button
              key={f.id}
              className={`tl-mark ${f.status === "validated" ? "validated" : f.disputed ? "disputed" : ""} ${f.id === currentId ? "current" : ""}`}
              style={{ left: `calc(8px + (100% - 16px) * ${f.t / duration})` }}
              onClick={() => goFrame(f.id)}
              title={`${timecode(f.t)} · ${f.status === "validated" ? "проверен" : f.disputed ? "спорный" : "ждёт проверки"}`}
              aria-label={`Кадр ${timecode(f.t)}, ${f.status === "validated" ? "проверен" : f.disputed ? "спорный" : "ждёт проверки"}`}
            />
          ))}
          <span className="tl-time mono" style={{ left: 0 }}>
            00:00
          </span>
          <span className="tl-time mono" style={{ right: 0 }}>
            {timecode(duration)}
          </span>
        </div>
        <div className="thumbs" aria-label="Миниатюры кадров">
          {visibleFrames.map((f) => (
            <button key={f.id} className={`thumb ${f.id === currentId ? "current" : ""} ${flaggedIds.has(f.id) ? "flagged" : ""}`} onClick={() => goFrame(f.id)} aria-label={`Открыть кадр ${timecode(f.t)}`}>
              <img src={f.url} alt="" loading="lazy" />
              <span className="thumb-meta">
                <span className="mono">{timecode(f.t)}</span>
                <span>{f.status === "validated" ? "✓" : f.disputed ? "⚠" : f.counts?.proposed ? `${f.counts.proposed}?` : "·"}</span>
              </span>
            </button>
          ))}
        </div>
      </div>

      <aside className="side" aria-label="Панель проверки">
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
          <div className="section-title">Очередь проверки</div>
          <div className="row" style={{ alignItems: "baseline", gap: 8 }}>
            <span className="counter mono">{p.counts.objects_proposed}</span>
            <span className="muted">объектов ждут решения</span>
          </div>
          <div className="muted" style={{ fontSize: 13 }}>
            Кадров в очереди: {openFrames}, из них спорных: {disputedOpen} · проверено {p.counts.frames_validated} из {p.counts.frames}
          </div>
          <div className="row wrap" style={{ marginTop: 8, gap: 6, fontSize: 12 }}>
            <span className="pill ok">✓ {p.counts.objects_accepted}</span>
            <span className="pill info">✎ {p.counts.objects_corrected}</span>
            <span className="pill info">+ {p.counts.objects_added}</span>
            <span className="pill danger">✕ {p.counts.objects_rejected}</span>
          </div>
        </section>

        <section className="card card-pad stack" aria-label="Выбранный объект">
          <div className="section-title">Объекты на кадре</div>
          {(frame?.objects ?? []).length === 0 && <p className="muted" style={{ margin: 0 }}>Claude ничего не нашёл. Если объект есть — добавьте его рамкой (B).</p>}
          <div className="stack" style={{ gap: 6 }}>
            {(frame?.objects ?? []).map((o) => {
              const st = STATE_STYLE[o.state];
              return (
                <button key={o.id} className={`obj-row ${o.id === selected ? "selected" : ""}`} onClick={() => setSelected(o.id)}>
                  <span style={{ color: st.color, fontWeight: 800, width: 14 }}>{st.glyph}</span>
                  <span>{labels[o.cls] ?? o.cls}</span>
                  <span className="spacer" />
                  <span className="faint" style={{ fontSize: 12 }}>
                    {st.word}
                  </span>
                </button>
              );
            })}
          </div>
          {obj && (
            <>
              <dl className="kv">
                <dt>Класс</dt>
                <dd>
                  <select
                    className="select"
                    style={{ padding: "4px 8px" }}
                    value={obj.cls}
                    onChange={(e) => void mutate(() => api.objectAction(p.id, obj.id, "correct", { cls: e.target.value }), true)}
                    aria-label="Класс объекта"
                  >
                    {classes.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.label_ru}
                      </option>
                    ))}
                  </select>
                </dd>
                <dt>Источник</dt>
                <dd>
                  {obj.source === "claude"
                    ? `Claude · ${obj.provenance?.model ?? ""} · ключ ${obj.provenance?.key_slot ?? "?"}${obj.provenance?.cached ? " · из кэша" : ""}`
                    : "Вы (добавлено вручную)"}
                </dd>
                <dt>Кадр</dt>
                <dd className="mono">
                  #{frame?.frame_no} · {timecode(frame?.t ?? 0)}
                </dd>
                {obj.confidence !== null && (
                  <>
                    <dt>Уверенность</dt>
                    <dd className="mono">{obj.confidence.toFixed(2)}</dd>
                  </>
                )}
                {obj.note && (
                  <>
                    <dt>Заметка</dt>
                    <dd>{obj.note}</dd>
                  </>
                )}
                {obj.original_box && obj.state === "corrected" && (
                  <>
                    <dt>Было</dt>
                    <dd className="mono" style={{ fontSize: 12 }}>
                      {obj.original_box.map((v) => v.toFixed(3)).join(", ")}
                    </dd>
                    <dt>Стало</dt>
                    <dd className="mono" style={{ fontSize: 12 }}>
                      {obj.box.map((v) => v.toFixed(3)).join(", ")}
                    </dd>
                  </>
                )}
              </dl>
              <div className="row wrap" style={{ gap: 6 }}>
                <button className="btn sm ok" onClick={accept} disabled={obj.state === "accepted"}>
                  <Check size={15} aria-hidden /> Принять <span className="kbd">A</span>
                </button>
                <button
                  className="btn sm"
                  onClick={() => ws.toast("Перетащите рамку или её углы на кадре — правка сохранится сразу")}
                  title="Перетащите рамку или её углы"
                >
                  <Pencil size={15} aria-hidden /> Исправить
                </button>
                <button className="btn sm danger" onClick={reject} disabled={obj.state === "rejected"}>
                  <X size={15} aria-hidden /> Отклонить <span className="kbd">R</span>
                </button>
              </div>
            </>
          )}
          {frame && openCount === 0 && frame.status !== "validated" && (
            <button className="btn primary" onClick={markReviewed}>
              <Check size={16} aria-hidden /> Кадр проверен <span className="kbd">Enter</span>
            </button>
          )}
          {frame?.status === "validated" && nextInQueue() && (
            <button className="btn primary" onClick={() => goFrame(nextInQueue())}>
              Следующий спорный / непроверенный <span className="kbd">N</span>
            </button>
          )}
        </section>

        <section className="card card-pad stack" aria-label="История правок кадра">
          <div className="section-title">Что сохранено для следующей версии</div>
          {(frame?.history ?? []).length === 0 ? (
            <p className="muted" style={{ margin: 0, fontSize: 14 }}>
              Правок на этом кадре пока нет.
            </p>
          ) : (
            <ul className="history">
              {(frame?.history ?? []).map((r) => (
                <li key={r.id} style={{ opacity: r.undone ? 0.5 : 1 }}>
                  <span className="mono faint" style={{ fontSize: 11 }}>
                    {new Date(r.at * 1000).toLocaleTimeString("ru-RU")}
                  </span>{" "}
                  {describeRevision(r, labels)}
                  {r.undone ? " (отменено)" : ""}
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="card card-pad stack" aria-label="Датасет">
          <div className="section-title">Версия датасета</div>
          <p className="muted" style={{ margin: 0, fontSize: 13 }}>
            В датасет попадают только проверенные кадры: принятые, исправленные и добавленные рамки. Отклонённые
            предложения остаются в истории.
          </p>
          <button className="btn" onClick={() => void buildDataset()} disabled={busy || p.counts.frames_validated === 0}>
            <Database size={16} aria-hidden /> Собрать и экспортировать
          </button>
          {datasets.map((d) => (
            <div key={d.id} className="row" style={{ fontSize: 13 }}>
              <span className="pill accent mono">v{d.version}</span>
              <span className="muted">
                {d.stats.train}+{d.stats.val} кадров · {d.stats.boxes} рамок · ✎{d.stats.corrected}
              </span>
              <div className="spacer" />
              <a className="btn sm ghost" href={d.download_url} download aria-label={`Скачать датасет v${d.version}`}>
                <Download size={15} />
              </a>
            </div>
          ))}
          {datasets.length > 0 && (
            <button className="btn sm ghost" style={{ justifySelf: "start" }} onClick={() => ws.go("train")}>
              <Plus size={14} aria-hidden /> К обучению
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
