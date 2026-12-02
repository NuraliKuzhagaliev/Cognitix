import { Logo } from "../components/Logo";
import {
  ArrowUpRight,
  Bot,
  CheckCheck,
  Cpu,
  Factory,
  HardHat,
  Package,
  PenLine,
  ScanSearch,
  ShoppingCart,
  Truck,
  Warehouse,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useRef, type ReactNode } from "react";
import { useT, type MsgKey } from "../i18n";
import { jumpTo, usePrefersReducedMotion } from "./motion";

const REPO = "https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix";

/* ---------- hero video: real detector output inside a viewfinder ---------- */

function timecode(s: number): string {
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  const fr = Math.floor((s % 1) * 25);
  return `00:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}:${String(fr).padStart(2, "0")}`;
}

export function HeroVideo() {
  const t = useT();
  const reduce = usePrefersReducedMotion();
  const video = useRef<HTMLVideoElement>(null);
  const tc = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const v = video.current;
    if (!v) return;
    v.muted = true; // React sets the property late; autoplay needs it before play()
    v.play().catch(() => {
      /* autoplay blocked: the poster stays visible */
    });
  }, [reduce]);

  return (
    <figure className="lp-viewer">
      <div className="lp-viewer-frame">
        {reduce ? (
          <img src="/media/hero.jpg" width={1280} height={720} alt={t("lp.video.label")} />
        ) : (
          <video
            ref={video}
            src="/media/hero.mp4"
            poster="/media/hero.jpg"
            width={1280}
            height={720}
            muted
            autoPlay
            loop
            playsInline
            preload="metadata"
            aria-label={t("lp.video.label")}
            onTimeUpdate={(e) => {
              if (tc.current) tc.current.textContent = timecode(e.currentTarget.currentTime);
            }}
          />
        )}
        <span className="lp-corner tl" aria-hidden />
        <span className="lp-corner tr" aria-hidden />
        <span className="lp-corner bl" aria-hidden />
        <span className="lp-corner br" aria-hidden />
        {!reduce && <span className="lp-scan" aria-hidden />}
        <div className="lp-hud lp-hud-top" aria-hidden>
          <span className="lp-hud-label">
            <span className="lp-rec" /> {t("lp.hud.clip")}
          </span>
          <span className="spacer" />
          <span className="mono">{t("lp.hud.model")}</span>
        </div>
        <div className="lp-hud lp-hud-bottom mono" aria-hidden>
          <span ref={tc}>00:00:00:00</span>
          <span className="spacer" />
          <span>~20.8 ms / frame</span>
        </div>
      </div>
      <figcaption>{t("lp.video.caption")}</figcaption>
      <ul className="lp-facts">
        <li>
          <b>5/5</b>
          <span>{t("lp.fact.audit")}</span>
        </li>
        <li>
          <b>880 s</b>
          <span>{t("lp.fact.train")}</span>
        </li>
        <li>
          <b>~48 FPS</b>
          <span>{t("lp.fact.fps")}</span>
        </li>
      </ul>
    </figure>
  );
}

/* ---------- section heading ---------- */

function Head({ eyebrow, title, sub, id }: { eyebrow: MsgKey; title: MsgKey; sub?: MsgKey; id: string }) {
  const t = useT();
  return (
    <header className="lp-head reveal">
      <p className="lp-eyebrow">{t(eyebrow)}</p>
      <h2 id={id}>{t(title)}</h2>
      {sub && <p className="lp-lead">{t(sub)}</p>}
    </header>
  );
}

/* ---------- how it works ---------- */

const STEPS: { id: string; title: MsgKey; body: MsgKey; icon: LucideIcon }[] = [
  { id: "describe", title: "stage.describe", body: "how.describe", icon: PenLine },
  { id: "discover", title: "stage.discover", body: "how.discover", icon: ScanSearch },
  { id: "validate", title: "stage.validate", body: "how.validate", icon: CheckCheck },
  { id: "agents-step", title: "nav.agents", body: "how.agents", icon: Bot },
  { id: "train", title: "stage.train", body: "how.train", icon: Cpu },
  { id: "deploy", title: "stage.deploy", body: "how.deploy", icon: Package },
];

export function Pipeline() {
  const t = useT();
  return (
    <section className="lp-section" id="how" aria-labelledby="how-h">
      <Head eyebrow="how.eyebrow" title="how.title" sub="how.sub" id="how-h" />
      <ol className="lp-steps reveal">
        <span className="lp-track" aria-hidden>
          <span className="lp-track-fill" />
        </span>
        {STEPS.map((s, i) => (
          <li key={s.id} id={`step-${s.id}`} className="lp-step" style={{ ["--i" as string]: i }}>
            <span className="lp-step-dot" aria-hidden>
              <s.icon size={18} />
            </span>
            <span className="lp-step-n mono">{String(i + 1).padStart(2, "0")}</span>
            <h3>{t(s.title)}</h3>
            <p>{t(s.body)}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}

/* ---------- agents ---------- */

const ML_LOG: { tool: string; note: MsgKey; tone: "bad" | "ok" | "wait" | "plain" }[] = [
  { tool: "write_code", note: "ag.t.rejected", tone: "bad" },
  { tool: "write_code", note: "ag.t.rewrite", tone: "plain" },
  { tool: "run_smoke_test", note: "ag.t.passed", tone: "ok" },
  { tool: "request_approval", note: "ag.t.wait", tone: "wait" },
  { tool: "APPROVED", note: "ag.t.approved", tone: "ok" },
];

export function AgentsBlock() {
  const t = useT();
  return (
    <section className="lp-section" id="agents" aria-labelledby="agents-h">
      <Head eyebrow="ag.eyebrow" title="ag.title" sub="ag.sub" id="agents-h" />
      <div className="lp-agents">
        <div className="lp-agent-cards">
          <article className="lp-agent reveal">
            <div className="lp-agent-top">
              <span className="lp-agent-icon" aria-hidden>
                <ScanSearch size={18} />
              </span>
              <h3>{t("ag.auditor")}</h3>
            </div>
            <p>{t("ag.auditor.body")}</p>
            <div className="lp-agent-stat">
              <span className="lp-big mono">5/5</span>
              <span className="muted">{t("ag.auditor.stat")}</span>
            </div>
          </article>
          <article className="lp-agent reveal">
            <div className="lp-agent-top">
              <span className="lp-agent-icon" aria-hidden>
                <Bot size={18} />
              </span>
              <h3>{t("ag.ml")}</h3>
            </div>
            <p>{t("ag.ml.body")}</p>
            <ol className="lp-log">
              {ML_LOG.map((l, i) => (
                <li key={i} className={`tone-${l.tone}`} style={{ ["--i" as string]: i }}>
                  <code>{l.tool}</code>
                  <span>{t(l.note)}</span>
                </li>
              ))}
            </ol>
          </article>
        </div>
        <div className="lp-shots reveal">
          <figure className="lp-shot lp-shot-back">
            <img src="/media/app-agents.jpg" width={1440} height={900} loading="lazy" alt={t("ag.shot.agents")} />
          </figure>
          <figure className="lp-shot lp-shot-front">
            <img src="/media/app-validate.jpg" width={1440} height={900} loading="lazy" alt={t("ag.shot.validate")} />
          </figure>
        </div>
      </div>
    </section>
  );
}

/* ---------- measured results ---------- */

const RESULTS: { value: string; label: MsgKey; src: MsgKey }[] = [
  { value: "20.8", label: "res.speed", src: "res.speed.src" },
  { value: "~48", label: "res.fps", src: "res.fps.src" },
  { value: "1", label: "res.held", src: "res.held.src" },
  { value: "0", label: "res.fp", src: "res.fp.src" },
];

export function Results() {
  const t = useT();
  return (
    <section className="lp-section" id="results" aria-labelledby="results-h">
      <Head eyebrow="res.eyebrow" title="res.title" id="results-h" />
      <dl className="lp-results reveal">
        {RESULTS.map((r, i) => (
          <div key={r.label} className="lp-result" style={{ ["--i" as string]: i }}>
            <dt className="lp-num mono">{r.value}</dt>
            <dd>
              <span className="lp-result-label">{t(r.label)}</span>
              <span className="lp-result-src">{t(r.src)}</span>
            </dd>
          </div>
        ))}
      </dl>
      <p className="lp-note reveal">
        {t("res.note")}{" "}
        <a href={`${REPO}#results-on-real-clips`} target="_blank" rel="noreferrer">
          README <ArrowUpRight size={13} aria-hidden />
        </a>
      </p>
    </section>
  );
}

/* ---------- use cases ---------- */

const USES: { id: string; title: MsgKey; rule: MsgKey; icon: LucideIcon; tested?: boolean }[] = [
  { id: "uc-warehousing", title: "uc.warehousing", rule: "uc.warehousing.rule", icon: Warehouse, tested: true },
  { id: "uc-logistics", title: "uc.logistics", rule: "uc.logistics.rule", icon: Truck },
  { id: "uc-manufacturing", title: "uc.manufacturing", rule: "uc.manufacturing.rule", icon: Factory },
  { id: "uc-safety", title: "uc.safety", rule: "uc.safety.rule", icon: HardHat },
  { id: "uc-retail", title: "uc.retail", rule: "uc.retail.rule", icon: ShoppingCart },
];

export function UseCases() {
  const t = useT();
  return (
    <section className="lp-section" id="uses" aria-labelledby="uses-h">
      <Head eyebrow="uc.eyebrow" title="uc.title" sub="uc.sub" id="uses-h" />
      <ul className="lp-uses reveal">
        {USES.map((u) => (
          <li key={u.id} id={u.id} className={u.tested ? "tested" : ""}>
            <span className="lp-use-icon" aria-hidden>
              <u.icon size={20} />
            </span>
            <h3>{t(u.title)}</h3>
            <p className="lp-use-rule">«{t(u.rule)}»</p>
            <span className={`pill ${u.tested ? "lp-pill-ok" : ""}`}>{t(u.tested ? "uc.tested" : "uc.example")}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/* ---------- footer ---------- */

function GithubMark({ size = 18 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" aria-hidden>
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}

function Anchor({ to, children }: { to: string; children: ReactNode }) {
  return (
    <a href={`#${to}`} onClick={jumpTo(to)}>
      {children}
    </a>
  );
}

function Ext({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noreferrer">
      {children} <ArrowUpRight size={12} aria-hidden className="lp-ext" />
    </a>
  );
}

export function Footer() {
  const t = useT();
  return (
    <footer className="lp-footer">
      <div className="lp-footer-grid">
        <div className="lp-footer-brand">
          <div className="brand">
            <Logo /> Cognitix
          </div>
          <p>{t("f.tagline")}</p>
        </div>
        <nav aria-label={t("f.product")}>
          <h3>{t("f.product")}</h3>
          <Anchor to="step-describe">{t("stage.describe")}</Anchor>
          <Anchor to="step-validate">{t("stage.validate")}</Anchor>
          <Anchor to="agents">{t("nav.agents")}</Anchor>
          <Anchor to="step-train">{t("stage.train")}</Anchor>
          <Anchor to="step-deploy">{t("stage.deploy")} (edge)</Anchor>
        </nav>
        <nav aria-label={t("f.developers")}>
          <h3>{t("f.developers")}</h3>
          <Ext href={`${REPO}#readme`}>{t("f.docs")}</Ext>
          <Ext href={`${REPO}/blob/main/docs/agents.md`}>{t("f.harness")}</Ext>
          <Ext href={REPO}>{t("f.repo")}</Ext>
          <Ext href={`${REPO}#run-from-a-clean-clone-windows-powershell`}>{t("f.run")}</Ext>
        </nav>
        <nav aria-label={t("f.industries")}>
          <h3>{t("f.industries")}</h3>
          {USES.map((u) => (
            <Anchor key={u.id} to={u.id}>
              {t(u.title)}
            </Anchor>
          ))}
        </nav>
        <div>
          <h3>{t("f.models")}</h3>
          <ul className="lp-models">
            <li>
              Claude Opus 5.5 <span>{t("f.m.claude")}</span>
            </li>
            <li>
              YOLO11n <span>{t("f.m.yolo")}</span>
            </li>
            <li>
              ONNX Runtime <span>{t("f.m.onnx")}</span>
            </li>
            <li>
              OpenCV <span>{t("f.m.cv")}</span>
            </li>
          </ul>
        </div>
        <div>
          <h3>{t("f.project")}</h3>
          <p className="lp-footer-text">{t("f.team")}</p>
          <p className="lp-footer-text">
            {t("f.data")}:{" "}
            <a href="https://doi.org/10.17632/xjmtb22pff.1" target="_blank" rel="noreferrer">
              Safe and Unsafe Behaviours dataset
            </a>
            , O. Önal and E. Dandıl, CC BY 4.0
          </p>
        </div>
      </div>
      <div className="lp-footer-bar">
        <span>{t("f.copy")}</span>
        <a className="lp-gh" href={REPO} target="_blank" rel="noreferrer" aria-label={t("f.repo")}>
          <GithubMark />
        </a>
      </div>
    </footer>
  );
}
