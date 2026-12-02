import { useEffect, useState } from "react";
import { Home } from "./components/Home";
import { Workspace } from "./components/Workspace";
import type { Stage } from "./types";

export interface Route {
  pid: string | null;
  stage: Stage | null;
  /** Non-stage workspace screens (not part of the stage pipeline). */
  view: "agents" | null;
  frame: string | null;
}

const STAGES: Stage[] = ["describe", "discover", "validate", "train", "deploy", "improve"];

function parse(hash: string): Route {
  const [path, query = ""] = hash.replace(/^#/, "").split("?");
  const parts = path.split("/").filter(Boolean);
  const params = new URLSearchParams(query);
  if (parts[0] === "p" && parts[1]) {
    const stage = STAGES.includes(parts[2] as Stage) ? (parts[2] as Stage) : null;
    const view = parts[2] === "agents" ? "agents" : null;
    return { pid: parts[1], stage, view, frame: params.get("frame") };
  }
  return { pid: null, stage: null, view: null, frame: null };
}

export function navigate(pid: string | null, stage?: Stage | null, frame?: string | null): void {
  if (!pid) {
    window.location.hash = "#/";
    return;
  }
  const q = frame ? `?frame=${encodeURIComponent(frame)}` : "";
  window.location.hash = `#/p/${pid}/${stage ?? ""}${q}`;
}

export function navigateAgents(pid: string): void {
  window.location.hash = `#/p/${pid}/agents`;
}

export function App() {
  const [route, setRoute] = useState<Route>(() => parse(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parse(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  if (route.pid) return <Workspace key={route.pid} route={route} />;
  return <Home />;
}
