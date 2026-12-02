import { createContext, useContext } from "react";
import type { Job, Project, Stage } from "../types";

export interface Selection {
  frameId: string | null;
  objectId: string | null;
}

export interface WsApi {
  project: Project;
  setProject: (p: Project) => void;
  reload: () => Promise<void>;
  jobs: Job[];
  latestJob: (kind: Job["kind"]) => Job | null;
  refreshJobs: () => Promise<void>;
  selection: Selection;
  select: (s: Partial<Selection>) => void;
  go: (stage: Stage, frame?: string | null) => void;
  routeFrame: string | null;
  disputedOnly: boolean;
  setDisputedOnly: (v: boolean) => void;
  toast: (msg: string) => void;
}

export const WsContext = createContext<WsApi | null>(null);

export function useWs(): WsApi {
  const ctx = useContext(WsContext);
  if (!ctx) throw new Error("useWs outside Workspace");
  return ctx;
}
