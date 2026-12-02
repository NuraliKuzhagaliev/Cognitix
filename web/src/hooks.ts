import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Job } from "./types";

const ACTIVE = new Set(["queued", "running"]);

/** Polls project jobs while any is active; calls onFinish(job) once when a job leaves the active state. */
export function useJobs(pid: string, onFinish?: (job: Job) => void) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const seen = useRef<Map<string, string>>(new Map());
  const finishRef = useRef(onFinish);
  finishRef.current = onFinish;

  const refresh = useCallback(async () => {
    try {
      const list = await api.jobs(pid);
      for (const j of list) {
        const prev = seen.current.get(j.id);
        if (prev && ACTIVE.has(prev) && !ACTIVE.has(j.status)) finishRef.current?.(j);
        seen.current.set(j.id, j.status);
      }
      setJobs(list);
    } catch {
      /* network errors surface elsewhere; keep last state */
    }
  }, [pid]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const anyActive = jobs.some((j) => ACTIVE.has(j.status));
  useEffect(() => {
    const id = window.setInterval(() => void refresh(), anyActive ? 900 : 5000);
    return () => window.clearInterval(id);
  }, [refresh, anyActive]);

  const latest = (kind: Job["kind"]) => jobs.find((j) => j.kind === kind) ?? null;
  return { jobs, refresh, latest, anyActive };
}

export function isActive(job: Job | null): boolean {
  return !!job && ACTIVE.has(job.status);
}
