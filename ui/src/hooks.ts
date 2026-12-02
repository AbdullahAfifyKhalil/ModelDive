import { type DependencyList, useCallback, useEffect, useRef, useState } from "react";
import { runJob } from "./api";

interface Async<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
}

/** Load something whenever `deps` change, ignoring responses that arrive out of date. */
export function useAsync<T>(load: (() => Promise<T>) | null, deps: DependencyList): Async<T> {
  const [state, setState] = useState<Async<T>>({ data: null, error: null, loading: load !== null });
  useEffect(() => {
    if (!load) {
      setState({ data: null, error: null, loading: false });
      return;
    }
    let current = true;
    setState({ data: null, error: null, loading: true });
    load().then(
      (data) => current && setState({ data, error: null, loading: false }),
      (error: Error) => current && setState({ data: null, error: error.message, loading: false }),
    );
    return () => {
      current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}

export interface JobState<T> {
  status: "idle" | "running" | "done" | "error";
  progress: number;
  message: string;
  result: T | null;
  /** Something the job shared while still running. */
  partial?: unknown;
  error: string | null;
}

const IDLE = { status: "idle", progress: 0, message: "", result: null, error: null } as const;

/** Run a background analysis, exposing its progress and letting the caller cancel it. */
export function useJob<T>() {
  const [state, setState] = useState<JobState<T>>(IDLE);
  const controller = useRef<AbortController | null>(null);

  const cancel = useCallback(() => {
    controller.current?.abort();
    controller.current = null;
    setState((s) => (s.status === "running" ? IDLE : s));
  }, []);

  const start = useCallback((analyzer: string, models: string[], params: Record<string, unknown> = {}) => {
    controller.current?.abort();
    const mine = new AbortController();
    controller.current = mine;
    setState({ ...IDLE, status: "running" });
    runJob<T>(analyzer, models, params, (progress, message, partial) => {
      if (controller.current === mine) setState((s) => ({ ...s, progress, message, partial: partial ?? s.partial }));
    }, mine.signal).then(
      (result) => {
        if (controller.current === mine) setState({ ...IDLE, status: "done", progress: 1, result });
      },
      (error: Error) => {
        if (controller.current === mine && error.name !== "AbortError") {
          setState({ ...IDLE, status: "error", error: error.message });
        }
      },
    );
  }, []);

  useEffect(() => () => controller.current?.abort(), []);
  return { state, start, cancel };
}
