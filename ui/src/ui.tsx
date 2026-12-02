// Small presentational pieces shared by the views.

import type { ReactNode } from "react";
import type { JobState } from "./hooks";
import { Info } from "./Knowledge";

interface TileProps {
  label: string;
  value: ReactNode;
  hint?: string;
  /** Knowledge entry explaining this figure. */
  k?: string;
  /** The underlying number, when the entry can interpret it. */
  raw?: number | null;
}

export function Tile({ label, value, hint, k, raw }: TileProps) {
  return (
    <div className="tile" title={hint}>
      <div className="tile-label">
        <span className="ellipsis">{label}</span>
        {k && <Info k={k} value={raw} />}
      </div>
      <div className="tile-value">{value}</div>
    </div>
  );
}

interface SectionProps {
  title: string;
  /** Knowledge entry explaining this section. */
  k?: string;
  aside?: ReactNode;
  children: ReactNode;
}

export function Section({ title, k, aside, children }: SectionProps) {
  return (
    <section className="section">
      <header>
        <h2>
          {title}
          {k && <Info k={k} />}
        </h2>
        {aside}
      </header>
      {children}
    </section>
  );
}

const ICONS = { error: "✕", warning: "!", info: "i", good: "✓" } as const;
const LABELS = { error: "Error", warning: "Warning", info: "Note", good: "OK" } as const;

/** A status is never colour alone: it always carries an icon and a word. */
export function Status({ level, children }: { level: keyof typeof ICONS; children?: ReactNode }) {
  return (
    <span className={`status status-${level}`}>
      <i aria-hidden="true">{ICONS[level]}</i>
      <b>{LABELS[level]}</b>
      {children}
    </span>
  );
}

export function Notice({ level = "info", children }: { level?: keyof typeof ICONS; children: ReactNode }) {
  return (
    <p className="notice">
      <Status level={level} /> <span>{children}</span>
    </p>
  );
}

export function Spinner({ label }: { label: string }) {
  return (
    <p className="muted spinner" role="status">
      {label}
    </p>
  );
}

export function JobProgress({ job, onCancel }: { job: JobState<unknown>; onCancel: () => void }) {
  return (
    <div className="progress" role="status">
      <progress value={job.progress} max={1} />
      <span className="muted ellipsis">{job.message || "Starting"}</span>
      <button onClick={onCancel}>Cancel</button>
    </div>
  );
}

/** Explains an optional feature that is not installed, with the command that adds it. */
export function Unavailable({ title, hint, k }: { title: string; hint: string | null; k?: string }) {
  const [text, command] = (hint ?? "").split("Install it with: ");
  return (
    <div className="empty">
      <h2>
        {title} is not installed
        {k && <Info k={k} />}
      </h2>
      <p>{text || "This optional feature is not available."}</p>
      {command && <pre>{command}</pre>}
      <p className="muted">Restart ModelDive after installing.</p>
    </div>
  );
}
