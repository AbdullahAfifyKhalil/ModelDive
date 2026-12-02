import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { bytes } from "./format";
import { useAsync } from "./hooks";
import { Notice } from "./ui";

const RECENT_KEY = "modeldive-recent";

export function recentPaths(): string[] {
  try {
    return JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]");
  } catch {
    return [];
  }
}

export function rememberPath(path: string) {
  try {
    const next = [path, ...recentPaths().filter((p) => p !== path)].slice(0, 6);
    localStorage.setItem(RECENT_KEY, JSON.stringify(next));
  } catch {
    /* storage unavailable: recents are a convenience only */
  }
}

interface Props {
  onOpen: (path: string) => void;
  onClose: () => void;
  /** What the dialog is for, when it is not opening a model. */
  label?: string;
  busy: boolean;
  error: string | null;
}

export function OpenDialog({ onOpen, onClose, busy, error, label = "Open a model" }: Props) {
  const [folder, setFolder] = useState<string | undefined>(() => {
    const last = recentPaths()[0];
    return last ? last.replace(/[\\/][^\\/]*$/, "") || undefined : undefined;
  });
  const [typed, setTyped] = useState("");
  const listing = useAsync(() => api.browse(folder), [folder]);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    input.current?.focus();
  }, []);
  useEffect(() => {
    if (listing.data) setTyped(listing.data.path);
  }, [listing.data]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const data = listing.data;
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="dialog" role="dialog" aria-modal="true" aria-label={label}>
        <form
          className="dialog-path"
          onSubmit={(e) => {
            e.preventDefault();
            if (typed.trim()) onOpen(typed.trim());
          }}
        >
          <input
            ref={input}
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
            placeholder="Path to a model file or folder"
            spellCheck={false}
            aria-label="Model path"
          />
          <button className="primary" disabled={busy || !typed.trim()}>
            {busy ? "Opening…" : "Open"}
          </button>
        </form>
        {error && <Notice level="error">{error}</Notice>}
        <div className="dialog-body">
          <nav className="dialog-roots" aria-label="Places">
            {data?.roots.map((root) => (
              <button key={root.path} className="link" onClick={() => setFolder(root.path)}>
                {root.name}
              </button>
            ))}
          </nav>
          <div className="dialog-list">
            {listing.error && <Notice level="error">{listing.error}</Notice>}
            {data?.parent && (
              <button className="entry" onClick={() => setFolder(data.parent!)}>
                <span className="entry-icon">↑</span> Parent folder
              </button>
            )}
            {data?.entries.map((entry) => (
              <button
                key={entry.path}
                className="entry"
                onClick={() => (entry.kind === "folder" ? setFolder(entry.path) : onOpen(entry.path))}
                onContextMenu={(e) => {
                  // A model folder opens on click; right-click still lets you look inside it.
                  if (entry.kind === "model") {
                    e.preventDefault();
                    setFolder(entry.path);
                  }
                }}
              >
                <span className="entry-icon">{entry.kind === "file" ? "◆" : entry.kind === "model" ? "▣" : "▸"}</span>
                <span className="ellipsis">{entry.name}</span>
                <span className="muted entry-meta">
                  {entry.kind === "file" ? bytes(entry.size ?? 0) : entry.kind === "model" ? "model folder" : ""}
                </span>
              </button>
            ))}
            {data && data.entries.length === 0 && <p className="muted pad">No folders or model files here.</p>}
          </div>
        </div>
        <footer className="dialog-foot">
          <span className="muted">Supports .safetensors, .gguf, .onnx, .pt / .pth / .bin / .ckpt and model folders</span>
          <button onClick={onClose}>Cancel</button>
        </footer>
      </div>
    </div>
  );
}
