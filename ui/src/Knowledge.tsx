// The knowledge layer in the UI: an <Info> button beside anything that needs
// explaining, and a searchable Guide holding every entry.

import {
  createContext,
  type MouseEvent,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { api, type KnowledgeEntry } from "./api";
import { num } from "./format";

interface Knowledge {
  entries: Map<string, KnowledgeEntry>;
  openGuide: (id?: string) => void;
}

const Context = createContext<Knowledge>({ entries: new Map(), openGuide: () => {} });

const KIND_TITLES: [string, string][] = [
  ["feature", "Features"],
  ["metric", "Numbers"],
  ["chart", "Charts"],
  ["concept", "Concepts"],
  ["format", "File formats"],
  ["tool", "Tools"],
  ["architecture", "Model architectures"],
  ["technique", "Techniques"],
];

/** The interpretation of `value` for this entry, mirroring Entry.read on the server. */
function reading(entry: KnowledgeEntry, value: number | null | undefined): string | null {
  if (value === null || value === undefined || !Number.isFinite(value)) return null;
  return entry.readings.find((r) => r.below === null || value < r.below)?.text ?? null;
}

function rangeLabel(entry: KnowledgeEntry, index: number): string {
  const upper = entry.readings[index].below;
  const lower = index > 0 ? entry.readings[index - 1].below : null;
  if (lower === null && upper !== null) return `Below ${num(upper, 3)}`;
  if (upper === null) return lower === null ? "Any value" : `${num(lower, 3)} and above`;
  return `${num(lower, 3)} to ${num(upper, 3)}`;
}

export function KnowledgeProvider({ children }: { children: ReactNode }) {
  const [entries, setEntries] = useState<Map<string, KnowledgeEntry>>(new Map());
  const [guide, setGuide] = useState<{ open: boolean; id: string | null }>({ open: false, id: null });
  useEffect(() => {
    api.knowledge().then((list) => setEntries(new Map(list.map((e) => [e.id, e]))), () => {});
  }, []);
  const openGuide = useCallback((id?: string) => setGuide({ open: true, id: id ?? null }), []);
  const value = useMemo(() => ({ entries, openGuide }), [entries, openGuide]);
  return (
    <Context.Provider value={value}>
      {children}
      {guide.open && (
        <Guide
          selected={guide.id}
          onSelect={(id) => setGuide({ open: true, id })}
          onClose={() => setGuide({ open: false, id: null })}
        />
      )}
    </Context.Provider>
  );
}

/** Every knowledge entry, by id. */
export function useKnowledge() {
  return useContext(Context).entries;
}

export function GuideButton() {
  const { openGuide } = useContext(Context);
  return <button onClick={() => openGuide()}>Guide</button>;
}

const POPOVER_WIDTH = 320;

interface InfoProps {
  /** Id of the knowledge entry. Unknown ids render nothing. */
  k: string;
  /** The number being shown, so the popover can say what this particular value means. */
  value?: number | null;
}

/** A small "?" that explains the thing next to it. */
export function Info({ k, value }: InfoProps) {
  const { entries, openGuide } = useContext(Context);
  const entry = entries.get(k);
  const button = useRef<HTMLButtonElement>(null);
  const popover = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<{ left: number; top: number } | null>(null);

  useLayoutEffect(() => {
    if (!open || !button.current || !popover.current) return;
    const anchor = button.current.getBoundingClientRect();
    const height = popover.current.offsetHeight;
    const left = Math.max(8, Math.min(anchor.left - 12, window.innerWidth - POPOVER_WIDTH - 8));
    const below = anchor.bottom + 6;
    // Flip above the button when there is no room underneath.
    const top = below + height > window.innerHeight - 8 ? Math.max(8, anchor.top - height - 6) : below;
    setPosition({ left, top });
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const close = () => setOpen(false);
    const onDown = (e: Event) => {
      const target = e.target as Node;
      if (!popover.current?.contains(target) && !button.current?.contains(target)) close();
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    const onScroll = (e: Event) => !popover.current?.contains(e.target as Node) && close();
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    document.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("resize", close);
    };
  }, [open]);

  if (!entry) return null;
  const yours = reading(entry, value);
  // Info buttons sit inside clickable things (summaries, table headers); keep the click to ourselves.
  const toggle = (e: MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setPosition(null);
    setOpen((o) => !o);
  };

  return (
    <>
      <button ref={button} type="button" className="info" aria-label={`What is ${entry.title}?`} aria-expanded={open} onClick={toggle}>
        ?
      </button>
      {open && (
        <div
          ref={popover}
          className="popover"
          role="dialog"
          aria-label={entry.title}
          style={{ width: POPOVER_WIDTH, ...(position ?? { left: 0, top: 0, visibility: "hidden" }) }}
          onClick={(e) => e.stopPropagation()}
        >
          <h3>{entry.title}</h3>
          <p>{entry.what}</p>
          {yours && (
            <p className="yours">
              <b>This value.</b> {yours}
            </p>
          )}
          {!yours && entry.meaning && <p className="muted">{entry.meaning}</p>}
          <button
            className="link"
            onClick={() => {
              setOpen(false);
              openGuide(entry.id);
            }}
          >
            More in the guide
          </button>
        </div>
      )}
    </>
  );
}

// -- Guide ---------------------------------------------------------------------------------

function EntryView({ entry, onSelect }: { entry: KnowledgeEntry; onSelect: (id: string | null) => void }) {
  const { entries } = useContext(Context);
  const blocks: [string, string][] = [
    ["What it is", entry.what],
    ["How to read it", entry.meaning],
    ["Why it matters", entry.why],
    ["How it works", entry.how],
  ];
  return (
    <article className="guide-entry">
      <button className="link" onClick={() => onSelect(null)}>
        ← All topics
      </button>
      <h2>{entry.title}</h2>
      {blocks.map(([heading, text]) =>
        text ? (
          <section key={heading}>
            <h3>{heading}</h3>
            <p>{text}</p>
            {heading === "How to read it" && entry.readings.length > 0 && (
              <dl className="readings">
                {entry.readings.map((r, i) => (
                  <div key={i}>
                    <dt>{rangeLabel(entry, i)}</dt>
                    <dd>{r.text}</dd>
                  </div>
                ))}
              </dl>
            )}
          </section>
        ) : null,
      )}
      {entry.related.length > 0 && (
        <section>
          <h3>Related</h3>
          <p className="chips">
            {entry.related.map((id) => (
              <button key={id} onClick={() => onSelect(id)}>
                {entries.get(id)?.title ?? id}
              </button>
            ))}
          </p>
        </section>
      )}
      {entry.links.length > 0 && (
        <section>
          <h3>Further reading</h3>
          {entry.links.map((link) => (
            <p key={link.url}>
              <a href={link.url} target="_blank" rel="noreferrer">
                {link.label}
              </a>
            </p>
          ))}
        </section>
      )}
    </article>
  );
}

interface GuideProps {
  selected: string | null;
  onSelect: (id: string | null) => void;
  onClose: () => void;
}

function Guide({ selected, onSelect, onClose }: GuideProps) {
  const { entries } = useContext(Context);
  const [query, setQuery] = useState("");
  const body = useRef<HTMLDivElement>(null);
  const entry = selected ? entries.get(selected) : undefined;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  useEffect(() => {
    // Braces matter: scrollTo can return a Promise, which React would treat as a cleanup function.
    body.current?.scrollTo(0, 0);
  }, [selected]);

  const needle = query.trim().toLowerCase();
  const matches = [...entries.values()].filter(
    (e) => !needle || `${e.title} ${e.what} ${e.meaning} ${e.why}`.toLowerCase().includes(needle),
  );

  return (
    <aside className="guide" role="complementary" aria-label="Guide">
      <header>
        <h2>Guide</h2>
        <button onClick={onClose} aria-label="Close guide">
          Close
        </button>
      </header>
      <div className="guide-body" ref={body}>
        {entry ? (
          <EntryView entry={entry} onSelect={onSelect} />
        ) : (
          <>
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={`Search ${entries.size} topics`}
              aria-label="Search the guide"
              autoFocus
            />
            {matches.length === 0 && <p className="muted">Nothing matches.</p>}
            {KIND_TITLES.map(([kind, title]) => {
              const group = matches.filter((e) => e.kind === kind).sort((a, b) => a.title.localeCompare(b.title));
              if (group.length === 0) return null;
              return (
                <section key={kind}>
                  <h3>{title}</h3>
                  {group.map((e) => (
                    <button key={e.id} className="guide-item" onClick={() => onSelect(e.id)}>
                      <b>{e.title}</b>
                      <span className="muted">{e.what}</span>
                    </button>
                  ))}
                </section>
              );
            })}
          </>
        )}
      </div>
    </aside>
  );
}
