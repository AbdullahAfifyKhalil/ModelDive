import { useCallback, useEffect, useRef, useState } from "react";
import { api, bootstrap, type Capabilities, type ModelSummary } from "./api";
import { Code } from "./Code";
import { Lab } from "./Lab";
import { Logic } from "./Logic";
import { Architecture } from "./Architecture";
import { Experts } from "./Experts";
import { useAsync } from "./hooks";
import { GuideButton, Info, KnowledgeProvider } from "./Knowledge";
import { Live } from "./Live";
import { ModelMap } from "./ModelMap";
import { OpenDialog, recentPaths, rememberPath } from "./OpenDialog";
import { Notice, Spinner } from "./ui";
import { Compare, Graph, Health, Overview, Probe } from "./views";
import { Weights } from "./Weights";

const boot = bootstrap();

// id, label, and the knowledge entry that explains the tab
const TABS = [
  ["overview", "Overview", "feature.overview"],
  ["architecture", "Architecture", "feature.architecture"],
  ["code", "Code", "feature.code"],
  ["logic", "Logic", "feature.logic"],
  ["weights", "Weights", "feature.weights"],
  ["map", "Map", "feature.map"],
  ["experts", "Experts", "feature.experts"],
  ["health", "Health", "feature.health"],
  ["lab", "Lab", "feature.lab"],
  ["compare", "Compare", "feature.compare"],
  ["graph", "Graph", "feature.graph"],
  ["probe", "Probe", "feature.probe"],
  ["live", "Live", "feature.live"],
] as const;
type Tab = (typeof TABS)[number][0];
const isTab = (value: string | undefined): value is Tab => TABS.some(([id]) => id === value);

// -- Navigation -------------------------------------------------------------------------------
// Where the user is: which model, which tab, which tensor. It lives in the URL
// fragment and the browser's history, so Back, Forward and reload all work.

interface Route {
  model: string | null;
  tab: Tab;
  tensor: string | null;
}
const HOME: Route = { model: null, tab: "overview", tensor: null };

function toHash(route: Route): string {
  if (!route.model) return "#/";
  const tensor = route.tensor ? `/${encodeURIComponent(route.tensor)}` : "";
  return `#/${route.model}/${route.tab}${tensor}`;
}

function fromHash(hash: string): Route {
  const [model, tab, tensor] = hash.replace(/^#\/?/, "").split("/");
  if (!model || !isTab(tab)) return HOME;
  return { model, tab, tensor: tensor ? decodeURIComponent(tensor) : null };
}

interface ModelViewProps {
  summary: ModelSummary;
  others: ModelSummary[];
  caps: Capabilities;
  tab: Tab;
  tensor: string | null;
  onNavigate: (tab: Tab, tensor: string | null) => void;
  onOpenAnother: () => void;
}

function ModelView({ summary, others, caps, tab, tensor, onNavigate, onOpenAnother }: ModelViewProps) {
  const detail = useAsync(() => api.detail(summary.id), [summary.id]);
  // Panels mount on first visit and then stay mounted, so a finished scan or an
  // open Netron session survives switching tabs.
  const [visited, setVisited] = useState<Set<Tab>>(new Set([tab]));
  useEffect(() => setVisited((v) => (v.has(tab) ? v : new Set(v).add(tab))), [tab]);

  const show = (next: Tab) => onNavigate(next, tensor);
  const pick = (name: string) => onNavigate("weights", name);

  const model = detail.data;
  return (
    <>
      <div className="model-head">
        <div>
          <h1 title={summary.path}>{summary.name}</h1>
          <p className="muted">
            {summary.kind.label}
            {summary.kind.architecture ? ` · ${summary.kind.architecture}` : ""} · {summary.format}
          </p>
        </div>
        <nav className="tabs" aria-label="Views">
          {TABS.map(([id, label]) => (
            <button key={id} className={id === tab ? "tab active" : "tab"} aria-current={id === tab} onClick={() => show(id)}>
              {label}
            </button>
          ))}
          <Info k={TABS.find(([id]) => id === tab)![2]} />
        </nav>
      </div>
      {detail.loading && <div className="page"><Spinner label="Loading tensors" /></div>}
      {detail.error && <div className="page"><Notice level="error">{detail.error}</Notice></div>}
      {model &&
        TABS.filter(([id]) => visited.has(id)).map(([id]) => (
          <div key={id} className="panel" hidden={id !== tab}>
            {id === "overview" && <Overview model={model} onBrowse={() => show("weights")} />}
            {id === "architecture" && <Architecture model={model} />}
            {id === "code" && <Code model={model} />}
            {id === "logic" && <Logic model={model} onGo={(next, name) => isTab(next) && onNavigate(next, name ?? tensor)} />}
            {id === "weights" && <Weights model={model} selected={tensor} onSelect={pick} />}
            {id === "map" && <ModelMap model={model} onPick={pick} />}
            {id === "experts" && <Experts model={model} onPick={pick} />}
            {id === "lab" && <Lab model={model} />}
            {id === "health" && <Health model={model} onPick={pick} />}
            {id === "compare" && <Compare model={model} others={others} onOpenAnother={onOpenAnother} onPick={pick} />}
            {id === "graph" && <Graph model={model} caps={caps} />}
            {id === "probe" && <Probe model={model} caps={caps} />}
            {id === "live" && <Live model={model} caps={caps} />}
          </div>
        ))}
    </>
  );
}

export function App() {
  const caps = useAsync(api.capabilities, []);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [route, setRoute] = useState<Route>(() => fromHash(window.location.hash));
  // How many steps back still lead somewhere inside the app.
  const [depth, setDepth] = useState(0);
  // The tab and tensor each model was last on, so switching models returns to where you were.
  const lastView = useRef(new Map<string, { tab: Tab; tensor: string | null }>());
  const [dialog, setDialog] = useState(false);
  const [busy, setBusy] = useState(false);
  const [openError, setOpenError] = useState<string | null>(null);

  const current = useRef(route);
  current.current = route;

  const go = useCallback((next: Route, replace = false) => {
    const now = current.current;
    if (now.model === next.model && now.tab === next.tab && now.tensor === next.tensor) return;
    const steps = (history.state?.depth ?? 0) + (replace ? 0 : 1);
    history[replace ? "replaceState" : "pushState"]({ route: next, depth: steps }, "", toHash(next));
    current.current = next;
    setDepth(steps);
    setRoute(next);
    if (next.model) lastView.current.set(next.model, { tab: next.tab, tensor: next.tensor });
  }, []);

  useEffect(() => {
    // Give the page we started on a history entry of its own to come back to.
    history.replaceState({ route: fromHash(window.location.hash), depth: 0 }, "", window.location.hash || "#/");
    const onPop = (event: PopStateEvent) => {
      const next: Route = event.state?.route ?? fromHash(window.location.hash);
      setRoute(next);
      setDepth(event.state?.depth ?? 0);
      if (next.model) lastView.current.set(next.model, { tab: next.tab, tensor: next.tensor });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const showModel = useCallback(
    (id: string, replace = false) => go({ model: id, ...(lastView.current.get(id) ?? { tab: "overview", tensor: null }) }, replace),
    [go],
  );

  const open = useCallback(async (path: string) => {
    setBusy(true);
    setOpenError(null);
    try {
      const summary = await api.open(path);
      setModels((current) => (current.some((m) => m.id === summary.id) ? current : [...current, summary]));
      showModel(summary.id);
      rememberPath(summary.path);
      setDialog(false);
    } catch (error) {
      setOpenError((error as Error).message);
      setDialog(true);
    } finally {
      setBusy(false);
    }
  }, [showModel]);

  useEffect(() => {
    // Models stay open on the server across a page reload.
    api.models().then((existing) => {
      setModels((current) => [...existing.filter((e) => !current.some((m) => m.id === e.id)), ...current]);
      const wanted = fromHash(window.location.hash).model;
      // The address may name a model that has since been closed; fall back to one that is open.
      if (!existing.some((m) => m.id === wanted) && existing[0] && !boot.open) showModel(existing[0].id, true);
      if (boot.open) void open(boot.open);
    }, () => {});
  }, [open, showModel]);

  const close = (id: string) => {
    void api.close(id).catch(() => {});
    lastView.current.delete(id);
    const remaining = models.filter((m) => m.id !== id);
    setModels(remaining);
    if (id === route.model) {
      const next = remaining[remaining.length - 1];
      if (next) showModel(next.id, true);
      else go(HOME, true);
    }
  };

  const showDialog = () => {
    setOpenError(null);
    setDialog(true);
  };

  const active = models.find((m) => m.id === route.model) ?? null;

  return (
    <KnowledgeProvider>
    <div className="app">
      <header className="topbar">
        <button className="back" onClick={() => history.back()} disabled={depth === 0} aria-label="Back" title="Back to the previous view">
          ←
        </button>
        <span className="brand">ModelDive</span>
        <nav className="models" aria-label="Open models">
          {models.map((m) => (
            <span key={m.id} className={m.id === active?.id ? "model-tab active" : "model-tab"}>
              <button onClick={() => showModel(m.id)} title={m.path}>{m.name}</button>
              <button className="x" onClick={() => close(m.id)} aria-label={`Close ${m.name}`}>×</button>
            </span>
          ))}
        </nav>
        <GuideButton />
        <button onClick={showDialog}>Open model</button>
      </header>

      <main>
        {caps.error && (
          <div className="empty">
            <h2>Cannot reach ModelDive</h2>
            <p>{caps.error}</p>
            <p className="muted">Start it from a terminal with <code>modeldive</code> and use the link it prints.</p>
          </div>
        )}
        {caps.data && models.length === 0 && (
          <div className="empty welcome">
            <h1>Look inside a model</h1>
            <p>
              Open the weights of a language, vision, audio or video model to see how it is built, how its values
              are distributed and whether anything looks wrong.
            </p>
            <button className="primary" onClick={showDialog}>Open model</button>
            {recentPaths().length > 0 && (
              <div className="recent">
                <h3>Recent</h3>
                {recentPaths().map((path) => (
                  <button key={path} className="link ellipsis rtl" onClick={() => open(path)} disabled={busy}>{path}</button>
                ))}
              </div>
            )}
            {openError && !dialog && <Notice level="error">{openError}</Notice>}
            <p className="muted small">
              {caps.data.readers.filter((r) => r.available.ok).map((r) => r.title).join(" · ")}
            </p>
          </div>
        )}
        {caps.data &&
          models.map((m) => {
            const view = m.id === active?.id ? route : (lastView.current.get(m.id) ?? HOME);
            return (
              <div key={m.id} className="model" hidden={m.id !== active?.id}>
                <ModelView
                  summary={m}
                  caps={caps.data!}
                  others={models.filter((o) => o.id !== m.id)}
                  tab={view.tab}
                  tensor={view.tensor}
                  onNavigate={(tab, tensor) => go({ model: m.id, tab, tensor })}
                  onOpenAnother={showDialog}
                />
              </div>
            );
          })}
      </main>

      {dialog && <OpenDialog onOpen={open} onClose={() => setDialog(false)} busy={busy} error={openError} />}
    </div>
    </KnowledgeProvider>
  );
}
