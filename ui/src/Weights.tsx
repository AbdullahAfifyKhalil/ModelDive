import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { api, type ModelDetail, type TensorInfo, type TreeNode } from "./api";
import { Heatmap, Histogram, LineChart } from "./charts";
import { bytes, count, integer, num, percent, shape } from "./format";
import { EmbeddingSpace } from "./EmbeddingSpace";
import { useAsync } from "./hooks";
import { Info } from "./Knowledge";
import { Notice, Section, Spinner, Tile } from "./ui";

// Plotly's 3D bundle is large, so it is fetched only when a 3D view is first opened.
const Surface3D = lazy(() => import("./Surface3D"));

const AUTO_SPECTRAL_ELEMENTS = 4_000_000;
const SEARCH_LIMIT = 400;

/** Fold chains like encoder > layer > 0 into one row when each step has a single child. */
function collapse(node: TreeNode): TreeNode {
  let current = node;
  let name = node.name;
  while (current.children.length === 1 && !current.tensor) {
    current = current.children[0];
    name = `${name}.${current.name}`;
  }
  return { ...current, name, children: current.children.map(collapse) };
}

interface TreeProps {
  node: TreeNode;
  path: string;
  depth: number;
  open: Set<string>;
  toggle: (path: string) => void;
  selected: string | null;
  onSelect: (name: string) => void;
  info: Map<string, TensorInfo>;
}

function TreeRows({ node, path, depth, open, toggle, selected, onSelect, info }: TreeProps) {
  const key = `${path}/${node.name}`;
  const indent = { paddingLeft: 10 + depth * 14 };
  if (node.tensor && node.children.length === 0) {
    const tensor = info.get(node.tensor);
    return (
      <button
        className={node.tensor === selected ? "row leaf selected" : "row leaf"}
        style={indent}
        onClick={() => onSelect(node.tensor!)}
        title={node.tensor}
      >
        <span className="ellipsis">{node.name}</span>
        <span className="muted row-meta">{tensor ? shape(tensor.shape) : ""}</span>
      </button>
    );
  }
  const isOpen = open.has(key);
  return (
    <>
      <button className="row" style={indent} onClick={() => toggle(key)} aria-expanded={isOpen}>
        <span className="caret">{isOpen ? "▾" : "▸"}</span>
        <span className="ellipsis">{node.name}</span>
        <span className="muted row-meta">{count(node.params)}</span>
      </button>
      {isOpen &&
        node.children.map((child) => (
          <TreeRows key={child.name} node={child} path={key} depth={depth + 1} open={open} toggle={toggle}
            selected={selected} onSelect={onSelect} info={info} />
        ))}
    </>
  );
}

interface Props {
  model: ModelDetail;
  selected: string | null;
  onSelect: (name: string) => void;
}

export function Weights({ model, selected, onSelect }: Props) {
  const [query, setQuery] = useState("");
  const roots = useMemo(() => model.tree.children.map(collapse), [model.tree]);
  const info = useMemo(() => new Map(model.tensors.map((t) => [t.name, t])), [model.tensors]);
  const [open, setOpen] = useState<Set<string>>(
    () => new Set(roots.length <= 3 ? roots.map((r) => `/${r.name}`) : []),
  );
  const toggle = (path: string) =>
    setOpen((previous) => {
      const next = new Set(previous);
      if (!next.delete(path)) next.add(path);
      return next;
    });

  const needle = query.trim().toLowerCase();
  const matches = useMemo(
    () => (needle ? model.tensors.filter((t) => t.name.toLowerCase().includes(needle)) : []),
    [needle, model.tensors],
  );
  const tensor = selected ? info.get(selected) : undefined;

  return (
    <div className="split">
      <aside className="pane">
        <input
          className="search"
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={`Filter ${integer(model.tensor_count)} tensors`}
          aria-label="Filter tensors by name"
        />
        <div className="rows">
          {needle ? (
            <>
              {matches.slice(0, SEARCH_LIMIT).map((t) => (
                <button key={t.name} className={t.name === selected ? "row leaf selected" : "row leaf"}
                  onClick={() => onSelect(t.name)} title={t.name}>
                  <span className="ellipsis rtl">{t.name}</span>
                  <span className="muted row-meta">{shape(t.shape)}</span>
                </button>
              ))}
              <p className="muted pad">
                {matches.length === 0
                  ? "No tensors match."
                  : matches.length > SEARCH_LIMIT
                    ? `Showing ${SEARCH_LIMIT} of ${integer(matches.length)} matches.`
                    : `${integer(matches.length)} matches.`}
              </p>
            </>
          ) : (
            roots.map((root) => (
              <TreeRows key={root.name} node={root} path="" depth={0} open={open} toggle={toggle}
                selected={selected} onSelect={onSelect} info={info} />
            ))
          )}
        </div>
      </aside>
      <div className="detail">
        {tensor ? (
          <TensorDetail key={tensor.name} modelId={model.id} tensor={tensor} />
        ) : (
          <div className="empty">
            <h2>
              Pick a tensor
              <Info k="concept.tensor" />
            </h2>
            <p>Choose a weight on the left to see its distribution, a heatmap and its spectrum.</p>
          </div>
        )}
      </div>
    </div>
  );
}

function TensorDetail({ modelId, tensor }: { modelId: string; tensor: TensorInfo }) {
  const readable = tensor.readable;
  const stats = useAsync(readable ? () => api.stats(modelId, tensor.name) : null, [modelId, tensor.name]);
  const preview = useAsync(readable ? () => api.preview(modelId, tensor.name) : null, [modelId, tensor.name]);
  const isMatrix = tensor.shape.length >= 2;
  const [wantSpectral, setWantSpectral] = useState(isMatrix && tensor.numel <= AUTO_SPECTRAL_ELEMENTS);
  const spectral = useAsync(
    readable && wantSpectral ? () => api.spectral(modelId, tensor.name) : null,
    [modelId, tensor.name, wantSpectral],
  );
  useEffect(() => {
    // Braces matter: scrollTo can return a Promise, which React would treat as a cleanup function.
    document.querySelector(".detail")?.scrollTo(0, 0);
  }, [tensor.name]);

  const [threeD, setThreeD] = useState(false);
  const s = stats.data;
  const p = preview.data;
  const sp = spectral.data;
  const rowsPer = p ? p.source_rows / p.rows : 1;
  const colsPer = p ? p.source_cols / p.cols : 1;
  const span = (index: number, per: number) =>
    per <= 1 ? integer(index) : `${integer(Math.round(index * per))}–${integer(Math.round((index + 1) * per) - 1)}`;

  return (
    <>
      <header className="tensor-head">
        <h1>{tensor.name}</h1>
        <p className="muted">
          {shape(tensor.shape)} · {tensor.dtype} · {integer(tensor.numel)} values · {bytes(tensor.nbytes)}
          <Info k="concept.tensor" />
        </p>
      </header>
      {tensor.note && (
        <Notice level={readable ? "info" : "warning"}>
          {tensor.note}
          <Info k="concept.quantization" />
        </Notice>
      )}
      {stats.error && <Notice level="error">{stats.error}</Notice>}

      {readable && (
        <Section title="Distribution" k="concept.distribution">
          {stats.loading && <Spinner label="Reading values" />}
          {s && (s.nan > 0 || s.inf > 0) && (
            <Notice level="error">
              {integer(s.nan)} NaN and {integer(s.inf)} Inf values. They are left out of the figures below.
              <Info k="concept.nan_inf" />
            </Notice>
          )}
          {s && s.mean !== undefined && (
            <>
              <div className="tiles">
                <Tile label="Mean" value={num(s.mean)} k="metric.mean" />
                <Tile label="Std dev" value={num(s.std)} k="metric.std" />
                <Tile label="Min" value={num(s.min)} k="metric.min_max" />
                <Tile label="Max" value={num(s.max)} k="metric.min_max" />
                <Tile label="Zeros" value={percent(s.zero_fraction ?? 0)} hint={`${integer(s.zeros)} exact zeros`}
                  k="metric.zeros" raw={s.zero_fraction} />
                <Tile label="L2 norm" value={num(s.l2_norm)} k="metric.l2_norm" />
                <Tile label="Excess kurtosis" value={num(s.excess_kurtosis, 3)} k="metric.kurtosis" raw={s.excess_kurtosis}
                  hint="0 for a normal distribution; large values mean heavy tails" />
              </div>
              {s.histogram && <Histogram data={s.histogram} k="chart.histogram" />}
              {s.histogram?.quantiles.p50 !== undefined && (
                <p className="muted small">
                  Median {num(s.histogram.quantiles.p50)} · middle 98% of values between{" "}
                  {num(s.histogram.quantiles.p1)} and {num(s.histogram.quantiles.p99)}
                  <Info k="metric.quantiles" />
                </p>
              )}
            </>
          )}
        </Section>
      )}

      {readable && (
        <Section
          title={threeD ? "3D surface" : "Heatmap"}
          k={threeD ? "chart.surface3d" : "chart.heatmap"}
          aside={
            <span className="segmented" role="group" aria-label="View">
              <button className={threeD ? "" : "on"} onClick={() => setThreeD(false)}>Heatmap</button>
              <button className={threeD ? "on" : ""} onClick={() => setThreeD(true)}>3D</button>
            </span>
          }
        >
          {preview.loading && <Spinner label="Rendering" />}
          {preview.error && <Notice level="error">{preview.error}</Notice>}
          {p && p.min !== null && p.max !== null && threeD && (
            <Suspense fallback={<Spinner label="Loading the 3D view" />}>
              <Surface3D preview={p} />
              <p className="muted small">
                Drag to rotate, scroll to zoom, hover for values.{" "}
                {p.mode === "values"
                  ? "Height is the weight's value."
                  : `Height is the mean magnitude of each block of about ${integer(Math.ceil(rowsPer))} × ${integer(Math.ceil(colsPer))} weights.`}
              </p>
            </Suspense>
          )}
          {p && p.min !== null && p.max !== null && !threeD && (
            <Heatmap
              rows={p.rows}
              cols={p.cols}
              values={p.values}
              mode={p.mode === "values" ? "diverging" : "sequential"}
              domain={p.mode === "values" ? [p.min, p.max] : [0, p.max]}
              valueLabel={p.mode === "values" ? "" : "mean |w|"}
              describe={(r, c) => `row ${span(r, rowsPer)}, column ${span(c, colsPer)}`}
              caption={
                p.mode === "values"
                  ? `Every value, as ${integer(p.source_rows)} rows × ${integer(p.source_cols)} columns`
                  : `Mean magnitude per block of about ${integer(Math.ceil(rowsPer))} × ${integer(Math.ceil(colsPer))} values`
              }
            />
          )}
        </Section>
      )}

      {readable && isMatrix && tensor.shape[0] >= 4 && <EmbeddingSpace modelId={modelId} tensor={tensor} />}

      {readable && isMatrix && (
        <Section title="Spectrum" k="concept.spectrum">
          {!wantSpectral && (
            <p>
              <button onClick={() => setWantSpectral(true)}>Compute singular values</button>{" "}
              <span className="muted">This tensor is large, so it can take a little while.</span>
            </p>
          )}
          {spectral.loading && <Spinner label="Decomposing" />}
          {spectral.error && <Notice level="error">{spectral.error}</Notice>}
          {sp?.skipped && <p className="muted">{sp.skipped}</p>}
          {sp && !sp.skipped && (
            <>
              <div className="tiles">
                <Tile label="Stable rank" value={num(sp.stable_rank, 3)} k="metric.stable_rank" hint="Frobenius norm squared over spectral norm squared" />
                <Tile label="Effective rank" value={num(sp.effective_rank, 3)} k="metric.effective_rank" hint="Exponential of the entropy of the singular values" />
                <Tile label="Rank for 90% energy" value={`${integer(sp.rank_for_90pct_energy)} of ${integer(sp.full_rank)}`}
                  k="metric.rank_90" raw={sp.rank_for_90pct_energy / sp.full_rank} />
                <Tile label="Spectral norm" value={num(sp.spectral_norm)} k="metric.spectral_norm" />
                <Tile label="Condition number" value={num(sp.condition_number, 3)} k="metric.condition_number"
                  raw={sp.condition_number} />
                {sp.power_law && (
                  <Tile label="Power-law α" value={num(sp.power_law.alpha, 3)} k="metric.alpha" raw={sp.power_law.alpha}
                    hint={`Fitted to the top ${integer(sp.power_law.tail_size)} eigenvalues; KS distance ${num(sp.power_law.ks_distance, 2)}`} />
                )}
              </div>
              <LineChart x={sp.singular_values.index} y={sp.singular_values.value} xLog yLog
                xLabel="Rank" yLabel="Singular value" k="chart.singular_values" />
              {sp.power_law && (
                <p className="muted small">
                  α follows the method of WeightWatcher
                  <Info k="tool.weightwatcher" />. Treat it as a hint, not a verdict.
                </p>
              )}
            </>
          )}
        </Section>
      )}
    </>
  );
}
