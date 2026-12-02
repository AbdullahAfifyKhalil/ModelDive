// The whole model in one picture. Every tensor is drawn at once, in two layouts:
// a treemap (nested by module, sized by the space each tensor takes) and a layer
// grid (one row per kind of tensor, one column per layer).

import { hierarchy, treemap, type HierarchyRectangularNode } from "d3-hierarchy";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ModelDetail, ScanResult, ScanRow, TreeNode } from "./api";
import { colorAt, rgb, SEQUENTIAL, type Tip, Tooltip, useDark, useWidth } from "./charts";
import { bytes, integer, num, percent, shape } from "./format";
import { useJob } from "./hooks";
import { Info } from "./Knowledge";
import { JobProgress, Notice, Section } from "./ui";

interface Metric {
  id: string;
  label: string;
  /** The number shown and coloured for a tensor. Unused for the weight picture. */
  value: (row: ScanRow) => number | undefined;
  format: (v: number) => string;
  /** Spread over orders of magnitude, so colour by logarithm. */
  log?: boolean;
}

const PICTURE = "weights";
const METRICS: Metric[] = [
  { id: PICTURE, label: "Weight picture", value: () => undefined, format: num },
  { id: "std", label: "Standard deviation", value: (r) => r.std, format: num, log: true },
  { id: "abs_mean", label: "Mean magnitude", value: (r) => r.abs_mean, format: num, log: true },
  {
    id: "extreme",
    label: "Largest value",
    value: (r) => (r.min === undefined || r.max === undefined ? undefined : Math.max(Math.abs(r.min), Math.abs(r.max))),
    format: num,
    log: true,
  },
  { id: "zeros", label: "Share of zeros", value: (r) => r.zero_fraction, format: percent },
  { id: "kurtosis", label: "Tail heaviness", value: (r) => r.excess_kurtosis, format: (v) => num(v, 3) },
];

type RGB = [number, number, number];
const css = (c: RGB) => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;

/** Maps values to 0..1 between their 2nd and 98th percentiles, so one outlier cannot flatten the rest. */
function scaleOf(values: number[], log?: boolean) {
  const t = (v: number) => (log ? Math.log10(v) : v);
  const usable = values.filter((v) => Number.isFinite(v) && (!log || v > 0)).sort((a, b) => a - b);
  if (usable.length === 0) return { lo: 0, hi: 0, at: () => null as number | null };
  const lo = usable[Math.floor((usable.length - 1) * 0.02)];
  const hi = usable[Math.ceil((usable.length - 1) * 0.98)];
  const span = t(hi) - t(lo);
  return {
    lo,
    hi,
    at: (v: number | undefined): number | null => {
      if (v === undefined || !Number.isFinite(v) || (log && v <= 0)) return null;
      return span > 0 ? Math.min(1, Math.max(0, (t(v) - t(lo)) / span)) : 0.5;
    },
  };
}

/** One small canvas per tensor holding its weight picture, ready to be stretched into place. */
function usePictures(rows: ScanRow[], palette: RGB[]): Map<string, HTMLCanvasElement> {
  return useMemo(() => {
    const pictures = new Map<string, HTMLCanvasElement>();
    for (const row of rows) {
      const t = row.thumbnail;
      if (!t) continue;
      const canvas = document.createElement("canvas");
      canvas.width = t.cols;
      canvas.height = t.rows;
      const context = canvas.getContext("2d");
      if (!context) continue;
      const image = context.createImageData(t.cols, t.rows);
      const raw = atob(t.pixels);
      for (let i = 0; i < raw.length; i++) {
        const [r, g, b] = colorAt(palette, raw.charCodeAt(i) / 255);
        image.data.set([r, g, b, 255], i * 4);
      }
      context.putImageData(image, 0, 0);
      pictures.set(row.name, canvas);
    }
    return pictures;
  }, [rows, palette]);
}

function prepare(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D | null {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  if (!context) return null;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.imageSmoothingEnabled = false;
  return context;
}

interface ViewProps {
  model: ModelDetail;
  rows: Map<string, ScanRow>;
  metric: Metric;
  pictures: Map<string, HTMLCanvasElement>;
  palette: RGB[];
  onPick: (name: string) => void;
}

function describe(row: ScanRow | undefined, name: string, metric: Metric, extra: string) {
  const value = row && metric.id !== PICTURE ? metric.value(row) : undefined;
  return (
    <>
      <strong>{name}</strong>
      <br />
      {value !== undefined && (
        <>
          {metric.label}: {metric.format(value)}
          <br />
        </>
      )}
      <span className="muted">{extra}</span>
    </>
  );
}

// -- Treemap -----------------------------------------------------------------------------------

const MAP_HEIGHT = 580;
const HEADER = 15;
const LABELLED = 3;

function Treemap({ model, rows, metric, pictures, palette, onPick, equal }: ViewProps & { equal: boolean }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const dark = useDark();
  const [hover, setHover] = useState<{ node: HierarchyRectangularNode<TreeNode>; x: number; y: number } | null>(null);

  const layout = useMemo(() => {
    if (width === 0) return null;
    const root = hierarchy(model.tree, (d) => (d.children.length ? d.children : null))
      .sum((d) => (d.children.length ? 0 : equal ? 1 : Math.max(d.bytes, 1)))
      // Files often store layers as 0, 1, 10, 11, ...; put numbered siblings in counting order.
      .sort((a, b) => (/^\d+$/.test(a.data.name) && /^\d+$/.test(b.data.name) ? Number(a.data.name) - Number(b.data.name) : 0));
    // Groups down to the third level (model > layers > 7) get a header strip naming them;
    // deeper nesting is shown by the gaps alone.
    return treemap<TreeNode>()
      .size([width, MAP_HEIGHT])
      .paddingInner(1)
      .paddingOuter(2)
      .paddingTop((d) => (d.depth >= 1 && d.depth <= LABELLED ? HEADER : 2))
      .round(true)(root);
  }, [model.tree, width, equal]);

  const scale = useMemo(
    () => scaleOf([...rows.values()].map((r) => metric.value(r)).filter((v): v is number => v !== undefined), metric.log),
    [rows, metric],
  );

  useEffect(() => {
    if (!canvas.current || !layout) return;
    const context = prepare(canvas.current, width, MAP_HEIGHT);
    if (!context) return;
    const style = getComputedStyle(document.documentElement);
    const token = (name: string) => style.getPropertyValue(name).trim();
    context.fillStyle = token("--page");
    context.fillRect(0, 0, width, MAP_HEIGHT);
    context.font = "11px system-ui, sans-serif";
    context.textBaseline = "middle";
    for (const node of layout.descendants()) {
      const w = node.x1 - node.x0;
      const h = node.y1 - node.y0;
      if (w <= 0 || h <= 0) continue;
      if (node.children) {
        if (node.depth >= 1 && node.depth <= LABELLED) {
          context.fillStyle = token(node.depth % 2 === 1 ? "--grid" : "--surface");
          context.fillRect(node.x0, node.y0, w, h);
          if (w > 16) {
            context.fillStyle = token("--ink-2");
            const label = node.data.name;
            const fits = Math.floor((w - 8) / 6);
            context.fillText(label.length > fits ? `${label.slice(0, Math.max(fits - 1, 1))}…` : label, node.x0 + 4, node.y0 + HEADER / 2 + 1);
          }
        }
        continue;
      }
      const name = node.data.tensor;
      const picture = name ? pictures.get(name) : undefined;
      if (metric.id === PICTURE && picture) {
        context.drawImage(picture, node.x0, node.y0, w, h);
        continue;
      }
      const row = name ? rows.get(name) : undefined;
      const t = metric.id === PICTURE || !row ? null : scale.at(metric.value(row));
      context.fillStyle = t === null ? token("--axis") : css(colorAt(palette, 0.12 + t * 0.88));
      context.fillRect(node.x0, node.y0, w, h);
    }
    if (hover) {
      context.strokeStyle = token("--ink");
      context.lineWidth = 2;
      context.strokeRect(hover.node.x0 + 1, hover.node.y0 + 1, hover.node.x1 - hover.node.x0 - 2, hover.node.y1 - hover.node.y0 - 2);
    }
  }, [layout, rows, metric, pictures, palette, scale, width, hover, dark]);

  const leafAt = (x: number, y: number) =>
    layout?.leaves().find((n) => x >= n.x0 && x < n.x1 && y >= n.y0 && y < n.y1) ?? null;

  const hovered = hover?.node.data;
  const tip: Tip | null =
    hover && hovered?.tensor
      ? {
          x: hover.x,
          y: hover.y + 14,
          content: describe(
            rows.get(hovered.tensor),
            hovered.tensor,
            metric,
            `${shape(rows.get(hovered.tensor)?.shape ?? [])} · ${bytes(hovered.bytes)} · ${percent(hovered.bytes / (model.bytes || 1))} of the model`,
          ),
        }
      : null;

  return (
    <>
      <div className="chart-body" ref={ref}>
        {width > 0 && (
          <canvas
            ref={canvas}
            className="map-canvas"
            style={{ width, height: MAP_HEIGHT }}
            role="img"
            aria-label={`Treemap of ${integer(model.tensor_count)} tensors`}
            onMouseLeave={() => setHover(null)}
            onMouseMove={(e) => {
              const box = e.currentTarget.getBoundingClientRect();
              const node = leafAt(e.clientX - box.left, e.clientY - box.top);
              setHover(node ? { node, x: e.clientX - box.left, y: e.clientY - box.top } : null);
            }}
            onClick={() => hovered?.tensor && onPick(hovered.tensor)}
          />
        )}
        <Tooltip tip={tip} width={width} />
      </div>
      <Legend metric={metric} palette={palette} lo={scale.lo} hi={scale.hi} scope="across the whole model" />
    </>
  );
}

// -- Layer grid ----------------------------------------------------------------------------------

function LayerGrid({ rows, metric, pictures, palette, onPick }: ViewProps) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const dark = useDark();
  const [hover, setHover] = useState<{ r: number; c: number; x: number; y: number } | null>(null);

  const grid = useMemo(() => {
    const byRole = new Map<string, Map<number, ScanRow>>();
    let outside = 0;
    for (const row of rows.values()) {
      if (row.layer === null) {
        outside += 1;
        continue;
      }
      if (!byRole.has(row.role)) byRole.set(row.role, new Map());
      byRole.get(row.role)!.set(row.layer, row);
    }
    // A role that appears in only one layer is not part of the repeated stack.
    const roles = [...byRole].filter(([, cells]) => cells.size >= 2);
    outside += [...byRole].filter(([, cells]) => cells.size < 2).reduce((n, [, cells]) => n + cells.size, 0);
    const layers = [...new Set(roles.flatMap(([, cells]) => [...cells.keys()]))].sort((a, b) => a - b);
    return { roles, layers, outside };
  }, [rows]);

  const picture = metric.id === PICTURE;
  const TOP = 18;
  const cell = Math.max(picture ? 20 : 8, Math.min(36, Math.floor(width / Math.max(grid.layers.length, 1))));
  const rowHeight = Math.max(cell, 16);
  const gridWidth = grid.layers.length * cell;
  const gridHeight = TOP + grid.roles.length * rowHeight;
  // Each row has its own scale: the question a grid answers is how one kind of tensor changes with depth.
  const scales = useMemo(
    () => grid.roles.map(([, cells]) => scaleOf([...cells.values()].map((r) => metric.value(r)).filter((v): v is number => v !== undefined), metric.log)),
    [grid, metric],
  );

  useEffect(() => {
    if (!canvas.current || gridWidth === 0) return;
    const context = prepare(canvas.current, gridWidth, gridHeight);
    if (!context) return;
    const style = getComputedStyle(document.documentElement);
    const token = (name: string) => style.getPropertyValue(name).trim();
    context.clearRect(0, 0, gridWidth, gridHeight);
    context.font = "10px system-ui, sans-serif";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillStyle = token("--muted");
    const every = Math.max(1, Math.ceil(22 / cell));
    grid.layers.forEach((layer, c) => {
      if (c % every === 0) context.fillText(String(layer), c * cell + cell / 2, TOP / 2);
    });
    grid.roles.forEach(([, cells], r) => {
      grid.layers.forEach((layer, c) => {
        const row = cells.get(layer);
        const x = c * cell;
        const y = TOP + r * rowHeight;
        const image = row && picture ? pictures.get(row.name) : undefined;
        if (image) {
          context.drawImage(image, x, y, cell - 1, rowHeight - 1);
          return;
        }
        const t = row && !picture ? scales[r].at(metric.value(row)) : null;
        context.fillStyle = !row ? token("--page") : t === null ? token("--axis") : css(colorAt(palette, 0.12 + t * 0.88));
        context.fillRect(x, y, cell - 1, rowHeight - 1);
      });
    });
    if (hover) {
      context.strokeStyle = token("--ink");
      context.lineWidth = 2;
      context.strokeRect(hover.c * cell + 1, TOP + hover.r * rowHeight + 1, cell - 3, rowHeight - 3);
    }
  }, [grid, metric, pictures, palette, scales, cell, rowHeight, gridWidth, gridHeight, hover, picture, dark]);

  if (grid.roles.length === 0) {
    return <p className="muted">This model has no repeated, numbered layers to line up. Use the treemap.</p>;
  }

  const hoveredRow = hover ? grid.roles[hover.r][1].get(grid.layers[hover.c]) : undefined;
  const tip: Tip | null =
    hover && hoveredRow
      ? { x: hover.x, y: hover.y + 14, content: describe(hoveredRow, hoveredRow.name, metric, `layer ${hoveredRow.layer} · ${shape(hoveredRow.shape)}`) }
      : null;

  return (
    <>
      <div className="grid-wrap">
        <div className="grid-labels" aria-hidden="true">
          {grid.roles.map(([role]) => (
            <div key={role} style={{ height: rowHeight, lineHeight: `${rowHeight}px` }} title={role}>
              {/* The part after the layer number is what tells rows apart. */}
              {role.slice(role.indexOf("*") + 1).replace(/^[./]+/, "") || role}
            </div>
          ))}
        </div>
        <div className="grid-scroll" ref={ref}>
          {width > 0 && (
            <canvas
              ref={canvas}
              className="map-canvas"
              style={{ width: gridWidth, height: gridHeight }}
              role="img"
              aria-label={`Grid of ${grid.roles.length} tensor kinds across ${grid.layers.length} layers`}
              onMouseLeave={() => setHover(null)}
              onMouseMove={(e) => {
                const box = e.currentTarget.getBoundingClientRect();
                const c = Math.floor((e.clientX - box.left) / cell);
                const r = Math.floor((e.clientY - box.top - TOP) / rowHeight);
                const inside = r >= 0 && r < grid.roles.length && c >= 0 && c < grid.layers.length;
                setHover(inside ? { r, c, x: e.clientX - box.left, y: e.clientY - box.top } : null);
              }}
              onClick={() => hoveredRow && onPick(hoveredRow.name)}
            />
          )}
          <Tooltip tip={tip} width={Math.max(width, gridWidth)} />
        </div>
      </div>
      <Legend metric={metric} palette={palette} scope="within each row" />
      {grid.outside > 0 && (
        <p className="muted small">
          {integer(grid.outside)} tensors sit outside the repeated layers (embeddings, final layers and the like)
          and appear only in the treemap.
        </p>
      )}
    </>
  );
}

function Legend({ metric, palette, lo, hi, scope }: { metric: Metric; palette: RGB[]; lo?: number; hi?: number; scope: string }) {
  const picture = metric.id === PICTURE;
  const gradient = `linear-gradient(to right, ${[0.12, 0.4, 0.7, 1].map((t) => css(colorAt(palette, picture ? (t - 0.12) / 0.88 : t))).join(",")})`;
  return (
    <div className="scale" style={{ maxWidth: 420 }}>
      <span>{picture || lo === undefined ? "low" : metric.format(lo)}</span>
      <i style={{ background: gradient }} />
      <span>{picture || hi === undefined ? "high" : metric.format(hi)}</span>
      <span>{picture ? "weight magnitude, within each tensor" : `${metric.label.toLowerCase()}, ${scope}`}</span>
    </div>
  );
}

// -- Tab -------------------------------------------------------------------------------------------

export function ModelMap({ model, onPick }: { model: ModelDetail; onPick: (name: string) => void }) {
  const { state, start, cancel } = useJob<ScanResult>();
  const [view, setView] = useState<"treemap" | "grid">("treemap");
  const [metricId, setMetricId] = useState(PICTURE);
  const [equal, setEqual] = useState(false);
  const dark = useDark();
  const palette = useMemo(() => SEQUENTIAL[dark ? "dark" : "light"].map(rgb), [dark]);
  const result = state.result;
  const list = result?.tensors ?? [];
  const rows = useMemo(() => new Map(list.map((r) => [r.name, r])), [list]);
  const pictures = usePictures(list, palette);
  const metric = METRICS.find((m) => m.id === metricId) ?? METRICS[0];
  const shared = { model, rows, metric, pictures, palette, onPick };

  return (
    <div className="page wide">
      <Section
        title="Map of the whole model"
        k="feature.map"
        aside={state.status !== "running" && (
          <button className="primary" onClick={() => start("scan", [model.id], { thumbnails: true })}>
            {result ? "Rebuild" : "Build map"}
          </button>
        )}
      >
        {!result && state.status !== "running" && (
          <p className="muted">
            Draws every one of the {integer(model.tensor_count)} tensors in a single picture. Building it reads all{" "}
            {bytes(model.bytes)} of weights once.
          </p>
        )}
        {state.status === "running" && <JobProgress job={state} onCancel={cancel} />}
        {state.error && <Notice level="error">{state.error}</Notice>}
        {result && (
          <>
            <div className="controls">
              <span className="segmented" role="group" aria-label="Layout">
                <button className={view === "treemap" ? "on" : ""} onClick={() => setView("treemap")}>Treemap</button>
                <button className={view === "grid" ? "on" : ""} onClick={() => setView("grid")}>Layer grid</button>
              </span>
              <Info k={view === "treemap" ? "chart.treemap" : "chart.layer_grid"} />
              <label>
                Show{" "}
                <select value={metricId} onChange={(e) => setMetricId(e.target.value)}>
                  {METRICS.map((m) => (
                    <option key={m.id} value={m.id}>{m.label}</option>
                  ))}
                </select>
              </label>
              <Info k={metricId === PICTURE ? "chart.weight_picture" : "concept.map_colour"} />
              {view === "treemap" && (
                <label className="toggle" title="Give every tensor the same area, so small ones become visible">
                  <input type="checkbox" checked={equal} onChange={(e) => setEqual(e.target.checked)} />
                  Equal-size tiles
                </label>
              )}
            </div>
            {view === "treemap" ? <Treemap {...shared} equal={equal} /> : <LayerGrid {...shared} />}
            <p className="muted small">
              Hover a tile for its name and figures; click to open it in the Weights tab.
              {result.skipped > 0 && ` ${integer(result.skipped)} tensors could not be read and are shown grey.`}
            </p>
          </>
        )}
      </Section>
    </div>
  );
}
