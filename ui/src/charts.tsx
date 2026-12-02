// Small dependency-free charts. Every chart here plots a single series, so one
// hue (blue) carries the data and all text stays in the ink tokens.

import { type ReactNode, type RefObject, useEffect, useLayoutEffect, useRef, useState } from "react";
import { integer, num, percent } from "./format";
import { Info } from "./Knowledge";

export function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

export function useDark(): boolean {
  const query = "(prefers-color-scheme: dark)";
  const [dark, setDark] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const media = window.matchMedia(query);
    const update = () => setDark(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  return dark;
}

export interface Tip {
  x: number;
  y: number;
  content: ReactNode;
}

export function Tooltip({ tip, width }: { tip: Tip | null; width: number }) {
  if (!tip) return null;
  const flip = tip.x > width / 2;
  return (
    <div
      className="tooltip"
      style={{ top: tip.y, ...(flip ? { right: width - tip.x + 10 } : { left: tip.x + 10 }) }}
    >
      {tip.content}
    </div>
  );
}

function niceTicks(lo: number, hi: number, target = 4): number[] {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  let step = 10 ** Math.floor(Math.log10(span / target));
  const ratio = span / target / step;
  step *= ratio >= 7.5 ? 10 : ratio >= 3.5 ? 5 : ratio >= 1.5 ? 2 : 1;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return ticks;
}

function logTicks(lo: number, hi: number): number[] {
  const first = Math.ceil(Math.log10(lo) - 1e-9);
  const last = Math.floor(Math.log10(hi) + 1e-9);
  const every = Math.max(1, Math.ceil((last - first + 1) / 5));
  const ticks = [];
  for (let e = first; e <= last; e += every) ticks.push(10 ** e);
  // A range inside one decade has at most one power of ten: use round numbers instead.
  return ticks.length >= 2 ? ticks : niceTicks(lo, hi, 3).filter((t) => t > 0);
}

const compact = (v: number) =>
  Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(0) : num(v, 3);

// -- Histogram ------------------------------------------------------------------

export function Histogram({ data, k }: { data: { min: number; max: number; counts: number[] }; k?: string }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [logY, setLogY] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const { min, max, counts } = data;
  const height = 200;
  const m = { l: 52, r: 12, t: 10, b: 24 };
  const iw = Math.max(width - m.l - m.r, 10);
  const ih = height - m.t - m.b;
  const n = counts.length;
  const total = counts.reduce((a, b) => a + b, 0);
  const peak = Math.max(...counts, 1);
  const scale = (c: number) => (logY ? Math.log10(c + 1) / Math.log10(peak + 1) : c / peak);
  const band = iw / n;
  const yTicks = logY ? logTicks(1, peak) : niceTicks(0, peak, 3).filter((t) => t > 0);
  const xOf = (v: number) => m.l + ((v - min) / (max - min || 1)) * iw;
  const xTicks = max > min ? niceTicks(min, max, Math.max(2, Math.floor(iw / 110))) : [min];
  const edge = (i: number) => min + ((max - min) * i) / n;

  let tip: Tip | null = null;
  if (hover !== null) {
    const c = counts[hover];
    tip = {
      x: m.l + (hover + 0.5) * band,
      y: m.t + 4,
      content: (
        <>
          <strong>{integer(c)}</strong> values ({percent(c / (total || 1))})
          <br />
          <span className="muted">
            {n === 1 ? num(min) : `${num(edge(hover))} to ${num(edge(hover + 1))}`}
          </span>
        </>
      ),
    };
  }

  return (
    <figure className="chart">
      <div className="chart-head">
        <span>
          Number of values in each bin
          {k && <Info k={k} />}
        </span>
        <label className="toggle">
          <input type="checkbox" checked={logY} onChange={(e) => setLogY(e.target.checked)} />
          Log scale
        </label>
      </div>
      <div className="chart-body" ref={ref}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={`Histogram of values from ${num(min)} to ${num(max)}`}
            onMouseLeave={() => setHover(null)}
            onMouseMove={(e) => {
              const x = e.clientX - e.currentTarget.getBoundingClientRect().left - m.l;
              setHover(x < 0 || x > iw ? null : Math.min(n - 1, Math.floor(x / band)));
            }}
          >
            {yTicks.map((t) => (
              <g key={t}>
                <line className="grid" x1={m.l} x2={m.l + iw} y1={m.t + ih * (1 - scale(t))} y2={m.t + ih * (1 - scale(t))} />
                <text className="tick" x={m.l - 6} y={m.t + ih * (1 - scale(t))} dy="0.32em" textAnchor="end">
                  {t >= 1e4 ? t.toExponential(0) : integer(t)}
                </text>
              </g>
            ))}
            {counts.map((c, i) => {
              const h = c > 0 ? Math.max(ih * scale(c), 1) : 0;
              return (
                <rect
                  key={i}
                  className={i === hover ? "bar hover" : "bar"}
                  x={m.l + i * band + (band > 3 ? 0.5 : 0)}
                  y={m.t + ih - h}
                  width={Math.max(band - (band > 3 ? 1 : 0), 0.5)}
                  height={h}
                />
              );
            })}
            <line className="axis" x1={m.l} x2={m.l + iw} y1={m.t + ih} y2={m.t + ih} />
            {xTicks.map((t) => (
              <text key={t} className="tick" x={xOf(t)} y={height - 6} textAnchor="middle">
                {compact(t)}
              </text>
            ))}
          </svg>
        )}
        <Tooltip tip={tip} width={width} />
      </div>
    </figure>
  );
}

// -- Line chart -------------------------------------------------------------------

interface LineProps {
  x: number[];
  y: (number | null | undefined)[];
  xLog?: boolean;
  yLog?: boolean;
  xLabel: string;
  yLabel: string;
  /** Per-point names shown in the tooltip instead of the x value. */
  names?: string[];
  dots?: boolean;
  onPick?: (index: number) => void;
  /** Knowledge entry explaining this chart. */
  k?: string;
}

export function LineChart({ x, y, xLog, yLog, xLabel, yLabel, names, dots, onPick, k }: LineProps) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const height = 220;
  const m = { l: 56, r: 16, t: 12, b: 38 };
  const iw = Math.max(width - m.l - m.r, 10);
  const ih = height - m.t - m.b;

  const points: { i: number; tx: number; ty: number }[] = [];
  x.forEach((xv, i) => {
    const yv = y[i];
    if (yv === null || yv === undefined || !Number.isFinite(yv)) return;
    if ((xLog && xv <= 0) || (yLog && yv <= 0)) return;
    points.push({ i, tx: xLog ? Math.log10(xv) : xv, ty: yLog ? Math.log10(yv) : yv });
  });
  if (points.length === 0) return <p className="muted">Nothing to plot.</p>;

  const extent = (values: number[]): [number, number] => {
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    return lo === hi ? [lo - 0.5, hi + 0.5] : [lo, hi];
  };
  const [x0, x1] = extent(points.map((p) => p.tx));
  let [y0, y1] = extent(points.map((p) => p.ty));
  const pad = (y1 - y0) * 0.06;
  y0 -= pad;
  y1 += pad;
  const px = (t: number) => m.l + ((t - x0) / (x1 - x0)) * iw;
  const py = (t: number) => m.t + ih - ((t - y0) / (y1 - y0)) * ih;
  const xTicks = xLog ? logTicks(10 ** x0, 10 ** x1).map(Math.log10) : niceTicks(x0, x1, Math.max(2, Math.floor(iw / 120)));
  const yTicks = yLog ? logTicks(10 ** y0, 10 ** y1).map(Math.log10) : niceTicks(y0, y1, 4);
  const label = (t: number, log?: boolean) => compact(log ? 10 ** t : t);
  const path = points.map((p, k) => `${k ? "L" : "M"}${px(p.tx).toFixed(1)},${py(p.ty).toFixed(1)}`).join("");
  const active = hover === null ? null : points[hover];

  const tip: Tip | null = active && {
    x: px(active.tx),
    y: m.t + 4,
    content: (
      <>
        <strong>{num(y[active.i])}</strong> {yLabel.toLowerCase()}
        <br />
        <span className="muted">{names ? names[active.i] : `${xLabel} ${num(x[active.i])}`}</span>
      </>
    ),
  };

  return (
    <figure className="chart">
      <div className="chart-head">
        <span>
          {yLabel}
          {yLog ? " (log scale)" : ""}
          {k && <Info k={k} />}
        </span>
      </div>
      <div className="chart-body" ref={ref}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={`${yLabel} by ${xLabel}`}
            style={onPick ? { cursor: "pointer" } : undefined}
            onMouseLeave={() => setHover(null)}
            onClick={() => active && onPick?.(active.i)}
            onMouseMove={(e) => {
              const mx = e.clientX - e.currentTarget.getBoundingClientRect().left;
              let best = 0;
              for (let k = 1; k < points.length; k++) {
                if (Math.abs(px(points[k].tx) - mx) < Math.abs(px(points[best].tx) - mx)) best = k;
              }
              setHover(best);
            }}
          >
            {yTicks.map((t) => (
              <g key={t}>
                <line className="grid" x1={m.l} x2={m.l + iw} y1={py(t)} y2={py(t)} />
                <text className="tick" x={m.l - 6} y={py(t)} dy="0.32em" textAnchor="end">
                  {label(t, yLog)}
                </text>
              </g>
            ))}
            <line className="axis" x1={m.l} x2={m.l + iw} y1={m.t + ih} y2={m.t + ih} />
            {xTicks.map((t) => (
              <text key={t} className="tick" x={px(t)} y={m.t + ih + 15} textAnchor="middle">
                {label(t, xLog)}
              </text>
            ))}
            <text className="tick" x={m.l + iw / 2} y={height - 4} textAnchor="middle">
              {xLabel}
              {xLog ? " (log scale)" : ""}
            </text>
            {active && <line className="crosshair" x1={px(active.tx)} x2={px(active.tx)} y1={m.t} y2={m.t + ih} />}
            {dots ? (
              points.map((p) => <circle key={p.i} className="dot" cx={px(p.tx)} cy={py(p.ty)} r={2} />)
            ) : (
              <path className="line" d={path} />
            )}
            {active && <circle className="marker" cx={px(active.tx)} cy={py(active.ty)} r={4.5} />}
          </svg>
        )}
        <Tooltip tip={tip} width={width} />
      </div>
    </figure>
  );
}

// -- Heatmap ------------------------------------------------------------------------

type Stops = string[];
// Sequential: one hue, receding to the surface at the low end in either theme.
export const SEQUENTIAL: Record<"light" | "dark", Stops> = {
  light: ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
  dark: ["#1a1a19", "#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"],
};
// Diverging: blue for negative, red for positive, neutral grey at zero.
const DIVERGING: Record<"light" | "dark", Stops> = {
  light: ["#184f95", "#6da7ec", "#f0efec", "#e98a89", "#b02a2a"],
  dark: ["#6da7ec", "#1c5cab", "#383835", "#b84a4a", "#f08c8c"],
};

export function rgb(hex: string): [number, number, number] {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

export function colorAt(stops: [number, number, number][], t: number): [number, number, number] {
  const clamped = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(clamped), stops.length - 2);
  const f = clamped - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

interface HeatmapProps {
  rows: number;
  cols: number;
  values: (number | null)[];
  mode: "sequential" | "diverging";
  /** Value range mapped onto the colour scale. Diverging scales are centred on zero. */
  domain: [number, number];
  describe: (row: number, col: number) => string;
  valueLabel: string;
  maxSize?: number;
  caption?: string;
}

export function Heatmap({ rows, cols, values, mode, domain, describe, valueLabel, maxSize = 520, caption }: HeatmapProps) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const dark = useDark();
  const [hover, setHover] = useState<{ r: number; c: number; x: number; y: number } | null>(null);
  const stops = (mode === "diverging" ? DIVERGING : SEQUENTIAL)[dark ? "dark" : "light"];
  const bound = Math.max(Math.abs(domain[0]), Math.abs(domain[1])) || 1;
  const [lo, hi] = mode === "diverging" ? [-bound, bound] : domain;
  const mounted = width > 0;

  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const image = context.createImageData(cols, rows);
    const palette = stops.map(rgb);
    const missing = rgb(dark ? "#2c2c2a" : "#e1e0d9");
    values.forEach((v, i) => {
      const [r, g, b] = v === null ? missing : colorAt(palette, (v - lo) / (hi - lo || 1));
      image.data.set([r, g, b, 255], i * 4);
    });
    context.putImageData(image, 0, 0);
    // `mounted` is a dependency because the canvas only exists once the width is known.
  }, [values, rows, cols, lo, hi, stops, dark, mounted]);

  const w = Math.min(width, maxSize, Math.max(cols * 24, 160));
  const h = Math.min(Math.max((w * rows) / cols, 28), maxSize);
  const value = hover ? values[hover.r * cols + hover.c] : null;

  return (
    <figure className="chart">
      {caption && (
        <div className="chart-head">
          <span>{caption}</span>
        </div>
      )}
      <div className="chart-body" ref={ref}>
        {mounted && (
          <canvas
            ref={canvas}
            className="heatmap"
            width={cols}
            height={rows}
            style={{ width: w, height: h }}
            role="img"
            aria-label={`Heatmap, ${rows} by ${cols} cells`}
            onMouseLeave={() => setHover(null)}
            onMouseMove={(e) => {
              const box = e.currentTarget.getBoundingClientRect();
              const c = Math.min(cols - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * cols)));
              const r = Math.min(rows - 1, Math.max(0, Math.floor(((e.clientY - box.top) / box.height) * rows)));
              setHover({ r, c, x: e.clientX - box.left, y: e.clientY - box.top });
            }}
          />
        )}
        <Tooltip
          width={width}
          tip={
            hover && {
              x: hover.x,
              y: hover.y + 12,
              content: (
                <>
                  <strong>{num(value)}</strong> {valueLabel}
                  <br />
                  <span className="muted">{describe(hover.r, hover.c)}</span>
                </>
              ),
            }
          }
        />
      </div>
      <div className="scale" style={{ maxWidth: Math.max(w, 160) }}>
        <span>{num(lo, 3)}</span>
        <i style={{ background: `linear-gradient(to right, ${stops.join(",")})` }} />
        <span>{num(hi, 3)}</span>
      </div>
    </figure>
  );
}

// -- Bar list -------------------------------------------------------------------------

export interface BarRow {
  label: string;
  value: number;
  text: string;
  title?: string;
  onClick?: () => void;
}

export function BarList({ rows }: { rows: BarRow[] }) {
  const peak = Math.max(...rows.map((r) => r.value), 0) || 1;
  return (
    <div className="barlist" role="table">
      {rows.map((row) => {
        const Label = row.onClick ? "button" : "span";
        return (
          <div key={row.label} className="barlist-row" role="row" title={row.title}>
            <Label className="barlist-label" role="cell" onClick={row.onClick}>
              {row.label}
            </Label>
            <span className="barlist-track" role="presentation">
              <i style={{ width: `${Math.max((row.value / peak) * 100, row.value > 0 ? 0.5 : 0)}%` }} />
            </span>
            <span className="barlist-value" role="cell">
              {row.text}
            </span>
          </div>
        );
      })}
    </div>
  );
}
