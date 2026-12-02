// The model at work, in three dimensions: tokens along one axis, layers rising along another, and
// an arc for every token that a token reads from. Drawn with Plotly's 3D bundle, loaded on demand.

import { useEffect, useMemo, useRef } from "react";
import type { LiveResult } from "./api";
import { useDark } from "./charts";

const BLUES = [[0, "#cde2fb"], [0.35, "#86b6ef"], [0.7, "#3987e5"], [1, "#0d366b"]];
const BLUES_DARK = [[0, "#0d366b"], [0.35, "#1c5cab"], [0.7, "#3987e5"], [1, "#cde2fb"]];
const NOW = "#eb6834"; // the layer being shown: a second series beside the earlier layers
const ARC_POINTS = 9;
// Attention links are drawn in three weights, so a strong link reads as strong.
const BANDS = [
  { from: 0.5, width: 5, name: "strong (over 50%)" },
  { from: 0.2, width: 2.5, name: "medium (20 to 50%)" },
  { from: 0, width: 1, name: "weak (under 20%)" },
];

const visible = (token: string) => token.replace(/ /g, "·").replace(/\n/g, "↵") || "∅";

interface Props {
  result: LiveResult;
  flow: NonNullable<LiveResult["flow"]>;
  /** Layers drawn so far: 0 is the embeddings alone, the layer count is the whole model. */
  layer: number;
  /** While playing: how far (0 to 1) the next layer's reads have travelled along their arcs. */
  travel: number | null;
  /** Leave out reads of the first token, which nearly every token makes and which hide the rest. */
  hideFirst: boolean;
  /** Show only what this token reads, or null for every token. */
  focus: number | null;
  onFocus: (token: number | null) => void;
}

export default function Flow3D({ result, flow, layer, travel, hideFirst, focus, onFocus }: Props) {
  const container = useRef<HTMLDivElement | null>(null);
  const drawn = useRef(false);
  const pick = useRef(onFocus);
  pick.current = onFocus;
  const focused = useRef(focus);
  focused.current = focus;
  const dark = useDark();
  const tokens = result.tokens;
  const layers = flow.change.length;

  // Arcs do not depend on the layer shown, so their shapes are worked out once per result.
  const arcs = useMemo(
    () =>
      flow.edges.map((links, index) =>
        links
          .filter(([reader, source]) => reader !== source)
          .map(([reader, source, weight]) => {
            const x: number[] = [];
            const y: number[] = [];
            const z: number[] = [];
            // Longer jumps bow further out of the plane, so they do not hide the short ones.
            const bow = 0.6 + 0.35 * Math.sqrt(Math.abs(reader - source));
            for (let step = 0; step < ARC_POINTS; step++) {
              const t = step / (ARC_POINTS - 1);
              x.push(source + (reader - source) * t);
              y.push(-Math.sin(Math.PI * t) * bow); // towards the viewer
              z.push(index + t);
            }
            return { reader, source, weight, x, y, z };
          }),
      ),
    [flow],
  );

  useEffect(() => {
    const element = container.current;
    if (!element) return;
    let cancelled = false;
    const ink = dark ? "#c3c2b7" : "#52514e";
    const strong = dark ? "#ffffff" : "#0b0b0b";
    const faint = dark ? "#4a4a46" : "#cfcec7";
    const earlier = dark ? "#86b6ef" : "#3987e5";
    const count = tokens.length;
    // A few tokens (the first above all) change enormously; the scale stops at what most reach, so
    // the rest of the picture is not washed out.
    const sorted = flow.change.flat().sort((a, b) => a - b);
    const peak = Math.max(sorted[Math.floor(sorted.length * 0.95)] ?? 0, 1e-9);

    // Each token's vector after every layer reached so far; its colour is how much that layer changed it.
    const reached = { x: [] as number[], y: [] as number[], z: [] as number[], color: [] as number[], text: [] as string[], token: [] as number[] };
    const ahead = { x: [] as number[], y: [] as number[], z: [] as number[] };
    for (let level = 0; level <= layers; level++) {
      for (let token = 0; token < count; token++) {
        if (level > layer) {
          ahead.x.push(token);
          ahead.y.push(0);
          ahead.z.push(level);
          continue;
        }
        const change = level === 0 ? 0 : flow.change[level - 1][token];
        const routing = level > 0 ? result.routing?.[level - 1]?.[token] : undefined;
        const experts = routing
          ? routing
              .map((p, expert) => ({ p, expert }))
              .sort((a, b) => b.p - a.p)
              .slice(0, result.structure?.experts_per_token || 4)
              .map((e) => e.expert + 1)
              .join(", ")
          : null;
        reached.x.push(token);
        reached.y.push(0);
        reached.z.push(level);
        reached.color.push(change);
        reached.token.push(token);
        reached.text.push(
          `“${visible(tokens[token])}” (token ${token + 1})<br>` +
            (level === 0 ? "as it enters the model" : `after layer ${level}: changed by ${Math.round(change * 100)}% of its size`) +
            (experts ? `<br>experts used: ${experts}` : ""),
        );
      }
    }

    const lines = (name: string, color: string, width: number, opacity: number, wanted: (typeof arcs)[number]) => {
      const x: (number | null)[] = [];
      const y: (number | null)[] = [];
      const z: (number | null)[] = [];
      for (const arc of wanted) {
        x.push(...arc.x, null);
        y.push(...arc.y, null);
        z.push(...arc.z, null);
      }
      return { type: "scatter3d", mode: "lines", name, x, y, z, line: { color, width }, opacity, hoverinfo: "skip", showlegend: false };
    };
    const shown = (index: number) =>
      arcs[index].filter((arc) => (focus === null || arc.reader === focus) && !(hideFirst && arc.source === 0));
    const band = (weight: number) => BANDS.findIndex((b) => weight >= b.from);
    const traces: unknown[] = [];
    BANDS.forEach((b, which) => {
      const before = arcs.slice(0, Math.max(layer - 1, 0)).flatMap((_, index) => shown(index).filter((arc) => band(arc.weight) === which));
      const current = layer > 0 ? shown(layer - 1).filter((arc) => band(arc.weight) === which) : [];
      traces.push(lines(`earlier, ${b.name}`, earlier, b.width, 0.3, before));
      traces.push(lines(`this layer, ${b.name}`, NOW, b.width, 0.95, current));
    });
    // What is on its way into the next layer: a pulse moving along each of that layer's arcs.
    const moving = travel !== null && layer < layers ? shown(layer) : [];
    const at = (points: number[]) => {
      const place = (travel ?? 0) * (ARC_POINTS - 1);
      const low = Math.min(Math.floor(place), ARC_POINTS - 2);
      return points[low] + (points[low + 1] - points[low]) * (place - low);
    };
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: "On its way to the next layer",
      x: moving.map((arc) => at(arc.x)),
      y: moving.map((arc) => at(arc.y)),
      z: moving.map((arc) => at(arc.z)),
      marker: { size: moving.map((arc) => 3 + 2 * (2 - band(arc.weight))), color: NOW, opacity: 0.95 },
      hoverinfo: "skip",
      showlegend: false,
    });
    // Legend entries that explain the two colours, whatever happens to be drawn.
    for (const [name, color] of [["Reads in the layer shown", NOW], ["Reads in earlier layers", earlier]]) {
      traces.push({ type: "scatter3d", mode: "lines", name, x: [null], y: [null], z: [null], line: { color, width: 4 } });
    }

    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: "Not reached yet",
      x: ahead.x,
      y: ahead.y,
      z: ahead.z,
      marker: { size: 2, color: faint, opacity: 0.5 },
      hoverinfo: "skip",
      showlegend: false,
    });
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: "Token states",
      x: reached.x,
      y: reached.y,
      z: reached.z,
      text: reached.text,
      customdata: reached.token,
      marker: {
        size: count > 48 ? 3 : 4.5,
        color: reached.color,
        cmin: 0,
        cmax: peak,
        colorscale: dark ? BLUES_DARK : BLUES,
        colorbar: { title: { text: "change made by the layer (darkest: this much or more)", side: "right" }, thickness: 10, len: 0.5, tickformat: ".0%", tickfont: { color: ink }, outlinewidth: 0 },
      },
      hovertemplate: "%{text}<extra></extra>",
      showlegend: false,
    });

    // The tokens themselves along the bottom; with many, only some are named so they stay readable.
    const every = Math.ceil(count / 40);
    const named = tokens.map((_, i) => i).filter((i) => i % every === 0 || i === count - 1 || i === focus);
    traces.push({
      type: "scatter3d",
      mode: "text",
      x: named,
      y: named.map(() => 0),
      z: named.map(() => -1.2),
      textposition: "bottom center",
      text: named.map((i) => visible(tokens[i])),
      textfont: { color: named.map((i) => (i === focus ? NOW : strong)), size: 11 },
      hoverinfo: "skip",
      showlegend: false,
    });
    // Beside the last token: what the model would say next if it stopped at the layer shown.
    const guess = result.lens[Math.min(layer, result.lens.length - 1)];
    if (guess) {
      traces.push({
        type: "scatter3d",
        mode: "text",
        x: [count + 0.4],
        y: [0],
        z: [layer],
        text: [`→ ${visible(guess.token)} (${Math.round(guess.prob * 100)}%)`],
        textposition: "middle right",
        textfont: { color: NOW, size: 15 },
        hoverinfo: "skip",
        showlegend: false,
      });
    }

    const axis = (title: string, range: [number, number], ticks: boolean) => ({
      title: { text: title },
      range,
      color: ink,
      gridcolor: dark ? "#383835" : "#e1e0d9",
      zerolinecolor: dark ? "#383835" : "#e1e0d9",
      showbackground: false,
      showticklabels: ticks,
      showspikes: false,
    });
    const layout = {
      height: 560,
      margin: { l: 0, r: 0, t: 0, b: 0 },
      paper_bgcolor: "rgba(0,0,0,0)",
      font: { family: "system-ui, -apple-system, 'Segoe UI', sans-serif", size: 11, color: ink },
      legend: { x: 0, y: 1, bgcolor: "rgba(0,0,0,0)" },
      // Keeps the camera where the user left it while the layers play and the text grows.
      uirevision: "flow",
      scene: {
        xaxis: axis("tokens, in order", [-1, count + Math.max(3, count * 0.18)], false),
        yaxis: axis("", [-5, 0.5], false),
        zaxis: axis("layer", [-2.5, layers + 0.5], true),
        aspectmode: "manual",
        aspectratio: { x: 2, y: 0.5, z: 1.5 },
        camera: { eye: { x: 0.3, y: -2.05, z: 0.45 }, center: { x: 0.1, y: 0, z: -0.02 } },
      },
    };
    const config = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["toImage", "resetCameraLastSave3d"] };

    void import("plotly.js-gl3d-dist-min").then(async ({ default: Plotly }) => {
      if (cancelled) return;
      const plot = await Plotly[drawn.current ? "react" : "newPlot"](element, traces, layout, config);
      if (!drawn.current) {
        drawn.current = true;
        plot.on("plotly_click", (event) => {
          const token = event.points[0]?.customdata;
          if (typeof token === "number") pick.current(focused.current === token ? null : token);
        });
      }
    });
    return () => {
      cancelled = true;
    };
  }, [result, flow, arcs, layer, travel, hideFirst, focus, dark, tokens, layers]);

  useEffect(() => {
    const element = container.current;
    return () => {
      if (element) void import("plotly.js-gl3d-dist-min").then(({ default: Plotly }) => Plotly.purge(element));
    };
  }, []);

  return (
    <div
      ref={container}
      style={{ width: "100%", height: 560 }}
      role="img"
      aria-label={`3D view of ${tokens.length} tokens passing through ${layers} layers, shown up to layer ${layer}`}
    />
  );
}
