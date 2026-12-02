// A cloud of points you can rotate: the rows of a matrix laid out in three dimensions.
// Drawn with Plotly's 3D bundle, so this file is loaded only when a projection is shown.

import { useEffect, useRef } from "react";
import type { ProjectionResult } from "./api";
import { useDark } from "./charts";

const BLUES = [[0, "#cde2fb"], [0.35, "#86b6ef"], [0.7, "#3987e5"], [1, "#0d366b"]];
const BLUES_DARK = [[0, "#0d366b"], [0.35, "#1c5cab"], [0.7, "#3987e5"], [1, "#cde2fb"]];
const HIGHLIGHT = "#eb6834"; // the second categorical hue: these points are a different series

interface Props {
  result: ProjectionResult;
  /** Rows to pick out, by row number. The first is the selected one. */
  highlighted: number[];
  onPick: (row: number) => void;
}

export default function Cloud3D({ result, highlighted, onPick }: Props) {
  const container = useRef<HTMLDivElement | null>(null);
  const drawn = useRef(false);
  const pick = useRef(onPick);
  pick.current = onPick;
  const dark = useDark();

  useEffect(() => {
    const element = container.current;
    if (!element) return;
    let cancelled = false;
    const ink = dark ? "#c3c2b7" : "#52514e";
    const grid = dark ? "#383835" : "#e1e0d9";
    const name = (i: number) => (result.label ? result.label[i] : `row ${result.index[i]}`);
    const position = new Map(result.index.map((row, i) => [row, i]));
    const marked = highlighted.map((row) => position.get(row)).filter((i): i is number => i !== undefined);
    const axis = (title: string) => ({ title: { text: title }, color: ink, gridcolor: grid, zerolinecolor: grid, showbackground: false, showticklabels: false });
    const labels = result.method === "pca" ? ["component 1", "component 2", "component 3"] : ["UMAP 1", "UMAP 2", "UMAP 3"];

    const traces = [
      {
        type: "scatter3d",
        mode: "markers",
        name: result.labelled ? "Tokens" : "Rows",
        x: result.x,
        y: result.y,
        z: result.z,
        text: result.index.map((_, i) => name(i)),
        customdata: result.index,
        marker: {
          size: result.shown > 5000 ? 1.8 : 3,
          color: result.norm,
          colorscale: dark ? BLUES_DARK : BLUES,
          opacity: marked.length ? 0.35 : 0.85,
          colorbar: { title: { text: "row norm", side: "right" }, thickness: 10, len: 0.6, tickfont: { color: ink }, outlinewidth: 0 },
        },
        hovertemplate: "%{text}<br>norm %{marker.color:.3g}<extra></extra>",
      },
      {
        type: "scatter3d",
        // Naming every point is unreadable beyond a handful.
        mode: marked.length <= 16 ? "markers+text" : "markers",
        name: "Selected and matching",
        x: marked.map((i) => result.x[i]),
        y: marked.map((i) => result.y[i]),
        z: marked.map((i) => result.z[i]),
        text: marked.map(name),
        customdata: marked.map((i) => result.index[i]),
        textposition: "top center",
        textfont: { color: dark ? "#ffffff" : "#0b0b0b", size: 11 },
        marker: { size: 5, color: HIGHLIGHT, line: { color: dark ? "#1a1a19" : "#fcfcfb", width: 1 } },
        hovertemplate: "%{text}<extra></extra>",
      },
    ];
    const layout = {
      height: 520,
      margin: { l: 0, r: 0, t: 0, b: 0 },
      paper_bgcolor: "rgba(0,0,0,0)",
      font: { family: "system-ui, -apple-system, 'Segoe UI', sans-serif", size: 11, color: ink },
      showlegend: marked.length > 0,
      legend: { x: 0, y: 1, bgcolor: "rgba(0,0,0,0)" },
      // Keeps the camera where the user left it when only the highlighting changes.
      uirevision: `${result.tensor}:${result.method}`,
      scene: { xaxis: axis(labels[0]), yaxis: axis(labels[1]), zaxis: axis(labels[2]), aspectmode: "cube" },
    };
    const config = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["toImage", "resetCameraLastSave3d"] };

    void import("plotly.js-gl3d-dist-min").then(async ({ default: Plotly }) => {
      if (cancelled) return;
      const plot = await Plotly[drawn.current ? "react" : "newPlot"](element, traces, layout, config);
      if (!drawn.current) {
        drawn.current = true;
        plot.on("plotly_click", (event) => {
          const row = event.points[0]?.customdata;
          if (typeof row === "number") pick.current(row);
        });
      }
    });
    return () => {
      cancelled = true;
    };
  }, [result, highlighted, dark]);

  useEffect(() => {
    const element = container.current;
    return () => {
      if (element) void import("plotly.js-gl3d-dist-min").then(({ default: Plotly }) => Plotly.purge(element));
    };
  }, []);

  return <div ref={container} style={{ width: "100%", height: 520 }} role="img" aria-label={`3D projection of ${result.shown} rows`} />;
}
