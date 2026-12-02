// A tensor as a 3D surface you can rotate: rows and columns on the floor, value as height.
// Drawn with Plotly's 3D bundle, which is large, so this file is loaded only when asked for.

import { useEffect, useRef } from "react";
import type { Preview } from "./api";
import { useDark } from "./charts";

const BLUES = [[0, "#cde2fb"], [0.35, "#86b6ef"], [0.7, "#3987e5"], [1, "#0d366b"]];
const BLUE_RED = [[0, "#184f95"], [0.25, "#6da7ec"], [0.5, "#f0efec"], [0.75, "#e98a89"], [1, "#b02a2a"]];

export default function Surface3D({ preview }: { preview: Preview }) {
  const container = useRef<HTMLDivElement | null>(null);
  const dark = useDark();

  useEffect(() => {
    const element = container.current;
    if (!element) return;
    let cancelled = false;
    const signed = preview.mode === "values";
    const z = Array.from({ length: preview.rows }, (_, r) => preview.values.slice(r * preview.cols, (r + 1) * preview.cols));
    const ink = dark ? "#c3c2b7" : "#52514e";
    const grid = dark ? "#383835" : "#e1e0d9";
    const axis = (title: string) => ({ title: { text: title }, color: ink, gridcolor: grid, zerolinecolor: grid, showbackground: false });
    const bound = Math.max(Math.abs(preview.min ?? 0), Math.abs(preview.max ?? 0)) || 1;

    void import("plotly.js-gl3d-dist-min").then(({ default: Plotly }) => {
      if (cancelled) return;
      void Plotly.newPlot(
        element,
        [
          {
            type: "surface",
            z,
            colorscale: signed ? BLUE_RED : BLUES,
            // A signed surface is centred on zero so blue is always negative and red positive.
            ...(signed ? { cmin: -bound, cmax: bound } : {}),
            colorbar: { thickness: 10, len: 0.6, tickfont: { color: ink }, outlinewidth: 0 },
            hovertemplate: `row %{y}, column %{x}<br>${signed ? "value" : "mean |w|"} %{z:.4g}<extra></extra>`,
            contours: { z: { show: false } },
          },
        ],
        {
          height: 480,
          margin: { l: 0, r: 0, t: 0, b: 0 },
          paper_bgcolor: "rgba(0,0,0,0)",
          font: { family: "system-ui, -apple-system, 'Segoe UI', sans-serif", size: 11, color: ink },
          scene: {
            xaxis: axis("column"),
            yaxis: axis("row"),
            zaxis: axis(signed ? "value" : "mean |w|"),
            aspectmode: "manual",
            aspectratio: { x: 1, y: Math.max(0.3, Math.min(1, preview.rows / preview.cols)), z: 0.5 },
            camera: { eye: { x: 1.4, y: -1.4, z: 0.9 } },
          },
        },
        { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["toImage", "resetCameraLastSave3d"] },
      );
    });
    return () => {
      cancelled = true;
      void import("plotly.js-gl3d-dist-min").then(({ default: Plotly }) => Plotly.purge(element));
    };
  }, [preview, dark]);

  return <div ref={container} style={{ width: "100%", height: 480 }} role="img" aria-label="3D surface of the tensor" />;
}
