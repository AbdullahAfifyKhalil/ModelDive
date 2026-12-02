// The 3D-only Plotly bundle ships no type declarations; this covers the little of it used here.
declare module "plotly.js-gl3d-dist-min" {
  interface PlotElement extends HTMLElement {
    on(event: "plotly_click", handler: (event: { points: { customdata?: unknown }[] }) => void): void;
  }
  const Plotly: {
    newPlot(element: HTMLElement, data: unknown[], layout?: unknown, config?: unknown): Promise<PlotElement>;
    /** Redraws in place; with a constant layout.uirevision the camera stays where the user left it. */
    react(element: HTMLElement, data: unknown[], layout?: unknown, config?: unknown): Promise<PlotElement>;
    purge(element: HTMLElement): void;
  };
  export default Plotly;
}
