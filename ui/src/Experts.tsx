// Mixture-of-experts models: how many experts there are, how they differ, and how the router tells them apart.

import { useMemo, useState } from "react";
import { api, type ExpertComparison, type ExpertsReport, type ModelDetail } from "./api";
import { Heatmap, LineChart } from "./charts";
import { count, integer, num, percent } from "./format";
import { useAsync, useJob } from "./hooks";
import { Info } from "./Knowledge";
import { JobProgress, Notice, Section, Spinner, Tile } from "./ui";

const shade = (t: number) => `color-mix(in srgb, var(--series) ${Math.round(Math.min(Math.max(t, 0), 1) * 85 + 8)}%, var(--surface))`;

const MEASURES = [
  { id: "distinctness", label: "How unlike the others" },
  { id: "norms", label: "Size of its weights" },
  { id: "router_norms", label: "Size of its router row" },
] as const;
type Measure = (typeof MEASURES)[number]["id"];

export function Experts({ model, onPick }: { model: ModelDetail; onPick: (name: string) => void }) {
  const report = useAsync<ExpertsReport>(() => api.experts(model.id), [model.id]);
  const { state, start, cancel } = useJob<ExpertComparison>();
  const [measure, setMeasure] = useState<Measure>("distinctness");
  const [selected, setSelected] = useState(0);
  const compared = state.result;
  const data = report.data;

  // Colour runs over the whole grid, so layers can be compared with each other.
  const range = useMemo(() => {
    const values = (compared?.layers ?? []).flatMap((l) => l[measure] ?? []);
    return values.length ? [Math.min(...values), Math.max(...values)] : [0, 1];
  }, [compared, measure]);

  if (report.loading) return <div className="page"><Spinner label="Looking for experts" /></div>;
  if (report.error || !data) return <div className="page"><Notice level="error">{report.error}</Notice></div>;
  if (!data.is_moe) {
    return (
      <div className="empty">
        <h2>
          Not a mixture-of-experts model
          <Info k="technique.moe" />
        </h2>
        <p>
          Every layer of this model has a single feed-forward block, so there are no experts to compare. This tab
          applies to models such as Mixtral, Qwen MoE, DeepSeek and Granite MoE.
        </p>
      </div>
    );
  }

  const layers = data.layers;
  const position = Math.min(selected, layers.length - 1);
  const layer = layers[position];
  const detail = compared?.layers[position];
  const experts = layer.experts;
  const name = (e: number) => `expert ${e + 1}`;

  return (
    <div className="page wide">
      <Section title="Experts in this model" k="feature.experts">
        <div className="tiles">
          <Tile label="Experts per layer" value={integer(data.experts ?? experts)} />
          <Tile label="Used for each token" value={data.top_k ? integer(data.top_k) : "–"} hint="How many experts the router sends each token to" />
          <Tile label="Layers with experts" value={integer(layers.length)} />
          <Tile label="Parameters in experts" value={percent(data.share ?? 0)} hint={`${integer(data.expert_params ?? 0)} of ${integer(data.total_params ?? 0)}`} />
          {data.active_params != null && (
            <Tile label="Active for one token" value={count(data.active_params)}
              hint={`Of ${count(data.total_params ?? 0)}: the parts every token passes through, plus the ${data.top_k} experts it is routed to`} />
          )}
          <Tile label="Parameters per expert" value={count(layer.params_per_expert)} />
        </div>
        <p className="muted small">
          {layer.layout === "stacked"
            ? "This file stores all of a layer's experts together in one tensor, along its first dimension."
            : "This file stores each expert as its own set of tensors."}{" "}
          {layer.router ? "Each layer has a router that scores the experts for every token." : "No router tensor was recognised in these layers."}
        </p>
      </Section>

      <Section
        title="Compare the experts"
        k="chart.expert_grid"
        aside={state.status !== "running" && (
          <button className="primary" onClick={() => start("experts", [model.id])}>{compared ? "Compare again" : "Compare"}</button>
        )}
      >
        {!compared && state.status !== "running" && (
          <p className="muted">
            Reads every expert's weights once and measures how similar the experts within each layer are, and how
            the router separates them.
          </p>
        )}
        {state.status === "running" && <JobProgress job={state} onCancel={cancel} />}
        {state.error && <Notice level="error">{state.error}</Notice>}
        {compared && (
          <>
            <p className="controls">
              <label>
                Colour by{" "}
                <select value={measure} onChange={(e) => setMeasure(e.target.value as Measure)}>
                  {MEASURES.filter((m) => m.id !== "router_norms" || compared.layers.some((l) => l.router_norms)).map((m) => (
                    <option key={m.id} value={m.id}>{m.label}</option>
                  ))}
                </select>
              </label>
              <span className="muted small">
                One row per layer, one square per expert. Click a row to compare its experts below; click a square to
                open that expert's weights.
              </span>
            </p>
            <div className="expert-grid" style={{ gridTemplateColumns: `auto repeat(${experts}, minmax(10px, 26px))` }}>
              {compared.layers.map((l, row) => (
                <div key={l.layer} style={{ display: "contents" }}>
                  <button className={row === position ? "expert-row on" : "expert-row"} onClick={() => setSelected(row)}>
                    layer {l.layer + 1}
                  </button>
                  {(l[measure] ?? []).map((value, e) => (
                    <button
                      key={e}
                      className="switch"
                      style={{ background: shade((value - range[0]) / (range[1] - range[0] || 1)) }}
                      title={`Layer ${l.layer + 1}, ${name(e)}: ${num(value, 3)}`}
                      aria-label={`Layer ${l.layer + 1}, ${name(e)}`}
                      onClick={() => {
                        const tensor = layers[row]?.tensors[e];
                        if (tensor) onPick(tensor);
                      }}
                    />
                  ))}
                </div>
              ))}
            </div>
            <div className="scale" style={{ maxWidth: 360 }}>
              <span>{num(range[0], 3)}</span>
              <i style={{ background: `linear-gradient(to right, ${shade(0)}, ${shade(1)})` }} />
              <span>{num(range[1], 3)}</span>
            </div>
            {compared.layers.length > 1 && (
              <LineChart
                x={compared.layers.map((l) => l.layer + 1)}
                y={compared.layers.map((l) => l.mean_similarity)}
                xLabel="Layer"
                yLabel="Average similarity between experts"
                onPick={setSelected}
              />
            )}
          </>
        )}
      </Section>

      {detail && (
        <div className="live-grid">
          <Section title={`Layer ${layer.layer + 1}: experts against each other`} k="chart.expert_similarity">
            <Heatmap
              rows={experts}
              cols={experts}
              values={detail.similarity.flat()}
              mode="diverging"
              domain={[-1, 1]}
              valueLabel="cosine similarity"
              maxSize={Math.min(420, Math.max(experts * 26, 200))}
              describe={(r, c) => `${name(r)} and ${name(c)}`}
              caption="Similarity of the experts' weights: 1 is identical, 0 unrelated"
            />
          </Section>
          <Section title={`Layer ${layer.layer + 1}: how the router sees them`} k="concept.router">
            {detail.router_similarity ? (
              <Heatmap
                rows={experts}
                cols={experts}
                values={detail.router_similarity.flat()}
                mode="diverging"
                domain={[-1, 1]}
                valueLabel="cosine similarity"
                maxSize={Math.min(420, Math.max(experts * 26, 200))}
                describe={(r, c) => `router rows for ${name(r)} and ${name(c)}`}
                caption="Similarity of the router's rows: experts with similar rows are chosen for similar tokens"
              />
            ) : (
              <p className="muted">No router tensor was recognised in this layer.</p>
            )}
          </Section>
        </div>
      )}
      {layer.router && (
        <p className="muted small">
          To see which experts the router picks for your own text, and to switch experts off, use the Live tab.
          Router of layer {layer.layer + 1}:{" "}
          <button className="link" onClick={() => onPick(layer.router!)}>{layer.router}</button>
        </p>
      )}
    </div>
  );
}
