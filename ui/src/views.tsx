import { Vocabulary } from "./Vocabulary";
import { useMemo, useState } from "react";
import { api, type Capabilities, type DiffResult, type ModelDetail, type ModelSummary, type ProbeResult, type ScanResult } from "./api";
import { BarList, Heatmap, LineChart } from "./charts";
import { bytes, count, integer, num, percent, shape } from "./format";
import { useAsync, useJob } from "./hooks";
import { Info } from "./Knowledge";
import { JobProgress, Notice, Section, Spinner, Status, Tile, Unavailable } from "./ui";

// -- Overview -----------------------------------------------------------------------

function KeyValues({ data }: { data: Record<string, unknown> }) {
  const entries = Object.entries(data);
  if (entries.length === 0) return <p className="muted">None.</p>;
  return (
    <dl className="kv">
      {entries.map(([key, value]) => (
        <div key={key}>
          <dt>{key}</dt>
          <dd>{typeof value === "object" && value !== null ? <pre>{JSON.stringify(value, null, 2)}</pre> : String(value)}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Overview({ model, onBrowse }: { model: ModelDetail; onBrowse: () => void }) {
  const graph = model.extras.graph;
  // A folder can mix formats ("onnx+safetensors"); explain the folder layout instead.
  const formatEntry =
    model.format !== "mlx" && "files" in model.metadata ? "format.directory" : `format.${model.format}`;
  // Skip wrappers such as a lone top-level "model" and break down what is inside.
  let parent = model.tree;
  const prefix: string[] = [];
  while (parent.children.length === 1 && parent.children[0].children.length > 0) {
    parent = parent.children[0];
    prefix.push(parent.name);
  }
  const modules = [...parent.children].sort((a, b) => b.params - a.params);
  const shown = modules.slice(0, 12);
  const rest = modules.slice(12);
  const moduleRows = shown.map((m) => ({
    label: m.name,
    value: m.params,
    text: `${count(m.params)} · ${percent(m.params / (model.params || 1))}`,
    title: `${integer(m.params)} parameters in ${integer(m.tensors)} tensors`,
  }));
  if (rest.length) {
    const params = rest.reduce((sum, m) => sum + m.params, 0);
    moduleRows.push({ label: `${rest.length} more`, value: params, text: count(params), title: "" });
  }

  return (
    <div className="page">
      <div className="tiles">
        <Tile label="Parameters" value={count(model.params)} hint={integer(model.params)} k="metric.parameters" />
        <Tile label="Size of weights" value={bytes(model.bytes)} k="metric.size" />
        <Tile label="Tensors" value={integer(model.tensor_count)} k="metric.tensors" />
        <Tile label="Format" value={model.format} k={formatEntry} />
      </div>

      <Section title={model.kind.label} k="concept.model_kind">
        <p>
          {model.kind.architecture && <strong>{model.kind.architecture}. </strong>}
          {model.kind.evidence.length > 0 ? (
            <span className="muted">Identified from {model.kind.evidence.join("; ")}.</span>
          ) : (
            <span className="muted">Nothing in the file says what kind of model this is.</span>
          )}
        </p>
      </Section>

      <Section title="Where the parameters are" k="concept.module_breakdown" aside={<button onClick={onBrowse}>Browse weights</button>}>
        {prefix.length > 0 && <p className="muted small">Inside {prefix.join(".")}</p>}
        <BarList rows={moduleRows} />
      </Section>

      <Section title="Data types" k="concept.dtype">
        <table>
          <thead>
            <tr>
              <th>Type</th>
              <th className="n">Tensors</th>
              <th className="n">Parameters</th>
              <th className="n">Size</th>
              <th className="n">Bits per weight</th>
            </tr>
          </thead>
          <tbody>
            {model.dtypes.map((d) => (
              <tr key={d.dtype}>
                <td>{d.dtype}</td>
                <td className="n">{integer(d.tensors)}</td>
                <td className="n">{count(d.params)}</td>
                <td className="n">{bytes(d.bytes)}</td>
                <td className="n">
                  {d.params ? num((d.bytes * 8) / d.params, 3) : "–"}
                  {d.params > 0 && <Info k="metric.bits_per_weight" value={(d.bytes * 8) / d.params} />}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>

      {graph && (
        <Section title="Computation graph" k="concept.onnx_graph">
          <p className="muted">
            {integer(graph.nodes)} nodes. Inputs:{" "}
            {graph.inputs.map((i) => `${i.name} [${i.shape.join(", ")}]`).join("; ") || "none"}. Outputs:{" "}
            {graph.outputs.map((o) => `${o.name} [${o.shape.join(", ")}]`).join("; ") || "none"}.
          </p>
          <BarList rows={graph.ops.slice(0, 15).map((o) => ({ label: o.op, value: o.count, text: integer(o.count) }))} />
        </Section>
      )}

      <Section title="Details">
        <details>
          <summary>
            File metadata ({Object.keys(model.metadata).length})
            <Info k="concept.metadata" />
          </summary>
          <KeyValues data={model.metadata} />
        </details>
        <details>
          <summary>
            Model config ({Object.keys(model.config).length})
            <Info k="concept.config" />
          </summary>
          <KeyValues data={model.config} />
        </details>
        <p className="muted small">{model.path}</p>
      </Section>
    </div>
  );
}

// -- Health scan ------------------------------------------------------------------------

export function Health({ model, onPick }: { model: ModelDetail; onPick: (name: string) => void }) {
  const { state, start, cancel } = useJob<ScanResult>();
  const result = state.result;
  const errors = result?.issues.filter((i) => i.level === "error").length ?? 0;
  const warnings = result?.issues.filter((i) => i.level === "warning").length ?? 0;

  return (
    <div className="page">
      <Section
        title="Health scan"
        k="feature.health"
        aside={state.status !== "running" && (
          <button className="primary" onClick={() => start("scan", [model.id])}>
            {result ? "Scan again" : "Run scan"}
          </button>
        )}
      >
        <p className="muted">
          Reads all {bytes(model.bytes)} of weights once and flags NaN or Inf values, dead and constant tensors, and
          extreme magnitudes.
        </p>
        {state.status === "running" && <JobProgress job={state} onCancel={cancel} />}
        {state.error && <Notice level="error">{state.error}</Notice>}
      </Section>

      {result && (
        <>
          <div className="tiles">
            <Tile label="Tensors read" value={integer(result.tensors.length)} />
            <Tile label="Errors" value={integer(errors)} />
            <Tile label="Warnings" value={integer(warnings)} />
            <Tile label="Could not read" value={integer(result.skipped)} />
          </div>

          <Section title="Findings" k="concept.health_findings">
            {result.issues.length === 0 ? (
              <Notice level="good">No problems found.</Notice>
            ) : (
              <ul className="issues">
                {result.issues.slice(0, 200).map((issue, i) => (
                  <li key={i}>
                    <Status level={issue.level} />
                    <button className="link ellipsis" onClick={() => onPick(issue.name)}>
                      {issue.name}
                    </button>
                    <span className="muted">{issue.message}</span>
                  </li>
                ))}
              </ul>
            )}
            {result.issues.length > 200 && <p className="muted">Showing the first 200 of {integer(result.issues.length)}.</p>}
          </Section>

          <Section title="Spread of each tensor" k="chart.std_by_tensor">
            <LineChart
              x={result.tensors.map((_, i) => i)}
              y={result.tensors.map((t) => t.std)}
              names={result.tensors.map((t) => t.name)}
              yLog
              dots
              xLabel="Tensor, in file order"
              yLabel="Standard deviation"
              onPick={(i) => onPick(result.tensors[i].name)}
            />
            <details>
              <summary>Show as a table</summary>
              <table>
                <thead>
                  <tr>
                    <th>Tensor</th>
                    <th className="n">Shape</th>
                    <th className="n">Mean</th>
                    <th className="n">Std dev</th>
                    <th className="n">Min</th>
                    <th className="n">Max</th>
                    <th className="n">Zeros</th>
                  </tr>
                </thead>
                <tbody>
                  {result.tensors.slice(0, 500).map((t) => (
                    <tr key={t.name}>
                      <td>
                        <button className="link" onClick={() => onPick(t.name)}>{t.name}</button>
                      </td>
                      <td className="n">{shape(t.shape)}</td>
                      <td className="n">{num(t.mean, 3)}</td>
                      <td className="n">{num(t.std, 3)}</td>
                      <td className="n">{num(t.min, 3)}</td>
                      <td className="n">{num(t.max, 3)}</td>
                      <td className="n">{t.zero_fraction === undefined ? "–" : percent(t.zero_fraction)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {result.tensors.length > 500 && <p className="muted">Showing the first 500 of {integer(result.tensors.length)}.</p>}
            </details>
          </Section>
        </>
      )}
    </div>
  );
}

// -- Compare ------------------------------------------------------------------------------

interface CompareProps {
  model: ModelDetail;
  others: ModelSummary[];
  onOpenAnother: () => void;
  onPick: (name: string) => void;
}

export function Compare({ model, others, onOpenAnother, onPick }: CompareProps) {
  const [otherId, setOtherId] = useState<string>("");
  const { state, start, cancel } = useJob<DiffResult>();
  const other = others.find((o) => o.id === otherId) ?? others[0];
  const result = state.result;
  const changed = useMemo(() => result?.tensors.filter((t) => !t.identical) ?? [], [result]);

  if (others.length === 0) {
    return (
      <div className="empty">
        <h2>Open a second model to compare</h2>
        <p>Compare a fine-tune with its base, or two checkpoints from one run, tensor by tensor.</p>
        <button className="primary" onClick={onOpenAnother}>Open another model</button>
      </div>
    );
  }

  return (
    <div className="page">
      <Section title="Compare checkpoints" k="feature.compare">
        <p className="controls">
          <span>
            <strong>{model.name}</strong> against
          </span>
          <select value={other.id} onChange={(e) => setOtherId(e.target.value)} aria-label="Model to compare against">
            {others.map((o) => (
              <option key={o.id} value={o.id}>{o.name}</option>
            ))}
          </select>
          {state.status !== "running" && (
            <button className="primary" onClick={() => start("diff", [model.id, other.id])}>Compare</button>
          )}
        </p>
        {state.status === "running" && <JobProgress job={state} onCancel={cancel} />}
        {state.error && <Notice level="error">{state.error}</Notice>}
      </Section>

      {result && (
        <>
          <div className="tiles">
            <Tile label="Identical" value={integer(result.identical)} />
            <Tile label="Changed" value={integer(result.changed)} />
            <Tile label={`Only in ${result.a}`} value={integer(result.only_in_a.length)} />
            <Tile label={`Only in ${result.b}`} value={integer(result.only_in_b.length)} />
            <Tile label="Shape changed" value={integer(result.shape_mismatch.length)} />
          </div>
          <Section title="Most changed tensors" k="metric.relative_change">
            {result.tensors.length === 0 ? (
              <Notice level="warning">
                The two models have no tensor names in common, so there is nothing to compare. Formats name tensors
                differently (GGUF and safetensors, for example), so compare files of the same kind.
              </Notice>
            ) : changed.length === 0 ? (
              <Notice level="good">Every tensor the two models share is identical.</Notice>
            ) : (
              <>
                <p className="muted">
                  Relative change is the size of the difference divided by the size of the original. Hover a row for
                  its cosine similarity
                  <Info k="metric.cosine" /> and largest single difference
                  <Info k="metric.max_abs_diff" />.
                </p>
                <BarList
                  rows={changed.slice(0, 40).map((t) => ({
                    label: t.name,
                    value: t.relative_change ?? 0,
                    text: t.relative_change === null ? "–" : percent(t.relative_change),
                    title: `cosine similarity ${num(t.cosine, 6)}, largest single difference ${num(t.max_abs_diff)}`,
                    onClick: () => onPick(t.name),
                  }))}
                />
                {changed.length > 40 && <p className="muted">Showing the top 40 of {integer(changed.length)}.</p>}
              </>
            )}
          </Section>
          {(result.only_in_a.length > 0 || result.only_in_b.length > 0 || result.shape_mismatch.length > 0) && (
            <Section title="Structural differences" k="concept.structural_diff">
              {result.shape_mismatch.map((m) => (
                <p key={m.name}>
                  <code>{m.name}</code> <span className="muted">is {shape(m.a)} in one and {shape(m.b)} in the other</span>
                </p>
              ))}
              {([["a", result.only_in_a], ["b", result.only_in_b]] as const).map(([side, names]) =>
                names.length ? (
                  <details key={side}>
                    <summary>{integer(names.length)} only in {result[side]}</summary>
                    <pre>{names.slice(0, 300).join("\n")}</pre>
                  </details>
                ) : null,
              )}
            </Section>
          )}
        </>
      )}
    </div>
  );
}

// -- Graph (Netron, Model Explorer) ------------------------------------------------------------

function Viewer({ model, viewer }: { model: ModelDetail; viewer: Capabilities["integrations"][number] }) {
  const available = viewer.available.ok;
  const launched = useAsync(available ? () => api.launch(viewer.id, model.id) : null, [model.id, viewer.id, available]);
  if (!available) return <Unavailable title={viewer.title} hint={viewer.available.hint} k={viewer.knowledge ?? undefined} />;
  // The usual reason is a file too large for the viewer: a limit, not a fault.
  if (launched.error) return <div className="page"><Notice>{launched.error}</Notice></div>;
  if (!launched.data) return <div className="page"><Spinner label={`Starting ${viewer.title}`} /></div>;
  return (
    <>
      <p className="muted small">
        {launched.data.note ?? `${launched.data.file} in ${viewer.title}.`}{" "}
        <a href={launched.data.url} target="_blank" rel="noreferrer">Open in its own tab</a>
      </p>
      <iframe src={launched.data.url} title={`${viewer.title} graph viewer`} />
    </>
  );
}

export function Graph({ model, caps }: { model: ModelDetail; caps: Capabilities }) {
  const viewers = caps.integrations;
  const [active, setActive] = useState(viewers[0]?.id);
  // Viewers start on first use and stay mounted, so switching back does not reload them.
  const [opened, setOpened] = useState<string[]>(active ? [active] : []);
  const show = (id: string) => {
    setActive(id);
    setOpened((ids) => (ids.includes(id) ? ids : [...ids, id]));
  };
  return (
    <div className="graph">
      <nav className="viewers" aria-label="Graph viewer">
        {viewers.map((v) => (
          <span key={v.id} className={v.id === active ? "viewer active" : "viewer"}>
            <button onClick={() => show(v.id)} aria-current={v.id === active}>{v.title}</button>
            {v.knowledge && <Info k={v.knowledge} />}
          </span>
        ))}
      </nav>
      {viewers.filter((v) => opened.includes(v.id)).map((v) => (
        <div key={v.id} className="viewer-pane" hidden={v.id !== active}>
          <Viewer model={model} viewer={v} />
        </div>
      ))}
    </div>
  );
}

// -- Runtime probe ----------------------------------------------------------------------------

const visible = (token: string) => token.replace(/ /g, "·").replace(/\n/g, "↵") || "∅";

export function Probe({ model, caps }: { model: ModelDetail; caps: Capabilities }) {
  const probe = caps.model_analyzers.find((a) => a.id === "probe");
  const { state, start, cancel } = useJob<ProbeResult>();
  const [text, setText] = useState("The capital of France is");
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(-1);
  const result = state.result;
  const attention = result?.attention;
  const lens = result?.logit_lens;
  const tokens = result?.tokens ?? [];

  if (!probe?.available.ok) return <Unavailable title="Runtime probing" hint={probe?.available.hint ?? null} k="tool.transformers" />;

  const safeLayer = attention ? Math.min(layer, attention.layers - 1) : 0;
  const map = attention
    ? head >= 0 && attention.per_head
      ? attention.per_head[safeLayer][Math.min(head, attention.heads - 1)]
      : attention.mean[safeLayer]
    : null;

  return (
    <div className="page">
      <Section title="Run a prompt through the model" k="feature.probe">
        <p className="muted">
          Loads the model with transformers on the CPU and records what each layer attends to and predicts. Works
          for language models in the Hugging Face folder layout; large models are slow.
        </p>
        <Vocabulary modelId={model.id} />
        <form
          className="controls"
          onSubmit={(e) => {
            e.preventDefault();
            start("probe", [model.id], { text });
          }}
        >
          <input className="grow" value={text} onChange={(e) => setText(e.target.value)} aria-label="Prompt" />
          {state.status !== "running" && <button className="primary" disabled={!text.trim()}>Run</button>}
        </form>
        {state.status === "running" && <JobProgress job={state} onCancel={cancel} />}
        {state.error && <Notice level="error">{state.error}</Notice>}
        {result?.truncated && <Notice>The prompt was cut to the first {tokens.length} tokens.</Notice>}
      </Section>

      {attention && map && (
        <Section title="Attention" k="concept.attention">
          <p className="controls">
            <label>
              Layer{" "}
              <input type="range" min={0} max={attention.layers - 1} value={safeLayer}
                onChange={(e) => setLayer(Number(e.target.value))} />{" "}
              {safeLayer + 1} of {attention.layers}
              <Info k="concept.attention_head" />
            </label>
            {attention.per_head && (
              <label>
                Head{" "}
                <select value={head} onChange={(e) => setHead(Number(e.target.value))}>
                  <option value={-1}>Average of all {attention.heads}</option>
                  {Array.from({ length: attention.heads }, (_, h) => (
                    <option key={h} value={h}>{h + 1}</option>
                  ))}
                </select>
              </label>
            )}
          </p>
          <Heatmap
            rows={tokens.length}
            cols={tokens.length}
            values={map.flat()}
            mode="sequential"
            domain={[0, 1]}
            valueLabel="attention weight"
            maxSize={Math.min(520, Math.max(tokens.length * 28, 200))}
            describe={(r, c) => `“${visible(tokens[r])}” (${r + 1}) attending to “${visible(tokens[c])}” (${c + 1})`}
            caption="Each row is a token; columns show how much it attends to every token"
          />
          <p className="tokens">
            {tokens.map((t, i) => (
              <span key={i} title={`Token ${i + 1}`}>{visible(t)}</span>
            ))}
            <Info k="concept.tokens" />
          </p>
        </Section>
      )}

      {lens && (
        <Section title="Logit lens" k="concept.logit_lens">
          <p className="muted">
            What the model would predict next if it stopped after each layer. Darker cells are more confident.
            {lens.final_norm_applied ? "" : " The final normalisation layer was not found, so early layers may look noisier than they are."}
          </p>
          <div className="scroll-x">
            <table className="lens">
              <thead>
                <tr>
                  <th>After</th>
                  {tokens.map((t, i) => (
                    <th key={i}>{visible(t)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...lens.layers].reverse().map((row) => (
                  <tr key={row.label}>
                    <th>{row.label}</th>
                    {row.per_position.map((cell, i) => (
                      <td key={i} title={`${percent(cell.prob)} confident`}
                        style={{ background: `color-mix(in srgb, var(--series) ${Math.round(cell.prob * 55)}%, transparent)` }}>
                        {visible(cell.token)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <h3>
            Most likely next tokens
            <Info k="concept.next_token" value={lens.layers[lens.layers.length - 1].next_token[0]?.prob} />
          </h3>
          <BarList
            rows={lens.layers[lens.layers.length - 1].next_token.map((t) => ({
              label: visible(t.token),
              value: t.prob,
              text: percent(t.prob),
            }))}
          />
        </Section>
      )}
    </div>
  );
}
