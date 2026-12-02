// The rows of a matrix as a 3D point cloud, with search and nearest neighbours.

import { Vocabulary } from "./Vocabulary";
import { lazy, Suspense, useMemo, useState } from "react";
import { api, type Neighbours, type ProjectionResult, type RowDetail, type RowToken, type TensorInfo } from "./api";
import { LineChart } from "./charts";
import { Info } from "./Knowledge";
import { integer, num, percent } from "./format";
import { useAsync, useJob } from "./hooks";
import { JobProgress, Notice, Section, Spinner, Tile } from "./ui";

const Cloud3D = lazy(() => import("./Cloud3D"));
const MAX_MATCHES = 200;

function TokenList({ title, tokens, onPick }: { title: string; tokens: RowToken[]; onPick?: (row: number) => void }) {
  return (
    <div>
      <div className="muted small">{title}</div>
      <p className="chips">
        {tokens.map((t) =>
          onPick ? (
            <button key={t.row} onClick={() => onPick(t.row)} title={`score ${num(t.score, 3)}`}>{t.token}</button>
          ) : (
            <span key={t.row} className="token-chip" title={`token ${integer(t.row)}, score ${num(t.score, 3)}`}>{t.token}</span>
          ),
        )}
      </p>
    </div>
  );
}

/** One row: its numbers, and what it stands for in terms of the model's tokens. */
function Row({ modelId, detail, rows, onPickToken }: { modelId: string; detail: RowDetail; rows: number; onPickToken?: (row: number) => void }) {
  const meaning = detail.meaning;
  return (
    <>
      <div className="tiles">
        <Tile label="Numbers in the row" value={integer(detail.length)} />
        <Tile label="Length (norm)" value={num(detail.norm)} k="metric.l2_norm" />
        <Tile label="Mean" value={num(detail.mean)} />
        <Tile label="Std dev" value={num(detail.std)} />
        <Tile label="Min" value={num(detail.min)} />
        <Tile label="Max" value={num(detail.max)} />
      </div>
      <LineChart
        x={detail.values.map((_, i) => i * detail.stride)}
        y={detail.values}
        xLabel="Position in the row"
        yLabel={detail.stride > 1 ? `Value (largest of every ${detail.stride})` : "Value"}
      />
      <p className="muted small">
        Largest values: {detail.strongest.map((s) => `column ${integer(s.column)} = ${num(s.value, 3)}`).join(" · ")}
      </p>
      <h3>
        What it means
        <Info k="concept.row_meaning" />
      </h3>
      {meaning.kind === "token" && (
        <p>
          This row is the embedding of the token <strong>“{meaning.token}”</strong> (token number {integer(meaning.id)}):
          the {integer(detail.length)} numbers the model starts from whenever that token appears. Its nearest
          tokens are listed below.
        </p>
      )}
      {meaning.kind === "direction" && (
        <>
          <p>
            This row has as many numbers as a token embedding, so it is a direction in the model's working
            space. Compared with every token's embedding:
          </p>
          <TokenList title="Points most toward" tokens={meaning.toward} onPick={onPickToken} />
          <TokenList title="Points most away from" tokens={meaning.away} onPick={onPickToken} />
        </>
      )}
      {meaning.kind === "dimension" && (
        <>
          <p>
            This matrix has one row for each of the {integer(rows)} dimensions of the model's working space, so row{" "}
            {integer(detail.row)} is dimension {integer(detail.row)}. In the token embeddings, that dimension is:
          </p>
          <TokenList title="Highest for" tokens={meaning.toward} onPick={onPickToken} />
          <TokenList title="Lowest for" tokens={meaning.away} onPick={onPickToken} />
        </>
      )}
      {meaning.kind === "none" && !detail.has_vocabulary && <Vocabulary modelId={modelId} />}
      {meaning.kind === "none" && detail.has_vocabulary && (
        <p className="muted">
          This row cannot be read in tokens: its {integer(detail.length)} numbers match neither the size of a token
          embedding nor one dimension of it, so there is nothing in the vocabulary to compare it with.
        </p>
      )}
      {(meaning.kind === "direction" || meaning.kind === "dimension") && (
        <p className="muted small">Measured against {meaning.table}. This is an approximation; see the “?” above.</p>
      )}
    </>
  );
}

export function EmbeddingSpace({ modelId, tensor }: { modelId: string; tensor: TensorInfo }) {
  const caps = useAsync(api.capabilities, []);
  const { state, start, cancel } = useJob<ProjectionResult>();
  const [method, setMethod] = useState("pca");
  const [query, setQuery] = useState("");
  const [picked, setPicked] = useState<number | null>(null);
  const near = useAsync<Neighbours>(picked === null ? null : () => api.neighbours(modelId, tensor.name, picked), [modelId, tensor.name, picked]);
  const detail = useAsync<RowDetail>(picked === null ? null : () => api.row(modelId, tensor.name, picked), [modelId, tensor.name, picked]);
  const result = state.result;
  const methods = caps.data?.projection_methods ?? ["pca"];

  const needle = query.trim().toLowerCase();
  const matches = useMemo(() => {
    if (!result?.label || !needle) return [];
    const found: number[] = [];
    for (let i = 0; i < result.label.length && found.length < MAX_MATCHES; i++) {
      if (result.label[i].toLowerCase().includes(needle)) found.push(result.index[i]);
    }
    return found;
  }, [result, needle]);

  // The selected row first, then its neighbours, then anything the search matched.
  const highlighted = useMemo(
    () => [...new Set([...(picked === null ? [] : [picked]), ...(near.data?.neighbours.map((n) => n.row) ?? []), ...matches])],
    [picked, near.data, matches],
  );
  const what = result?.labelled ? "tokens" : "rows";

  return (
    <Section
      title="Embedding space"
      k="chart.embedding_space"
      aside={state.status !== "running" && (
        <span className="controls">
          {methods.length > 1 && (
            <select value={method} onChange={(e) => setMethod(e.target.value)} aria-label="Projection method">
              <option value="pca">PCA</option>
              <option value="umap">UMAP (slower)</option>
            </select>
          )}
          <button onClick={() => { setPicked(null); start("projection", [modelId], { tensor: tensor.name, method }); }}>
            {result ? "Redraw" : "Show in 3D"}
          </button>
        </span>
      )}
    >
      {!result && state.status !== "running" && (
        <p className="muted">
          Places each of the {integer(tensor.shape[0])} rows as a point, with similar rows close together. For an
          embedding table every point is a token.
        </p>
      )}
      {state.status === "running" && <JobProgress job={state} onCancel={cancel} />}
      {state.error && <Notice level="error">{state.error}</Notice>}
      {result && (
        <>
          <p className="muted small">
            {result.shown < result.rows
              ? `Showing ${integer(result.shown)} evenly spaced ${what} of ${integer(result.rows)}. `
              : `All ${integer(result.rows)} ${what}. `}
            {result.explained
              ? `These three directions hold ${percent(result.explained.reduce((a, b) => a + b, 0))} of the variation in ${integer(result.cols)} dimensions, so much of the structure is not visible here.`
              : "UMAP keeps neighbours together but distorts large distances."}
          </p>
          {result.labelled && (
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Find tokens"
              placeholder="Find tokens (a dot · marks a leading space)" />
          )}
          {needle && (
            <p className="chips">
              {matches.slice(0, 24).map((row) => (
                <button key={row} onClick={() => setPicked(row)}>{result.label![result.index.indexOf(row)]}</button>
              ))}
              <span className="muted small">
                {matches.length === 0 ? "No tokens match among those shown." : matches.length >= MAX_MATCHES ? `first ${MAX_MATCHES} matches highlighted` : `${matches.length} highlighted`}
              </span>
            </p>
          )}
          <Suspense fallback={<Spinner label="Loading the 3D view" />}>
            <Cloud3D result={result} highlighted={highlighted} onPick={setPicked} />
          </Suspense>
          <p className="muted small">Drag to rotate, scroll to zoom, click a point for its nearest neighbours.</p>
          {picked !== null && (
            <div className="row-detail">
              <h3>
                {near.data?.label ? <>Token “{near.data.label}” <span className="muted">(row {integer(picked)})</span></> : `Row ${integer(picked)}`}
              </h3>
              {detail.loading && <Spinner label="Reading the row" />}
              {detail.error && <Notice level="error">{detail.error}</Notice>}
              {detail.data && <Row modelId={modelId} detail={detail.data} rows={tensor.shape[0]} onPickToken={result.labelled ? setPicked : undefined} />}
            </div>
          )}
          {picked !== null && (
            <div>
              <h3>
                Nearest to {near.data?.label ?? `row ${picked}`}
                {near.data?.label ? <span className="muted"> (row {picked})</span> : null}
              </h3>
              {near.loading && <Spinner label="Comparing with every row" />}
              {near.error && <Notice level="error">{near.error}</Notice>}
              {near.data && (
                <table>
                  <thead>
                    <tr>
                      <th>{result.labelled ? "Token" : "Row"}</th>
                      {result.labelled && <th className="n">Row</th>}
                      <th className="n">Cosine similarity</th>
                    </tr>
                  </thead>
                  <tbody>
                    {near.data.neighbours.map((n) => (
                      <tr key={n.row}>
                        <td><button className="link" onClick={() => setPicked(n.row)}>{n.label ?? `row ${n.row}`}</button></td>
                        {result.labelled && <td className="n">{integer(n.row)}</td>}
                        <td className="n">{num(n.similarity, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              <p className="muted small">Similarity is measured in the full {integer(result.cols)}-dimensional space, not in the picture.</p>
            </div>
          )}
        </>
      )}
    </Section>
  );
}
