// The weight-only laboratory: static analysis of stored weights. The model is never run.

import { useState } from "react";

import { api, type LabInfo, type LabResult, type ModelDetail } from "./api";
import { bytes, integer, num } from "./format";
import { useAsync, useJob } from "./hooks";
import { JobProgress, Notice, Section, Spinner } from "./ui";

const STRUCTURAL = [
  ["streaming_statistics", "Statistics"],
  ["spectral_summary", "Singular spectra"],
  ["template_match", "Template match (small matrices)"],
] as const;
const HEADS = [
  ["head_spectra", "QK and OV spectra"],
  ["token_paths", "Token paths through each head"],
  ["composition", "Composition between heads"],
] as const;

export function Lab({ model }: { model: ModelDetail }) {
  const info = useAsync<LabInfo>(() => api.lab(model.id), [model.id]);
  const { state, start, cancel } = useJob<LabResult>();
  const [regex, setRegex] = useState(".*(q_proj|k_proj|v_proj|o_proj)\\.weight$");
  const [structural, setStructural] = useState<Set<string>>(new Set(["streaming_statistics", "spectral_summary"]));
  const [heads, setHeads] = useState<Set<string>>(new Set(["head_spectra", "token_paths"]));
  const [layers, setLayers] = useState("0:2");
  const [headRange, setHeadRange] = useState("0:2");
  const [sources, setSources] = useState("0:64");
  const [memory, setMemory] = useState(8);

  if (info.loading) return <div className="page"><Spinner label="Reading the checkpoint's headers" /></div>;
  const data = info.data;
  if (!data?.available) {
    return (
      <div className="page">
        <Section title="Weight-only laboratory" k="feature.lab">
          <Notice>
            <span>
              <strong>The laboratory cannot read this model.</strong> {data?.reason ?? info.error} It reads
              safetensors checkpoints only: GGUF, ONNX, pickle files and packed formats are not analysed here.
            </span>
          </Notice>
        </Section>
      </div>
    );
  }
  const busy = state.status === "running";
  const semantic = data.adapter.adapter !== "generic";
  const toggle = (set: Set<string>, update: (next: Set<string>) => void, item: string) => {
    const next = new Set(set);
    if (!next.delete(item)) next.add(item);
    update(next);
  };
  const result = state.result;

  return (
    <div className="page">
      <Section title="Weight-only laboratory" k="feature.lab">
        <Notice>
          This tab does mathematics on the stored weights. The model is not built or run: no prompts, activations or
          outputs are used, and nothing here measures intelligence, knowledge, or what could be removed.
        </Notice>
        <table className="facts">
          <tbody>
            <tr><th>Checkpoint</th><td>{integer(data.tensors)} tensors, {bytes(data.payload_bytes)}, stored as {data.dtypes.join(", ")}</td></tr>
            <tr><th>Analysable as ordinary weights</th><td>{integer(data.analysable)} tensors{data.quantization_suspected ? `; ${integer(data.quantization_suspected)} look packed or quantized and are skipped` : ""}</td></tr>
            <tr><th>Architecture adapter</th><td>{data.adapter.adapter} ({data.adapter.revision})</td></tr>
            <tr><th>Verified</th><td>{data.adapter.verified.join("; ") || "nothing beyond the tensor headers"}</td></tr>
            {data.adapter.unsupported.length > 0 && <tr><th>Not modelled</th><td>{data.adapter.unsupported.join("; ")}</td></tr>}
          </tbody>
        </table>
        {data.problems.map((p) => (
          <Notice key={p.detail} level="warning">{p.detail}</Notice>
        ))}
      </Section>

      <Section title="Structural scan">
        <p className="muted small">Statistics and spectra of the tensors whose names match a pattern. Works for any safetensors checkpoint.</p>
        <div className="controls">
          <label className="grow">
            Tensors matching{" "}
            <input className="grow" value={regex} onChange={(e) => setRegex(e.target.value)} style={{ minWidth: 340 }} aria-label="Regular expression over tensor names" />
          </label>
          <label title="Working-set budget for analysis arrays. Anything that would not fit is declined, not loaded">
            Memory budget <input type="number" min={0.5} step={0.5} value={memory} onChange={(e) => setMemory(Number(e.target.value))} style={{ width: 64 }} /> GiB
          </label>
        </div>
        <div className="controls">
          {STRUCTURAL.map(([id, label]) => (
            <label key={id}>
              <input type="checkbox" checked={structural.has(id)} onChange={() => toggle(structural, setStructural, id)} /> {label}
            </label>
          ))}
          <button className="primary" disabled={busy || structural.size === 0}
            onClick={() => start("lab", [model.id], { analyses: [...structural], tensor_regex: regex, memory_budget_gib: memory })}>
            Run the scan
          </button>
        </div>
      </Section>

      <Section title="Attention heads">
        {semantic ? (
          <>
            <p className="muted small">
              Products of the weights wired together in a head. Ranges are half-open: 0:2 means 0 and 1. This model has{" "}
              {integer(data.adapter.layers)} layers of {integer(data.adapter.heads)} heads and {integer(data.adapter.vocab)} tokens.
            </p>
            <div className="controls">
              <label>Layers <input value={layers} onChange={(e) => setLayers(e.target.value)} style={{ width: 72 }} /></label>
              <label>Heads <input value={headRange} onChange={(e) => setHeadRange(e.target.value)} style={{ width: 72 }} /></label>
              <label>Source token ids <input value={sources} onChange={(e) => setSources(e.target.value)} style={{ width: 96 }} /></label>
            </div>
            <div className="controls">
              {HEADS.map(([id, label]) => (
                <label key={id}>
                  <input type="checkbox" checked={heads.has(id)} onChange={() => toggle(heads, setHeads, id)} /> {label}
                </label>
              ))}
              <button className="primary" disabled={busy || heads.size === 0}
                onClick={() => start("lab", [model.id], { analyses: [...heads], layers, heads: headRange, source_token_ids: sources, rope_offsets: [0, 1, 8], memory_budget_gib: memory })}>
                Analyse the heads
              </button>
            </div>
          </>
        ) : (
          <p className="muted">
            Heads cannot be located in this model: {data.adapter.unsupported.join("; ") || "no architecture adapter applies"}.
            Adapters exist for Llama-style dense decoders and the reference attention-only format. Statistics and
            spectra above still work.
          </p>
        )}
      </Section>

      {busy && <JobProgress job={state} onCancel={cancel} />}
      {state.error && <Notice level="error">{state.error}</Notice>}
      {result && !busy && (
        <Section title="Report">
          <p className="muted small">
            {integer(result.measurements)} measurements, {integer(result.hypotheses)} hypotheses, {integer(result.declined)} declined.{" "}
            {integer(result.scope.parameters_analysed)} of {integer(result.scope.parameters_stored)} parameters analysed;{" "}
            {integer(result.scope.not_selected)} tensors were not selected. Took {num(result.usage.wall_seconds, 3)} seconds. Files:{" "}
            <code>{result.directory}</code>
          </p>
          <iframe className="lab-report" title="Static analysis report" sandbox="allow-scripts" srcDoc={result.report_html} />
        </Section>
      )}
    </div>
  );
}
