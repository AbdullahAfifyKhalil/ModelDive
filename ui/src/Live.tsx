// Run the model a token at a time, watch what happens inside, and intervene.

import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { api, type Capabilities, type LiveControls, type LiveResult, type ModelDetail } from "./api";
import { Heatmap } from "./charts";
import { integer, num, percent } from "./format";
import { useAsync, useJob } from "./hooks";
import { Info } from "./Knowledge";
import { Flow } from "./Flow";
import { Generate } from "./Generate";
import { JobProgress, Notice, Section, Unavailable } from "./ui";
import { Vocabulary } from "./Vocabulary";

const DEVICES: Record<string, string> = { cuda: "NVIDIA GPU (CUDA)", mps: "Apple GPU", xpu: "Intel GPU", cpu: "CPU" };
// What the model works through when left to run on its own: varied, so different routes light up.
const PROMPTS = [
  "The capital of France is",
  "Once upon a time, in a small village by the sea,",
  "To make a cup of tea, first",
  "The three primary colours are red,",
  "In Python, a function is defined with the keyword",
  "Water boils at a temperature of",
  "She opened the door and saw",
  "The opposite of hot is",
  "Two plus two equals",
  "The largest planet in our solar system is",
];
const TOKENS_PER_PROMPT = 14;
const visible = (token: string) => token.replace(/ /g, "·").replace(/\n/g, "↵") || "∅";
const key = (layer: number, head: number) => `${layer}:${head}`;
const shade = (strength: number) => `color-mix(in srgb, var(--series) ${Math.round(Math.min(Math.max(strength, 0), 1) * 85)}%, var(--surface))`;

interface Steer {
  more: string;
  less: string;
  layer: number;
  strength: number;
}

export function Live({ model, caps }: { model: ModelDetail; caps: Capabilities }) {
  const analyzer = caps.model_analyzers.find((a) => a.id === "live");
  const { state, start, cancel } = useJob<LiveResult>();
  const [text, setText] = useState("The capital of France is");
  const [temperature, setTemperature] = useState(0);
  const [headsOff, setHeadsOff] = useState<Set<string>>(new Set());
  const [attentionOff, setAttentionOff] = useState<Set<number>>(new Set());
  const [feedForwardOff, setFeedForwardOff] = useState<Set<number>>(new Set());
  const [draft, setDraft] = useState<Steer>({ more: "I love this, it is wonderful", less: "I hate this, it is terrible", layer: -1, strength: 0.4 });
  const [mode, setMode] = useState<"mean" | "zero">("mean");
  const [expertsOff, setExpertsOff] = useState<Set<string>>(new Set());
  const [routingLayer, setRoutingLayer] = useState(0);
  const [steer, setSteer] = useState<Steer | null>(null);
  const [hover, setHover] = useState<{ layer: number; head: number } | null>(null);
  const [watching, setWatching] = useState(false);
  const [auto, setAuto] = useState(false);
  const [prompts, setPrompts] = useState(PROMPTS.join("\n"));
  const promptList = useMemo(() => prompts.split("\n").map((p) => p.trim()).filter(Boolean), [prompts]);
  const prompt = useRef(0);
  const written = useRef(0);
  const offered = useAsync(() => api.engines(model.id), [model.id]);
  const [engineId, setEngineId] = useState<string | null>(null);
  const [device, setDevice] = useState("");
  const engines = offered.data?.engines ?? [];
  const engine = engines.find((e) => e.id === (engineId ?? offered.data?.default)) ?? null;
  // The last finished result stays on screen while the next one is computed.
  const last = useRef<LiveResult | null>(null);
  if (state.result) last.current = state.result;
  const result = last.current;
  const structure = result?.structure;

  const controls: LiveControls = useMemo(
    () => ({
      heads_off: [...headsOff].map((k) => k.split(":").map(Number) as [number, number]),
      attention_off: [...attentionOff],
      feed_forward_off: [...feedForwardOff],
      experts_off: [...expertsOff].map((k) => k.split(":").map(Number) as [number, number]),
      steer,
      mode,
    }),
    [headsOff, attentionOff, feedForwardOff, expertsOff, steer, mode],
  );
  const started = useRef(false);
  const activeCount = headsOff.size + attentionOff.size + feedForwardOff.size + expertsOff.size + (steer ? 1 : 0);

  const run = (nextText: string, generate = 0) => {
    started.current = true;
    setText(nextText);
    start("live", [model.id], { text: nextText, controls, temperature, generate, engine: engine?.id, device });
  };
  // Re-run with the same text whenever a control changes, so its effect shows straight away.
  useEffect(() => {
    if (started.current) start("live", [model.id], { text, controls, temperature, generate: 0, engine: engine?.id, device });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controls]);
  // When text was continued, show what the model wrote.
  useEffect(() => {
    if (state.result && state.result.added) setText(state.result.text);
  }, [state.result]);

  // A failed step ends unattended running, so the error stays on screen instead of being retried.
  useEffect(() => {
    if (state.error) {
      setWatching(false);
      setAuto(false);
    }
  }, [state.error]);

  // Until it is known what kind of model this is, show neither view.
  if (offered.loading) return null;
  if (offered.data?.generator) return <Generate model={model} caps={caps} info={offered.data.generator} />;
  if (!analyzer?.available.ok) return <Unavailable title="Running models live" hint={analyzer?.available.hint ?? null} k="tool.transformers" />;

  const toggle = <T,>(set: Set<T>, update: (next: Set<T>) => void, item: T) => {
    const next = new Set(set);
    if (!next.delete(item)) next.add(item);
    update(next);
  };
  const reset = () => {
    setHeadsOff(new Set());
    setAttentionOff(new Set());
    setFeedForwardOff(new Set());
    setExpertsOff(new Set());
    setSteer(null);
  };
  const busy = state.status === "running";
  const top = result?.candidates[0];
  const peak = result ? Math.max(...result.candidates.map((c) => Math.max(c.prob, result.original?.[c.id] ?? 0)), 1e-9) : 1;
  const hovered = hover && result?.attention ? result.attention[hover.layer][hover.head] : null;
  const steerLayer = draft.layer >= 0 ? draft.layer : Math.floor((structure?.layers ?? 2) / 2);

  return (
    <div className="page wide">
      <Section title="Run the model" k="feature.live">
        <Vocabulary modelId={model.id} />
        <form
          className="controls"
          onSubmit={(e) => {
            e.preventDefault();
            run(text);
          }}
        >
          <textarea className="grow" rows={2} value={text} onChange={(e) => setText(e.target.value)} aria-label="Text to run through the model" />
          <button className="primary" disabled={busy || !engine?.available}>{engine?.inside === false ? "Run" : "Look inside"}</button>
        </form>
        {engines.length > 0 && (
          <div className="controls">
            <label>
              Engine{" "}
              <select value={engine?.id ?? ""} onChange={(e) => setEngineId(e.target.value)} disabled={busy}>
                {engines.map((e) => (
                  <option key={e.id} value={e.id} disabled={!e.available}>
                    {e.title}{e.available ? "" : " (not available)"}
                  </option>
                ))}
              </select>
            </label>
            <Info k="concept.engine" />
            {engine?.id === "torch" && (engine.devices?.length ?? 0) > 1 && (
              <label>
                Run on{" "}
                <select value={device} onChange={(e) => setDevice(e.target.value)} disabled={busy}>
                  <option value="">Fastest available</option>
                  {engine.devices!.map((d) => (
                    <option key={d} value={d}>{DEVICES[d] ?? d}</option>
                  ))}
                </select>
              </label>
            )}
            {engine && <span className="muted small">{engine.detail}</span>}
          </div>
        )}
        {engines.filter((e) => !e.available).map((e) => (
          <p key={e.id} className="muted small">{e.title} is not available: {e.reason}</p>
        ))}
        <div className="controls">
          <button disabled={busy || !result} onClick={() => top && run(text + top.token)} title="Append the most likely token and look again">
            Add next token
          </button>
          <button disabled={busy || !result} onClick={() => run(text, 20)}>Continue 20 tokens</button>
          <button disabled={busy || !result} onClick={() => run(text, 100)}>100</button>
          <label title="How adventurous the choice is when continuing: 0 always takes the most likely token">
            Temperature{" "}
            <input type="range" min={0} max={1.5} step={0.1} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />{" "}
            {temperature.toFixed(1)}
          </label>
          <Info k="concept.temperature" />
          {activeCount > 0 && (
            <span className="active-controls">
              {activeCount} control{activeCount > 1 ? "s" : ""} on <button className="link" onClick={reset}>Reset</button>
            </span>
          )}
        </div>
        {busy && <JobProgress job={state} onCancel={cancel} />}
        {state.error && <Notice level="error">{state.error}</Notice>}
        {!result && !busy && !state.error && (
          <p className="muted">
            The first run loads the model, on the GPU if there is one, which can take a while. Choose the engine
            that suits the model and your hardware.
          </p>
        )}
        {result && (
          <p className="muted small">
            {result.note}{" "}
            {result.limit > 0
              ? `${integer(result.tokens.length)} of up to ${integer(result.limit)} tokens.`
              : result.token_count
                ? `${integer(result.token_count)} tokens.`
                : ""}
          </p>
        )}
        {result?.at_limit && <Notice>The text has reached the limit of {integer(result.limit)} tokens.</Notice>}
      </Section>

      {result && (
        <>
          {(structure || result.flow) && (
            <Flow
              result={result}
              busy={busy}
              watching={watching}
              onWatch={(on) => {
                setWatching(on);
                written.current = 0;
                if (on) run(result.text || text, 1);
              }}
              auto={auto}
              onAuto={(on) => {
                setAuto(on);
                setWatching(on);
                written.current = 0;
                prompt.current = 0;
                if (on) run(promptList[0] ?? text, 1);
              }}
              prompts={prompts}
              onPrompts={setPrompts}
              onPlayed={() => {
                // The next token, once this one has been shown; on its own it moves on to the next prompt.
                written.current += 1;
                const full = result.at_limit || !result.flow || result.tokens.length >= 96;
                if (auto && promptList.length > 0 && (full || written.current >= TOKENS_PER_PROMPT)) {
                  prompt.current = (prompt.current + 1) % promptList.length;
                  written.current = 0;
                  run(promptList[prompt.current], 1);
                } else if (full) setWatching(false);
                else run(result.text, 1);
              }}
            />
          )}

          <Section title="Next token" k="concept.next_token">
            {result.controlled && result.shift !== undefined && (
              <Notice level={result.shift > 0.02 ? "warning" : "info"}>
                {top && result.original_top !== undefined && top.token !== result.original_top
                  ? `Your controls changed the top choice from “${visible(result.original_top)}” to “${visible(top.token)}”.`
                  : "Your controls did not change the top choice."}{" "}
                They moved {percent(result.shift)} of the probability.
              </Notice>
            )}
            <table className="candidates">
              <thead>
                <tr>
                  <th>Token</th>
                  <th>{result.controlled ? "With your controls" : "Probability"}</th>
                  {result.controlled && <th>Unmodified model</th>}
                </tr>
              </thead>
              <tbody>
                {result.candidates.map((c) => (
                  <tr key={c.id}>
                    <td>
                      <button className="link" disabled={busy} onClick={() => run(text + c.token)} title="Choose this token and continue from it">
                        {visible(c.token)}
                      </button>
                    </td>
                    <td><Meter value={c.prob} peak={peak} /></td>
                    {result.controlled && <td><Meter value={result.original?.[c.id] ?? 0} peak={peak} muted /></td>}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted small">Click a token to choose it yourself and continue from there.</p>
          </Section>

          {result.lens.length > 0 && structure && (
          <>
          <div className="live-grid">
            <Section title="How the prediction forms" k="concept.logit_lens">
              <p className="muted small">
                What each layer would say comes next if the model stopped there. The bar is its confidence in the
                final answer{top ? `, “${visible(top.token)}”` : ""}.
              </p>
              <table className="lens-steps">
                <tbody>
                  {[...result.lens].reverse().map((step) => (
                    <tr key={step.label}>
                      <th>{step.label}</th>
                      <td style={{ background: shade(step.prob * 0.7) }} title={`${percent(step.prob)} confident`}>{visible(step.token)}</td>
                      <td><Meter value={step.final_prob} peak={1} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Section>

            <Section title="Switchboard" k="concept.ablation">
              {result.attention && structure ? (
                <>
                  <p className="muted small">
                    One square per attention head: darker means it is focused on a single earlier token. Click a
                    square to switch that head off; use Attn or MLP to switch off a whole layer's attention or
                    feed-forward block.
                  </p>
                  <p className="controls small">
                    <span className="muted">A switched-off part outputs</span>
                    <span className="segmented" role="group" aria-label="How parts are switched off">
                      <button className={mode === "mean" ? "on" : ""} onClick={() => setMode("mean")}>its usual average</button>
                      <button className={mode === "zero" ? "on" : ""} onClick={() => setMode("zero")}>nothing</button>
                    </span>
                  </p>
                  <div className="switchboard" style={{ gridTemplateColumns: `auto repeat(${structure.heads}, minmax(14px, 22px)) auto auto` }}>
                    {result.attention.map((heads, layer) => (
                      <Row key={layer}>
                        <span className="muted small switch-label">{layer + 1}</span>
                        {heads.length === 0 && (
                          <span className="muted small" style={{ gridColumn: `span ${structure.heads}` }}>
                            no attention in this layer (it mixes tokens by convolution)
                          </span>
                        )}
                        {heads.map((weights, head) => {
                          const off = headsOff.has(key(layer, head)) || attentionOff.has(layer);
                          return (
                            <button
                              key={head}
                              className={off ? "switch off" : "switch"}
                              style={off ? undefined : { background: shade(Math.max(...weights)) }}
                              disabled={!structure.can_switch_heads || attentionOff.has(layer)}
                              aria-label={`Layer ${layer + 1} head ${head + 1}${off ? " (off)" : ""}`}
                              aria-pressed={off}
                              onMouseEnter={() => setHover({ layer, head })}
                              onMouseLeave={() => setHover(null)}
                              onClick={() => toggle(headsOff, setHeadsOff, key(layer, head))}
                            />
                          );
                        })}
                        <button className={attentionOff.has(layer) ? "chip off" : "chip"} disabled={!structure.can_switch_attention || heads.length === 0}
                          aria-pressed={attentionOff.has(layer)} onClick={() => toggle(attentionOff, setAttentionOff, layer)}>Attn</button>
                        <button className={feedForwardOff.has(layer) ? "chip off" : "chip"} disabled={!structure.can_switch_feed_forward}
                          aria-pressed={feedForwardOff.has(layer)} onClick={() => toggle(feedForwardOff, setFeedForwardOff, layer)}>MLP</button>
                      </Row>
                    ))}
                  </div>
                  <p className="tokens reading" aria-live="polite">
                    {hover && hovered ? (
                      <>
                        <span className="muted">Layer {hover.layer + 1}, head {hover.head + 1} reads:</span>
                        {result.tokens.map((t, i) => (
                          <span key={i} style={{ background: shade(hovered[i]) }} title={num(hovered[i], 2)}>{visible(t)}</span>
                        ))}
                      </>
                    ) : (
                      <span className="muted">Hover a square to see which tokens that head is reading.</span>
                    )}
                  </p>
                </>
              ) : (
                <p className="muted">This model did not return its attention, so heads cannot be shown.</p>
              )}
            </Section>
          </div>

          {result.routing && structure?.experts ? (
            <Routing
              routing={result.routing}
              tokens={result.tokens}
              experts={structure.experts}
              perToken={structure.experts_per_token ?? 0}
              layer={Math.min(routingLayer, result.routing.length - 1)}
              onLayer={setRoutingLayer}
              off={expertsOff}
              onToggle={(layer, expert) => toggle(expertsOff, setExpertsOff, key(layer, expert))}
            />
          ) : null}

          <Section title="Steer" k="concept.steering">
            <p className="muted small">
              Push the model towards one text and away from another while it runs. Then continue the text to see
              the effect. Strength is measured against the model's own activations: 1 is a push as large as a
              typical activation, and 0.25 to 0.75 is usually enough.
            </p>
            <div className="steer">
              <label>More like <input value={draft.more} onChange={(e) => setDraft({ ...draft, more: e.target.value })} /></label>
              <label>Less like <input value={draft.less} onChange={(e) => setDraft({ ...draft, less: e.target.value })} /></label>
              <label>
                At layer{" "}
                <select value={steerLayer} onChange={(e) => setDraft({ ...draft, layer: Number(e.target.value) })}>
                  {Array.from({ length: structure?.layers ?? 0 }, (_, l) => (
                    <option key={l} value={l}>{l + 1}</option>
                  ))}
                </select>
              </label>
              <label>
                Strength{" "}
                <input type="range" min={-1} max={1} step={0.05} value={draft.strength} onChange={(e) => setDraft({ ...draft, strength: Number(e.target.value) })} />{" "}
                {draft.strength > 0 ? "+" : ""}{draft.strength.toFixed(2)}
              </label>
              <button className="primary" disabled={busy || !draft.more.trim() || !draft.less.trim() || draft.strength === 0}
                onClick={() => setSteer({ ...draft, layer: steerLayer })}>
                {steer ? "Update" : "Apply"}
              </button>
              {steer && <button onClick={() => setSteer(null)}>Stop steering</button>}
            </div>
            {steer && (
              <p className="muted small">
                Steering is on at layer {steer.layer + 1}, strength {steer.strength > 0 ? "+" : ""}{steer.strength.toFixed(2)}. A negative
                strength pushes towards the “less like” text.
              </p>
            )}
          </Section>
          </>
          )}
        </>
      )}
    </div>
  );
}

interface RoutingProps {
  routing: (number[][] | null)[];
  tokens: string[];
  experts: number;
  perToken: number;
  layer: number;
  onLayer: (layer: number) => void;
  off: Set<string>;
  onToggle: (layer: number, expert: number) => void;
}

/** Mixture-of-experts: which experts each layer's router chose for each token, and switches to forbid them. */
function Routing({ routing, tokens, experts, perToken, layer, onLayer, off, onToggle }: RoutingProps) {
  const rows = routing[layer];
  const last = rows?.[rows.length - 1] ?? [];
  const chosen = new Set([...last.keys()].sort((a, b) => last[b] - last[a]).slice(0, perToken || 1));
  const peak = Math.max(...(rows ?? [[0]]).flat(), 1e-9);
  return (
    <Section title="Experts" k="concept.router">
      <p className="controls">
        <label>
          Layer{" "}
          <input type="range" min={0} max={routing.length - 1} value={layer} onChange={(e) => onLayer(Number(e.target.value))} />{" "}
          {layer + 1} of {routing.length}
        </label>
        <span className="muted small">
          Each row is a token, each column an expert; darker means the router favoured it more.
          {perToken ? ` The ${perToken} strongest in a row are the ones that run.` : ""}
        </span>
      </p>
      {rows ? (
        <>
          <Heatmap
            rows={rows.length}
            cols={experts}
            values={rows.flat()}
            mode="sequential"
            domain={[0, peak]}
            valueLabel="router weight"
            maxSize={Math.min(720, Math.max(experts * 22, 240))}
            describe={(r, c) => `“${visible(tokens[r] ?? "")}” (token ${r + 1}), expert ${c + 1}`}
          />
          <p className="controls small">
            <span className="muted">For the last token, layer {layer + 1} uses</span>
            {[...chosen].sort((a, b) => a - b).map((e) => (
              <strong key={e}>expert {e + 1}</strong>
            ))}
          </p>
          <p className="chips" aria-label={`Experts of layer ${layer + 1}`}>
            {Array.from({ length: experts }, (_, e) => {
              const disabled = off.has(key(layer, e));
              return (
                <button key={e} className={disabled ? "chip off" : "chip"} aria-pressed={disabled}
                  title={disabled ? "Allow the router to choose this expert again" : "Forbid the router from choosing this expert in this layer"}
                  onClick={() => onToggle(layer, e)}>
                  {e + 1}
                </button>
              );
            })}
            <span className="muted small">Click an expert to switch it off in this layer; the router then sends tokens to the others.</span>
          </p>
        </>
      ) : (
        <p className="muted">This layer has no router.</p>
      )}
    </Section>
  );
}

function Row({ children }: { children: ReactNode }) {
  // `display: contents` lets each row's cells sit directly in the switchboard's grid.
  return <div style={{ display: "contents" }}>{children}</div>;
}

function Meter({ value, peak, muted }: { value: number; peak: number; muted?: boolean }) {
  return (
    <span className="meter">
      <i style={{ width: `${(value / peak) * 100}%`, background: muted ? "var(--axis)" : undefined }} />
      <b>{percent(value)}</b>
    </span>
  );
}
