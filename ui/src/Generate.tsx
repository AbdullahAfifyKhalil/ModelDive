// Running an image or video generator: the picture forming, which blocks work when, and what each
// word of the prompt draws.

import { useEffect, useMemo, useRef, useState } from "react";

import { type Capabilities, type GenerateResult, type GeneratorInfo, type ModelDetail } from "./api";
import { Heatmap, LineChart } from "./charts";
import { integer, num, percent } from "./format";
import { useJob } from "./hooks";
import { Info } from "./Knowledge";
import { JobProgress, Notice, Section, Unavailable } from "./ui";

const DEVICES: Record<string, string> = { cuda: "NVIDIA GPU", mps: "Apple GPU", xpu: "Intel GPU", cpu: "CPU" };
interface Partial { step: number; steps: number; preview: string | null }

/** One word's map: a grid of cells over the finished picture, more opaque where the word was used. */
function WordMap({ map, under, shape }: { map: number[][]; under: string | undefined; shape: string }) {
  return (
    <div className="word-map" style={{ backgroundImage: under ? `url(${under})` : undefined, aspectRatio: shape }}>
      <div className="word-map-grid" style={{ gridTemplateColumns: `repeat(${map[0].length}, 1fr)` }}>
        {map.flatMap((row, r) =>
          row.map((value, c) => <span key={`${r}:${c}`} style={{ opacity: (value / 99) * 0.85 }} />),
        )}
      </div>
    </div>
  );
}

export function Generate({ model, caps, info }: { model: ModelDetail; caps: Capabilities; info: GeneratorInfo }) {
  const analyzer = caps.model_analyzers.find((a) => a.id === "generate");
  const { state, start, cancel } = useJob<GenerateResult>();
  const video = info.kind === "video";
  const [prompt, setPrompt] = useState(video ? "A red fox running through fresh snow" : "A red fox sitting in fresh snow, photograph");
  const [steps, setSteps] = useState(12);
  const [width, setWidth] = useState(video ? 320 : 512);
  const [height, setHeight] = useState(video ? 192 : 512);
  const [frames, setFrames] = useState(17);
  const [seed, setSeed] = useState(0);
  const [guidance, setGuidance] = useState("");
  const [device, setDevice] = useState("");
  const [shown, setShown] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [word, setWord] = useState(0);
  const [perStep, setPerStep] = useState(false);
  const last = useRef<GenerateResult | null>(null);
  if (state.result) last.current = state.result;
  const result = last.current;
  const busy = state.status === "running";
  const partial = busy ? (state.partial as Partial | undefined) : undefined;
  const options = info.options ?? [];

  // A new result is shown at its last step; a video's frames loop on their own.
  useEffect(() => {
    if (!state.result) return;
    setShown(state.result.steps.length - 1);
    setWord(0);
    setFrame(0);
  }, [state.result]);
  useEffect(() => {
    if (!playing || !result) return;
    if (shown >= result.steps.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setShown((s) => s + 1), 350);
    return () => window.clearTimeout(timer);
  }, [playing, shown, result]);
  const frameCount = result?.frames?.length ?? 0;
  useEffect(() => {
    if (frameCount < 2) return;
    const timer = window.setInterval(() => setFrame((f) => (f + 1) % frameCount), 140);
    return () => window.clearInterval(timer);
  }, [frameCount]);

  const work = useMemo(() => {
    if (!result) return null;
    const values = result.work.flat();
    const known = values.filter((v): v is number => v !== null).sort((a, b) => a - b);
    // One or two blocks (usually the first) change far more than the rest; the scale stops at what
    // most reach so that the others can still be told apart.
    return { values, peak: Math.max(known[Math.floor(known.length * 0.95)] ?? 0, 1e-9) };
  }, [result]);

  if (!info.available) {
    return (
      <div className="page">
        <Section title="Run the generator" k="feature.generate">
          <Notice>
            <span>
              <strong>This generator cannot be run here.</strong> {info.reason}
            </span>
          </Notice>
          <p className="muted small">
            Everything that reads the weights themselves still works for it: Architecture, Code, Logic, Weights, Map
            and Health.
          </p>
        </Section>
      </div>
    );
  }
  if (!analyzer?.available.ok) return <Unavailable title="Running generators" hint={analyzer?.available.hint ?? null} k="tool.diffusers" />;

  const run = () =>
    start("generate", [model.id], { prompt, steps, seed, guidance, device, ...(options.includes("height") ? { width, height } : {}), ...(video ? { frames } : {}) });
  const step = result?.steps[Math.min(shown, (result?.steps.length ?? 1) - 1)];
  const attention = result?.attention;
  const map = attention ? ((perStep ? attention.by_step[shown] : null) ?? attention.overall)[word] : null;
  const final = result?.image ?? result?.frames?.[frame];

  return (
    <div className="page">
      <Section title="Run the generator" k="feature.generate">
        <form
          className="controls"
          onSubmit={(e) => {
            e.preventDefault();
            run();
          }}
        >
          <textarea className="grow" rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} aria-label="What to generate" />
          <button className="primary" disabled={busy || !prompt.trim()}>Generate and look inside</button>
        </form>
        <div className="controls">
          <label title="Each step runs the whole generator once">
            Steps <input type="number" min={1} max={100} value={steps} onChange={(e) => setSteps(Number(e.target.value))} style={{ width: 64 }} />
          </label>
          {options.includes("height") && (
            <>
              <label>
                Width <input type="number" min={16} step={16} value={width} onChange={(e) => setWidth(Number(e.target.value))} style={{ width: 76 }} />
              </label>
              <label>
                Height <input type="number" min={16} step={16} value={height} onChange={(e) => setHeight(Number(e.target.value))} style={{ width: 76 }} />
              </label>
            </>
          )}
          {video && (
            <label title="A video costs roughly as many pictures as it has frames">
              Frames <input type="number" min={1} max={257} value={frames} onChange={(e) => setFrames(Number(e.target.value))} style={{ width: 64 }} />
            </label>
          )}
          <label title="The same seed, prompt and settings give the same result">
            Seed <input type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} style={{ width: 76 }} />
          </label>
          {options.includes("guidance_scale") && (
            <label title="How strongly the prompt is followed. Leave empty for the model's own setting">
              Guidance <input type="number" step={0.5} value={guidance} placeholder="default" onChange={(e) => setGuidance(e.target.value)} style={{ width: 84 }} />
            </label>
          )}
          {(info.devices?.length ?? 0) > 1 && (
            <label>
              Run on{" "}
              <select value={device} onChange={(e) => setDevice(e.target.value)} disabled={busy}>
                <option value="">Fastest available</option>
                {info.devices!.map((d) => (
                  <option key={d} value={d}>{DEVICES[d] ?? d}</option>
                ))}
              </select>
            </label>
          )}
        </div>
        <p className="muted small">
          {info.pipeline}, {video ? "a video generator" : "an image generator"}. The first run loads every part of the
          model, which for a large one takes minutes and a great deal of memory. Start small: a few steps and a small{" "}
          {video ? "clip" : "picture"}.
        </p>
        {busy && <JobProgress job={state} onCancel={cancel} />}
        {busy && partial?.preview && (
          <figure className="forming">
            <img src={partial.preview} alt={`The latents after step ${partial.step}`} />
            <figcaption className="muted small">Forming: step {partial.step} of {partial.steps} (the latents, not yet a picture)</figcaption>
          </figure>
        )}
        {state.error && <Notice level="error">{state.error}</Notice>}
        {result && !busy && <p className="muted small">{result.note} Took {num(result.seconds, 3)} seconds.</p>}
      </Section>

      {result && step && (
        <>
          <Section title="The picture forming" k="chart.denoising">
            <div className="controls">
              <button
                className="primary"
                onClick={() => {
                  if (!playing && shown >= result.steps.length - 1) setShown(0);
                  setPlaying(!playing);
                }}
              >
                {playing ? "Pause" : "Play the steps"}
              </button>
              <label>
                Step{" "}
                <input
                  type="range"
                  min={0}
                  max={result.steps.length - 1}
                  value={shown}
                  onChange={(e) => {
                    setPlaying(false);
                    setShown(Number(e.target.value));
                  }}
                />{" "}
                {step.step} of {result.steps.length}
              </label>
              <span className="muted small">noise level {num(step.timestep, 3)}</span>
            </div>
            <div className="forming-pair">
              <figure>
                {step.preview ? <img src={step.preview} alt={`The latents after step ${step.step}`} /> : <p className="muted">No preview for this layout of latents.</p>}
                <figcaption className="muted small">The latents after step {step.step}. Shapes are faithful; colours are not.</figcaption>
              </figure>
              <figure>
                {final ? <img src={final} alt="The finished result" /> : <p className="muted">The pipeline returned no picture.</p>}
                <figcaption className="muted small">
                  {result.frames ? `The finished video: frame ${frame + 1} of the ${result.frames.length} shown (${integer(result.frame_count ?? 0)} made)` : "The finished picture, decoded by the VAE"}
                </figcaption>
              </figure>
            </div>
            <LineChart
              x={result.steps.slice(1).map((s) => s.step)}
              y={result.steps.slice(1).map((s) => s.moved ?? 0)}
              xLabel="Step"
              yLabel="How far the step moved the latents"
            />
          </Section>

          {work && result.blocks.length > 0 && (
            <Section title="Which blocks work when" k="chart.block_work">
              <p className="muted small">
                One row per step, top to bottom; one column per block, in the order the generator runs them. Darker
                means the block changed what it was given by more; the darkest shade means that much or more.
              </p>
              <Heatmap
                rows={result.work.length}
                cols={result.blocks.length}
                values={work.values}
                mode="sequential"
                domain={[0, work.peak]}
                valueLabel="change made by the block"
                describe={(row, col) => `Step ${row + 1}, ${result.blocks[col]}`}
                caption={`${result.work.length} steps by ${result.blocks.length} blocks`}
              />
            </Section>
          )}

          <Section title="What each word draws" k="chart.prompt_attention">
            {attention && map ? (
              <>
                <p className="muted small">
                  Choose a piece of the prompt to see where in the picture the generator used it. The percentage is
                  that piece's share of all attention paid to the prompt.
                </p>
                <p className="tokens">
                  {attention.words.map((w, i) => (
                    <button key={w.index} className={i === word ? "on" : ""} onClick={() => setWord(i)} title={`${percent(w.share)} of the attention to the prompt`}>
                      {w.text || "∅"} <span className="muted">{percent(w.share)}</span>
                    </button>
                  ))}
                </p>
                <div className="controls">
                  <label>
                    <input type="checkbox" checked={perStep} onChange={(e) => setPerStep(e.target.checked)} /> At step {step.step} only
                    (otherwise averaged over every step)
                  </label>
                  <Info k="technique.cross_attention" />
                </div>
                <WordMap
                  map={map}
                  under={result.image ?? result.frames?.[Math.floor((result.frames?.length ?? 1) / 2)]}
                  shape={result.settings.width && result.settings.height ? `${result.settings.width} / ${result.settings.height}` : "1"}
                />
              </>
            ) : (
              <p className="muted">
                This generator's attention to the prompt could not be read: it has no attention layer that keeps
                picture and prompt apart in a way that can be recorded.
              </p>
            )}
          </Section>
        </>
      )}
    </div>
  );
}
