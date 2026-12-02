import { lazy, Suspense, useEffect, useRef, useState } from "react";

import type { LiveResult } from "./api";
import { integer } from "./format";
import { Notice, Section, Spinner } from "./ui";

const Flow3D = lazy(() => import("./Flow3D"));
const visible = (token: string) => token.replace(/ /g, "·").replace(/\n/g, "↵") || "∅";

interface Props {
  result: LiveResult;
  busy: boolean;
  /** The model is writing on its own, a token at a time, playing each step. */
  watching: boolean;
  onWatch: (on: boolean) => void;
  /** It also moves on to a new prompt by itself, so it never stops. */
  auto: boolean;
  onAuto: (on: boolean) => void;
  /** The prompts it works through on its own, one per line. */
  prompts: string;
  onPrompts: (prompts: string) => void;
  /** Called when the layers of one step have finished playing while watching. */
  onPlayed: () => void;
}

/** The whole text passing up through the model, played layer by layer. */
export function Flow({ result, busy, watching, onWatch, auto, onAuto, prompts, onPrompts, onPlayed }: Props) {
  const flow = result.flow;
  const layers = flow?.change.length ?? 0;
  // Each layer is played in a few frames, in which its reads travel along their arcs.
  const frames = layers > 16 ? 2 : 4;
  const [step, setStep] = useState(layers * frames);
  const [playing, setPlaying] = useState(false);
  const [focus, setFocus] = useState<number | null>(null);
  const [hideFirst, setHideFirst] = useState(true);
  const played = useRef(onPlayed);
  played.current = onPlayed;
  const layer = Math.min(Math.floor(step / frames), layers);
  const end = layers * frames;

  // A new result: while watching it is played from the bottom; otherwise the whole model is shown.
  useEffect(() => {
    if (watching && flow) {
      setStep(0);
      setPlaying(true);
    } else {
      setStep(end);
      setPlaying(false);
      // Nothing to play (a long text, or an engine with no inside view): carry on all the same.
      if (watching) played.current();
    }
    setFocus((f) => (f !== null && f < result.tokens.length ? f : null));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result]);

  useEffect(() => {
    if (!playing) return;
    if (step >= end) {
      setPlaying(false);
      if (watching) played.current();
      return;
    }
    // A step takes about the same time whatever the depth of the model.
    const wait = Math.max(Math.min(Math.max(1500 / Math.max(layers, 1), 40), 420) / frames, 20);
    const timer = window.setTimeout(() => setStep((s) => s + 1), wait);
    return () => window.clearTimeout(timer);
  }, [playing, step, end, layers, frames, watching]);

  return (
    <Section title="The model at work, in 3D" k="chart.flow">
      {!flow && !watching ? (
        <Notice>
          {result.structure
            ? "This view is drawn for texts of up to 96 tokens, so that every link can still be told apart. Shorten the text to see it."
            : "This engine runs the model as a sealed unit, so what happens inside cannot be drawn. Choose PyTorch or MLX as the engine."}
        </Notice>
      ) : (
        <>
          <p className="muted small">
            Each column is a token and each level a layer: a dot is the token's vector after that layer, darker where
            the layer changed it more. An arc shows a token reading from an earlier one, thicker for stronger
            attention; while it plays, the moving points are those reads on their way. Drag to rotate, scroll to
            zoom, and click a dot to follow one token.
          </p>
          <div className="controls">
            <button
              className="primary"
              disabled={watching || !flow}
              onClick={() => {
                if (!playing && step >= end) setStep(0);
                setPlaying(!playing);
              }}
            >
              {playing && !watching ? "Pause" : "Play the layers"}
            </button>
            <label>
              Up to layer{" "}
              <input
                type="range"
                min={0}
                max={layers}
                value={layer}
                disabled={watching}
                onChange={(e) => {
                  setPlaying(false);
                  setStep(Number(e.target.value) * frames);
                }}
              />{" "}
              {layer === 0 ? "embeddings" : `${layer} of ${layers}`}
            </label>
            <button onClick={() => onWatch(!watching)} disabled={(busy && !watching) || auto} title="The model writes one token at a time, and every step is played">
              {watching && !auto ? "Stop" : "Watch it write"}
            </button>
            <button onClick={() => onAuto(!auto)} disabled={busy && !watching} title="Works through a list of prompts by itself, without stopping">
              {auto ? "Stop" : "Run on its own"}
            </button>
            <label title="Nearly every token reads the first one, which acts as a resting place; those arcs bury the others">
              <input type="checkbox" checked={hideFirst} onChange={(e) => setHideFirst(e.target.checked)} /> Hide reads of the first token
            </label>
            {focus !== null && (
              <span className="active-controls">
                Following “{visible(result.tokens[focus])}” (token {integer(focus + 1)}){" "}
                <button className="link" onClick={() => setFocus(null)}>Show all</button>
              </span>
            )}
          </div>
          {watching && (
            <p className="tokens reading" aria-live="polite">
              <span className="muted">{auto ? "Running on its own:" : "Writing:"}</span> {result.text}
            </p>
          )}
          <details>
            <summary className="muted small">Prompts used when it runs on its own</summary>
            <textarea
              rows={6}
              style={{ width: "100%" }}
              value={prompts}
              onChange={(e) => onPrompts(e.target.value)}
              aria-label="Prompts to work through, one per line"
            />
            <p className="muted small">One per line. It writes a few tokens for each, then moves to the next, and starts again after the last.</p>
          </details>
          {flow && (
            <Suspense fallback={<Spinner label="Loading the 3D view" />}>
              <Flow3D
                result={result}
                flow={flow}
                layer={layer}
                travel={playing && layer < layers ? ((step % frames) + 1) / frames : null}
                hideFirst={hideFirst}
                focus={focus}
                onFocus={setFocus}
              />
            </Suspense>
          )}
        </>
      )}
    </Section>
  );
}
