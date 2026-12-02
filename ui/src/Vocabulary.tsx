import { useState } from "react";

import { api } from "./api";
import { useAsync } from "./hooks";
import { Info } from "./Knowledge";
import { OpenDialog } from "./OpenDialog";
import { Notice } from "./ui";

/**
 * Says so when a model's tokens cannot be named (its tokenizer file is missing or damaged), and
 * offers to take the vocabulary from another copy of the same model.
 */
export function Vocabulary({ modelId }: { modelId: string }) {
  const [version, setVersion] = useState(0);
  const status = useAsync(() => api.vocabulary(modelId), [modelId, version]);
  const [path, setPath] = useState("");
  const [browsing, setBrowsing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const borrow = async (from: string) => {
    if (!from.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await api.borrowVocabulary(modelId, from.trim());
      setBrowsing(false);
      setVersion((v) => v + 1);
      // Every view that names tokens was computed without them, so start them afresh.
      window.location.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const data = status.data;
  if (!data) return null;
  if (data.tokens > 0) {
    return data.borrowed_from ? (
      <p className="muted small">
        Token names come from another copy of this model: {data.borrowed_from}
        <Info k="concept.vocabulary" />
      </p>
    ) : null;
  }
  return (
    <div className="vocabulary">
      <Notice level="warning">
        <span>
          <strong>This model's tokens cannot be named.</strong>{" "}
          {data.problem ?? "No tokenizer was found beside the model."} Without it, text cannot be turned into tokens
          and rows cannot be read as words.
          <Info k="concept.vocabulary" />
        </span>
      </Notice>
      <form
        className="controls"
        onSubmit={(e) => {
          e.preventDefault();
          borrow(path);
        }}
      >
        <input
          className="grow"
          value={path}
          onChange={(e) => setPath(e.target.value)}
          placeholder="Path to a tokenizer.json, a GGUF, or a folder of the same model"
          aria-label="Where to take the vocabulary from"
        />
        <button type="button" onClick={() => setBrowsing(true)} disabled={busy}>Browse…</button>
        <button className="primary" disabled={busy || !path.trim()}>Use this vocabulary</button>
      </form>
      {error && !browsing && <Notice level="error">{error}</Notice>}
      {browsing && <OpenDialog onOpen={borrow} onClose={() => setBrowsing(false)} busy={busy} error={error} label="Choose where to take the vocabulary from" />}
    </div>
  );
}
