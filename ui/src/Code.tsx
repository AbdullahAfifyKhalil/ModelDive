// The program that would produce this model: its architecture and a training run, in cells.

import { useState } from "react";

import { api, type CodeCheck, type CodeReport, type ModelDetail } from "./api";
import { integer } from "./format";
import { useAsync } from "./hooks";
import { Notice, Section, Spinner } from "./ui";

function download(name: string, text: string, type: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type }));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}

/** One script: every cell in order, each under a comment with its title. */
const asScript = (report: CodeReport) =>
  report.cells.map((cell) => `# %% ${cell.title}\n# ${cell.explain}\n\n${cell.code}`).join("\n\n");

/** A Jupyter notebook: a text cell explaining each code cell. */
const asNotebook = (report: CodeReport) =>
  JSON.stringify(
    {
      cells: report.cells.flatMap((cell) => [
        { cell_type: "markdown", metadata: {}, source: [`## ${cell.title}\n`, "\n", cell.explain] },
        { cell_type: "code", metadata: {}, execution_count: null, outputs: [], source: cell.code.replace(/\n$/, "").split(/(?<=\n)/) },
      ]),
      metadata: { kernelspec: { display_name: "Python 3", language: "python", name: "python3" }, language_info: { name: "python" } },
      nbformat: 4,
      nbformat_minor: 5,
    },
    null,
    1,
  );

function Verdict({ check }: { check: CodeCheck }) {
  const counts = `${integer(check.matched)} of ${integer(check.in_file)} tensors in the file match by name and shape`;
  if (check.verdict === "exact") {
    return (
      <Notice level="good">
        This code builds this model's architecture exactly: all {integer(check.in_file)} tensors match by name and
        shape ({integer(check.parameters)} parameters).
      </Notice>
    );
  }
  return (
    <>
      <Notice level="warning">
        {check.verdict === "renamed"
          ? `The code builds a model of exactly the same size (${integer(check.parameters)} parameters), but the library installed here keeps some weights under other names than this file does; it converts between them when loading. ${counts}.`
          : check.verdict === "subset"
            ? `Every tensor this code creates is in the file with the same shape (${integer(check.matched)} tensors, ${integer(check.parameters)} parameters). The file also holds ${integer(check.counts.missing)} tensors that the library installed here does not create, so it leaves them unused.`
            : `The code does not match the file completely: ${counts}. The code creates ${integer(check.parameters)} parameters and the file holds ${integer(check.file_parameters)}.`}
      </Notice>
      <table className="plain">
        <tbody>
          {check.counts.missing > 0 && (
            <tr>
              <th>In the file, not created by the code ({integer(check.counts.missing)})</th>
              <td><code>{check.missing.slice(0, 6).join(", ")}{check.counts.missing > 6 ? ", …" : ""}</code></td>
            </tr>
          )}
          {check.counts.extra > 0 && (
            <tr>
              <th>Created by the code, not in the file ({integer(check.counts.extra)})</th>
              <td><code>{check.extra.slice(0, 6).join(", ")}{check.counts.extra > 6 ? ", …" : ""}</code></td>
            </tr>
          )}
          {check.counts.different > 0 && (
            <tr>
              <th>Different shapes ({integer(check.counts.different)})</th>
              <td><code>{check.different.slice(0, 4).map((d) => `${d.name}: file ${d.file.join("×")}, code ${d.code.join("×")}`).join("; ")}</code></td>
            </tr>
          )}
        </tbody>
      </table>
    </>
  );
}

export function Code({ model }: { model: ModelDetail }) {
  const report = useAsync<CodeReport>(() => api.code(model.id), [model.id]);
  const [check, setCheck] = useState<CodeCheck | null>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<string | null>(null);

  if (report.loading) return <div className="page"><Spinner label="Writing the code" /></div>;
  if (report.error || !report.data) return <div className="page"><Notice level="error">{report.error ?? "No code could be written for this model."}</Notice></div>;
  const data = report.data;

  const run = async () => {
    setChecking(true);
    setError(null);
    try {
      setCheck(await api.checkCode(model.id));
    } catch (e) {
      setCheck(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setChecking(false);
    }
  };
  const copy = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopied(id);
    window.setTimeout(() => setCopied((c) => (c === id ? null : c)), 1500);
  };

  return (
    <div className="page">
      <Section title="The code that makes this model" k="feature.code">
        <p>
          {data.approach === "library"
            ? `Run these cells in order on the data the model was trained on and you get a ${data.class} with this architecture, trained from scratch.`
            : "These cells declare every layer of this model from its file and set up a training run around them."}
        </p>
        <ul className="notes">
          {data.notes.map((note) => (
            <li key={note} className="muted small">{note}</li>
          ))}
        </ul>
        <div className="controls">
          <button className="primary" onClick={() => download(`${data.filename}.ipynb`, asNotebook(data), "application/x-ipynb+json")}>Download notebook</button>
          <button onClick={() => download(`${data.filename}.py`, asScript(data), "text/x-python")}>Download script</button>
          <button onClick={() => copy("all", asScript(data))}>{copied === "all" ? "Copied" : "Copy all"}</button>
          <button onClick={run} disabled={checking || !data.checkable} title="Runs the architecture cell and compares every tensor it creates with the file">
            {checking ? "Checking…" : "Check it builds this model"}
          </button>
        </div>
        {!data.checkable && (
          <p className="muted small">
            This format renames and repacks its tensors, so the code cannot be checked against it one tensor at a
            time. Open the original safetensors version of the model to check.
          </p>
        )}
        {checking && <Spinner label="Building the architecture and comparing it with the file" />}
        {error && <Notice level="error">{error}</Notice>}
        {check && !checking && <Verdict check={check} />}
      </Section>

      {data.cells.map((cell) => (
        <Section
          key={cell.id}
          title={cell.title}
          aside={<button className="link" onClick={() => copy(cell.id, cell.code)}>{copied === cell.id ? "Copied" : "Copy"}</button>}
        >
          <p className="muted small">{cell.explain}</p>
          <pre className="code-cell"><code>{cell.code}</code></pre>
        </Section>
      ))}
    </div>
  );
}
