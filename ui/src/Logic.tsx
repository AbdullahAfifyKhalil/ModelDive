// How data became this model, step by step, with links to where each step can be seen.

import { api, type LogicReport, type ModelDetail } from "./api";
import { useAsync } from "./hooks";
import { Info, useKnowledge } from "./Knowledge";
import { Notice, Section, Spinner } from "./ui";

interface Props {
  model: ModelDetail;
  /** Opens another tab, at a particular tensor when one is given. */
  onGo: (tab: string, tensor: string | null) => void;
}

export function Logic({ model, onGo }: Props) {
  const report = useAsync<LogicReport>(() => api.logic(model.id), [model.id]);
  const entries = useKnowledge();
  if (report.loading) return <div className="page"><Spinner label="Working out how this model was made" /></div>;
  if (report.error || !report.data) return <div className="page"><Notice level="error">{report.error ?? "Nothing could be explained for this model."}</Notice></div>;
  const data = report.data;

  return (
    <div className="page">
      <Section title="From data to this model" k="feature.logic">
        <p>{data.summary}</p>
        <p className="muted small">
          Each step below names the part of this model it happens in, the cell of the{" "}
          <button className="link" onClick={() => onGo("code", null)}>Code</button> tab that carries it out, and where
          to look to see the result.
        </p>
      </Section>

      {data.steps.map((step, index) => (
        <Section key={step.title} title={`${index + 1}. ${step.title}`}>
          <p>{step.text}</p>
          {step.facts.length > 0 && (
            <table className="facts">
              <tbody>
                {step.facts.map((fact) => (
                  <tr key={fact.label}>
                    <th>{fact.label}</th>
                    <td>{fact.value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <div className="logic-links">
            {step.cell && (
              <button onClick={() => onGo("code", null)} title="The cell of the Code tab that performs this step">
                In the code: {step.cell_title}
              </button>
            )}
            {step.links.map((link) => (
              <button key={link.label} onClick={() => onGo(link.tab, link.tensor)}>{link.label} →</button>
            ))}
          </div>
          {step.knowledge.length > 0 && (
            <p className="muted small logic-ideas">
              Ideas used here:{" "}
              {step.knowledge
                .filter((k) => entries.has(k))
                .map((k) => (
                  <span key={k} className="idea">
                    {entries.get(k)!.title}
                    <Info k={k} />
                  </span>
                ))}
            </p>
          )}
        </Section>
      ))}
    </div>
  );
}
