// How the model is built: its family, dimensions, techniques, and the papers behind them.

import { api, type ArchitectureReport, type ModelDetail } from "./api";
import { integer } from "./format";
import { useAsync } from "./hooks";
import { Info } from "./Knowledge";
import { Notice, Section, Spinner, Tile } from "./ui";

const BASIS: Record<string, [string, string]> = {
  config: ["From the config", "Read from this model's configuration file."],
  weights: ["Seen in the weights", "Recognised from the names and shapes of this model's own tensors."],
  metadata: ["From the file's metadata", "Read from metadata stored with this model."],
  typical: ["Typical of this design", "Part of the architecture's design. It leaves no trace in the files, so it is assumed, not observed."],
};

function Links({ links }: { links: { label: string; url: string }[] }) {
  return (
    <ul className="links">
      {links.map((link) => (
        <li key={link.url}>
          <a href={link.url} target="_blank" rel="noreferrer">{link.label}</a>
        </li>
      ))}
    </ul>
  );
}

export function Architecture({ model }: { model: ModelDetail }) {
  const report = useAsync<ArchitectureReport>(() => api.architecture(model.id), [model.id]);
  if (report.loading) return <div className="page"><Spinner label="Reading the model's design" /></div>;
  if (report.error || !report.data) return <div className="page"><Notice level="error">{report.error}</Notice></div>;
  const { family, key, classes, dimensions, stack, techniques, card } = report.data;
  const groups = [...new Set(techniques.map((t) => t.group))];
  const hasSources = family || card.papers.length > 0 || card.links.length > 0 || card.facts.length > 0;

  return (
    <div className="page">
      <Section title="How it is built" k="feature.architecture">
        {family ? (
          <>
            <h3 className="family">
              {family.title}
              <Info k={family.id} />
              {classes.length > 0 && <span className="muted"> · {classes.join(", ")}</span>}
            </h3>
            <p>{family.what}</p>
            <p>{family.meaning}</p>
          </>
        ) : (
          <p className="muted">
            {key
              ? `ModelDive has no written description of the "${key}" architecture yet. The techniques below were still recognised from the files.`
              : "Nothing in these files names the architecture. The techniques below were recognised from tensor names and shapes alone."}
          </p>
        )}
        {dimensions.length > 0 && (
          <div className="tiles">
            {dimensions.map((d) => (
              <Tile key={d.label} label={d.label} value={integer(d.value)} />
            ))}
          </div>
        )}
        {stack.length > 0 && (
          <ol className="stack" aria-label="The model from input to output">
            {stack.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
        )}
      </Section>

      <Section title={`Techniques (${techniques.length})`}>
        {techniques.length === 0 && <p className="muted">No known techniques could be recognised in these files.</p>}
        {groups.map((group) => (
          <div key={group} className="technique-group">
            <h3>{group}</h3>
            {techniques.filter((t) => t.group === group).map((t) => (
              <article key={t.id} className="technique">
                <header>
                  <strong>{t.title}</strong>
                  <Info k={t.id} />
                  <span className={`basis basis-${t.basis}`} title={BASIS[t.basis]?.[1]}>{BASIS[t.basis]?.[0] ?? t.basis}</span>
                </header>
                <p>{t.what}</p>
                <p className="muted small">In this model: {t.evidence}.</p>
                <Links links={t.links} />
              </article>
            ))}
          </div>
        ))}
      </Section>

      <Section title="Papers and documentation">
        {!hasSources && <p className="muted">These files carry no model card, and the architecture is not one ModelDive has sources for.</p>}
        {family && (
          <>
            <h3>The {family.title} architecture</h3>
            <Links links={family.links} />
          </>
        )}
        {(card.papers.length > 0 || card.links.length > 0) && (
          <>
            <h3>This model</h3>
            <Links links={[...card.papers, ...card.links]} />
          </>
        )}
        {card.facts.length > 0 && (
          <dl className="kv">
            {card.facts.map((fact) => (
              <div key={fact.label}>
                <dt>{fact.label}</dt>
                <dd>{fact.value}</dd>
              </div>
            ))}
          </dl>
        )}
        <p className="muted small">
          Each technique above links the paper that introduced it. Nothing is looked up online: papers come from
          ModelDive's built-in library{card.has_card ? " and this model's own card" : ""}.
        </p>
      </Section>
    </div>
  );
}
