import React, { lazy, Suspense, useCallback, useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
const EvidenceGraph = lazy(() =>
  import("./Graph").then((module) => ({ default: module.EvidenceGraph })),
);
import type { Investigation } from "./types";
import "./style.css";

function MedicationInput({id, value, onChange}: {id:string; value:string; onChange:(value:string)=>void}) {
  const [names, setNames] = useState<string[]>([]);
  const [status, setStatus] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    setNames([]); setStatus("");
    if (value.trim().length < 2) return;
    const timer = window.setTimeout(async () => {
      try {
        const response = await fetch(`/drugs/search?q=${encodeURIComponent(value.trim())}`, {signal:controller.signal});
        if (!response.ok) throw new Error();
        const data = await response.json();
        if (controller.signal.aborted) return;
        const matches = [...new Set<string>((data.drugs || []).map((d:{name:string})=>d.name))].slice(0,12);
        setNames(matches); setStatus(matches.length ? "" : "No matching names. You can still enter an ingredient.");
      } catch {
        if (!controller.signal.aborted) setStatus("Suggestions unavailable. Enter an ingredient name to continue.");
      }
    }, 250);
    return () => {window.clearTimeout(timer); controller.abort();};
  }, [value]);
  return <><input id={id} required minLength={2} maxLength={120} value={value}
    onChange={e=>onChange(e.target.value)} placeholder="Enter a drug or ingredient"
    autoComplete="off" list={`${id}-names`} aria-describedby={`${id}-status`} />
    <datalist id={`${id}-names`}>{names.map(name=><option key={name} value={name}/>)}</datalist>
    <small id={`${id}-status`} role="status">{status}</small></>;
}

function App() {
  const [a, setA] = useState(""),
    [b, setB] = useState("");
  const [run, setRun] = useState<Investigation | null>(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const select = useCallback((ids: string[]) => {
    setSelected(ids);
    document
      .getElementById("source-evidence")
      ?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);
  async function investigate(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setRun(null);
    setSelected([]);
    try {
      const response = await fetch("/api/v1/investigations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ drug_a: a, drug_b: b }),
      });
      const data = await response.json();
      if (!response.ok) {
        const detail = data.detail;
        throw new Error(
          typeof detail === "string"
            ? detail
            : detail?.message || "Check both drug names and try again.",
        );
      }
      setRun(data);
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "The request could not be completed.",
      );
    } finally {
      setBusy(false);
    }
  }
  function exportRun() {
    if (!run) return;
    const blob = new Blob([JSON.stringify(run, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `investigation-${run.id}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }
  const evidence =
    run?.evidence.filter((e) => !selected.length || selected.includes(e.id)) ||
    [];
  return (
    <>
      <header>
        <a href="/workbench" className="brand">
          <span className="brand-mark">B</span>
          <span>
            BIOMEDICAL<span className="brand-sub">RESEARCH WORKBENCH</span>
          </span>
        </a>
        <nav aria-label="Main navigation">
          <a href="/#index-mode">BioKG graph explorer</a>{" · "}<a href="/">Medication list</a>{" · "}
          <a href="https://github.com/techthumb1/KGNN-Drug-Drug-Interaction-DDI-Prediction">
            Project & research ↗
          </a>
        </nav>
      </header>
      <main>
        <section className="intro">
          <h1>
            Follow the evidence
            <br />
            between two drugs.
          </h1>
          <p>
            Bring molecular structures, recorded targets and drug-label passages
            into one view, with each connection linked to its source.
          </p>
        </section>
        <p className="demo-notice">
          Public research demo: enter medication names only. Saved investigations
          are accessible to anyone with their record ID and are retained for 30
          days on this hosted demo. Download results you want to keep.
        </p>
        <form onSubmit={investigate} className="search-panel">
          <div>
            <label htmlFor="drug-a">First medication</label>
            <MedicationInput id="drug-a" value={a} onChange={setA} />
          </div>
          <span className="pair-sign" aria-hidden="true">
            +
          </span>
          <div>
            <label htmlFor="drug-b">Second medication</label>
            <MedicationInput id="drug-b" value={b} onChange={setB} />
          </div>
          <button disabled={busy} type="submit">
            {busy ? "Retrieving evidence…" : "Investigate pair →"}
          </button>
          <div className="example">
            Example:{" "}
            <button
              type="button"
              onClick={() => {
                setA("simvastatin");
                setB("clarithromycin");
              }}
            >
              simvastatin + clarithromycin
            </button>
            <span>
              Ingredient-level research; not a clinical decision tool.
            </span>
          </div>
        </form>
        {busy && (
          <div className="loading" role="status">
            <span className="pulse" />
            Checking identifiers and retrieving public source records. A first
            lookup may take a minute.
          </div>
        )}
        {error && (
          <div className="error" role="alert">
            {error}
          </div>
        )}
        {!run && !busy && (
          <section className="search-context">
            <h2>Inside an investigation</h2>
            <p>
              The simvastatin + clarithromycin example opens a graph of retrieved
              label passages and recorded targets alongside the drugs’ molecular
              structures. Selecting a connection takes you to its supporting
              record, where you can inspect the source and retrieval details.
            </p>
            <p>
              You can download the investigation as JSON to keep the records
              behind the view.
            </p>
          </section>
        )}
        {run && (
          <>
            <section className="run-heading">
              <div>
                <span className="eyebrow">INVESTIGATION</span>
                <h2>{run.drugs.map((d) => d.name).join(" + ")}</h2>
                <p>
                  {new Date(run.created_at).toLocaleString()} ·{" "}
                  {run.status === "partial"
                    ? "Partial source coverage"
                    : "Selected source requests complete"}
                </p>
              </div>
              <button className="secondary" onClick={exportRun}>
                Export evidence JSON ↓
              </button>
            </section>
            <div className="molecules">
              {run.drugs.map((d) => (
                <article className="molecule card" key={d.rxcui}>
                  <div>
                    <span className="eyebrow">NORMALIZED INGREDIENT</span>
                    <h3>{d.name}</h3>
                    <p>
                      RxNorm {d.rxcui}
                      {d.compound ? ` · PubChem CID ${d.compound.cid}` : ""}
                    </p>
                    {d.query.toLowerCase() !== d.name.toLowerCase() && (
                      <p>
                        Entered as {d.query}; resolved through{" "}
                        {d.normalized_from}.
                      </p>
                    )}
                    {d.compound ? (
                      <>
                        <p className="formula">
                          {d.compound.formula}{" "}
                          <span>{d.compound.molecular_weight} g/mol</span>
                        </p>
                        <a
                          href={`https://pubchem.ncbi.nlm.nih.gov/compound/${d.compound.cid}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          View compound ↗
                        </a>
                      </>
                    ) : (
                      <p>Compound structure unavailable for this run.</p>
                    )}
                  </div>
                  {d.compound && (
                    <img
                      src={`/api/v1/compounds/${d.compound.cid}/image`}
                      alt={`2D molecular structure of ${d.name}`}
                      loading="lazy"
                    />
                  )}
                </article>
              ))}
            </div>
            <section className="summary card">
              <span className="eyebrow">RETRIEVAL SUMMARY</span>
              {run.statements.map((s, i) => (
                <p key={i}>
                  {s.text}
                  {s.evidence_ids.length > 0 && (
                    <>
                      {" "}
                      <button
                        className="text-button"
                        onClick={() => select(s.evidence_ids)}
                      >
                        View passages ↗
                      </button>
                    </>
                  )}
                </p>
              ))}
              <p className="muted">{run.scope}</p>
            </section>
            <section className="graph-panel card">
              <div className="section-head">
                <div>
                  <span className="eyebrow">RECORDED CONTEXT</span>
                  <h2>Evidence connections</h2>
                </div>
                <span className="legend">
                  ● Ingredient <span>◆ Target</span> ○ Source passage
                </span>
              </div>
              <Suspense fallback={<div className="graph">Loading graph…</div>}>
                <EvidenceGraph run={run} onSelect={select} />
              </Suspense>
              <p className="muted">
                Passages are grouped by label document. Select a connection to
                read its evidence. Label mentions show where an ingredient
                appears; they do not establish a biological mechanism.
              </p>
              <details>
                <summary>
                  Accessible relationship list ({run.edges.length})
                </summary>
                <ul className="relations">
                  {run.edges.map((e) => (
                    <li key={e.id}>
                      <button onClick={() => select(e.evidence_ids)}>
                        {run.nodes.find((n) => n.id === e.source)?.label} →{" "}
                        {e.label} →{" "}
                        {run.nodes.find((n) => n.id === e.target)?.label}
                      </button>
                    </li>
                  ))}
                </ul>
              </details>
            </section>
            <section id="source-evidence">
              <div className="section-head">
                <div>
                  <span className="eyebrow">SOURCE RECORDS</span>
                  <h2>
                    Read the evidence{" "}
                    <span className="count">{evidence.length}</span>
                  </h2>
                </div>
                {selected.length > 0 && (
                  <button className="secondary" onClick={() => setSelected([])}>
                    Show all evidence
                  </button>
                )}
              </div>
              {evidence.length === 0 && (
                <p className="card">
                  No matching evidence in this view. Consult the coverage table
                  below.
                </p>
              )}
              <div className="evidence-grid">
                {evidence.map((e) => (
                  <article className="evidence card" key={e.id}>
                    <div className="source-tag">
                      {e.source.source}
                      {e.source.version
                        ? ` · Label version ${e.source.version}`
                        : ""}
                    </div>
                    <h3>{e.section}</h3>
                    <p className="record-title">{e.title}</p>
                    <div className="passage">{e.text}</div>
                    <a href={e.source.url} target="_blank" rel="noreferrer">
                      Open source record ↗
                    </a>
                    <details>
                      <summary>Provenance & retrieval</summary>
                      <p>
                        Retrieved{" "}
                        {new Date(e.source.retrieved_at).toLocaleString()}
                      </p>
                      <p>
                        The source link may show a newer record. This
                        investigation preserves the retrieved passage and
                        content hash.
                      </p>
                      <code>SHA-256 {e.source.sha256}</code>
                      <a href={`/api/v1/sources/${e.source.id}`} download>
                        Download retrieved source
                      </a>
                    </details>
                  </article>
                ))}
              </div>
            </section>
            <section className="coverage card">
              <span className="eyebrow">SEARCH SCOPE</span>
              <h2>Source coverage</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Ingredient / source</th>
                      <th>Status</th>
                      <th>Scope</th>
                    </tr>
                  </thead>
                  <tbody>
                    {run.coverage.map((c, i) => (
                      <tr key={i}>
                        <td>
                          <strong>{c.drug}</strong>
                          <br />
                          {c.source}
                        </td>
                        <td>
                          <span className={`status ${c.status}`}>
                            {c.status.replace("_", " ")}
                          </span>
                        </td>
                        <td>{c.detail}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
            <section className="research-note">
              <span className="eyebrow">MODEL RESEARCH</span>
              <h2>Molecules and graph structure</h2>
              <p>
                CSK-inspired multimodal modeling and Flock are research
                candidates under evaluation. {run.prediction_status} The
                original BioKG application retains its separately evaluated
                R-GCN model.
              </p>
            </section>
          </>
        )}
      </main>
      <footer>
        <span>Biomedical Research Workbench</span>
        <span>Public source evidence · Reproducible investigations</span>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
