import { useRef, useState } from "react";
import { api, PredictResponse } from "../api";
import { ConfusionMatrix, ProbBar } from "../components/charts";
import { ClusterBadge, Status } from "../components/Marks";
import { ErrorNote, Plate } from "../components/Plate";
import { pct } from "../theme";

const EXAMPLES = [
  { file: "example_long_format.csv", label: "Try the long-format example" },
  { file: "example_wide_format.csv", label: "Try the one-row-per-trial example" },
];

export default function Predict() {
  const [res, setRes] = useState<PredictResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);
  const [fileName, setFileName] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  async function send(file: File) {
    setBusy(true);
    setErr(null);
    setRes(null);
    setFileName(file.name);
    const fd = new FormData();
    fd.append("file", file);
    try {
      setRes(await api.post<PredictResponse>("/api/predict", fd));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function example(name: string) {
    const blob = await (await fetch(`/api/samples/${name}`)).blob();
    send(new File([blob], name, { type: "text/csv" }));
  }

  return (
    <div className="page">
      <header className="page-head">
        <h1>Predict</h1>
        <p className="lede">
          Upload band powers for one or more trials and get the predicted sound cluster from the model in use. If the file
          has a Clip or cluster column, the predictions are scored too.
        </p>
      </header>

      <div className="grid-wide-narrow">
        <div className="stack">
          <div
            className={`dropzone${over ? " over" : ""}`}
            role="button"
            tabIndex={0}
            onClick={() => input.current?.click()}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files?.[0]; if (f) send(f); }}
          >
            <strong>{busy ? `Scoring ${fileName}…` : "Drop a .csv or .xlsx file here, or choose one"}</strong>
            <span className="small muted">Up to 20 MB. Every trial needs all 14 channels × 5 bands.</span>
            <input ref={input} type="file" accept=".csv,.xlsx,.xls" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) send(f); e.target.value = ""; }} />
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {EXAMPLES.map((x) => (
              <button key={x.file} className="btn secondary small" onClick={() => example(x.file)} disabled={busy}>{x.label}</button>
            ))}
            <a className="btn secondary small" href="/api/predict/template">Download a blank template</a>
          </div>
        </div>
        <Plate title="Accepted layouts">
          <div className="small" style={{ display: "grid", gap: 10, marginTop: 6 }}>
            <p><b>Long</b>, like the Sound_Results sheet: one row per trial and channel with <code>Channel</code>, <code>delta</code>,{" "}
              <code>theta</code>, <code>alpha</code>, <code>beta</code>, <code>gamma</code> and a trial identifier (<code>trial_id</code>,
              or <code>Subject</code> with <code>Epoch</code> or <code>Clip</code>).</p>
            <p><b>One row per trial</b>: 70 columns named <code>AF3_delta</code> … <code>AF4_gamma</code>.</p>
            <p>Optional: <code>TotalPower</code> (otherwise relative power is computed from the sum of the five bands) and{" "}
              <code>Clip</code> or <code>cluster</code> for scoring. Values are band power, not dB.</p>
          </div>
        </Plate>
      </div>

      {err && <div className="section"><ErrorNote error={err} hint="Check the column names against the accepted layouts, or start from the template." /></div>}

      {res && (
        <section className="section" aria-labelledby="results">
          <h2 id="results" style={{ marginBottom: 12 }}>Results for {fileName}</h2>
          <div className="stack">
            <div className="metric-row">
              <div className="metric"><span className="v">{res.n_trials}</span><span className="l">trials ({res.layout} layout)</span></div>
              {res.scored && (
                <div className="metric">
                  <span className="v">{pct(res.scored.accuracy)}</span>
                  <span className="l">
                    correct on {res.scored.n} labelled trials
                    {res.predictions.some((p) => p.training_trial) ? " (in-sample, see note)" : " (chance 25%)"}
                  </span>
                </div>
              )}
              <div className="metric"><span className="v">{pct(res.honest_loso_accuracy)}</span><span className="l">honest accuracy of {res.model_name} on unseen listeners</span></div>
            </div>
            {res.warnings.map((w) => <div key={w} className="note warn">{w}</div>)}
            {res.scored && (
              <Plate title="Confusion matrix" sub="Rows are the true clusters." className="fit">
                <ConfusionMatrix cm={res.scored.confusion_matrix} title="Confusion matrix of the uploaded trials" />
              </Plate>
            )}
            <Plate title="Predictions" sub={`${res.model_name} on ${res.feature_set}. Bars show the model's scores for clusters 1–4; hover for values.`}>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Trial</th><th className="r">Clip</th><th>True</th><th>Predicted</th><th>Scores</th><th>Result</th></tr></thead>
                  <tbody>
                    {res.predictions.map((p) => (
                      <tr key={p.trial_id}>
                        <td className="small"><span className="trial-id" title={p.trial_id}>{p.trial_id}</span></td>
                        <td className="r">{p.clip ?? "–"}</td>
                        <td><ClusterBadge k={p.true} label={p.true ? `C${p.true}` : undefined} /></td>
                        <td><ClusterBadge k={p.pred} label={`C${p.pred}`} /></td>
                        <td><ProbBar proba={p.proba} /></td>
                        <td>{p.correct == null ? <span className="muted small">No label</span> : p.correct ? <Status kind="good">Correct</Status> : <Status kind="bad">Wrong</Status>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Plate>
          </div>
        </section>
      )}
    </div>
  );
}
