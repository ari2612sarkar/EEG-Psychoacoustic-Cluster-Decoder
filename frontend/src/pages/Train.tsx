import { useEffect, useMemo, useRef, useState } from "react";
import { api, Job, ModelCard, ModelOption } from "../api";
import { useModels } from "../App";
import { Bars, ConfusionMatrix } from "../components/charts";
import { Status } from "../components/Marks";
import { ErrorNote, Loading, Plate } from "../components/Plate";
import { useApi } from "../hooks";
import { pct, SCHEME_SHORT } from "../theme";

type Options = { models: ModelOption[]; feature_sets: { key: string; label: string; description: string }[]; schemes: { key: string; label: string; folds: number }[] };

function ResultView({ card }: { card: ModelCard }) {
  const loso = card.evaluation.loso;
  return (
    <div className="stack">
      <div className="metric-row">
        {Object.entries(card.evaluation).map(([s, m]) => (
          <div className="metric" key={s}>
            <span className="v">{pct(m.accuracy)}</span>
            <span className="l">{SCHEME_SHORT[s]}</span>
          </div>
        ))}
        {loso && (
          <div className="metric">
            <span className="v">{loso.binomial_p < 0.001 ? "<0.001" : loso.binomial_p.toFixed(3)}</span>
            <span className="l">p vs chance (binomial, new listeners)</span>
          </div>
        )}
      </div>
      {loso && (
        <div className="stack">
          <div>
            <div className="plate-title">Confusion matrix, new listeners</div>
            <ConfusionMatrix cm={loso.confusion_matrix} title="Confusion matrix" />
          </div>
          <div>
            <div className="plate-title">Accuracy per held-out listener</div>
            <Bars title="Accuracy per listener" data={Object.entries(loso.per_subject_accuracy).map(([s, a]) => ({ label: `S${s.padStart(2, "0")}`, value: a, color: "#6da7ec" }))}
              domain={[0, 1]} refLine={{ y: 0.25, label: "chance" }} format={(v) => `${Math.round(v * 100)}%`} barMax={22} />
          </div>
        </div>
      )}
      <p className="small muted">Final settings chosen on all trials: {JSON.stringify(card.final_params)}. Trained in {card.train_seconds} s.</p>
    </div>
  );
}

export default function Train() {
  const opts = useApi<Options>("/api/models/options");
  const { models, reloadModels } = useModels();
  const [modelKey, setModelKey] = useState("svm_rbf");
  const [featureSet, setFeatureSet] = useState("relative");
  const [schemes, setSchemes] = useState<string[]>(["loso", "lco"]);
  const [activate, setActivate] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  useEffect(() => () => { if (timer.current) window.clearInterval(timer.current); }, []);

  const selected = useMemo(() => opts.data?.models.find((m) => m.key === modelKey), [opts.data, modelKey]);
  const running = job?.status === "queued" || job?.status === "running";

  async function start() {
    setErr(null);
    try {
      const j = await api.post<Job>("/api/train", { model_key: modelKey, feature_set: featureSet, schemes, activate });
      setJob(j);
      if (timer.current) window.clearInterval(timer.current);
      timer.current = window.setInterval(async () => {
        const cur = await api.get<Job>(`/api/jobs/${j.id}`);
        setJob(cur);
        if (cur.status === "done" || cur.status === "failed") {
          if (timer.current) window.clearInterval(timer.current);
          reloadModels();
        }
      }, 800);
    } catch (e) {
      setErr((e as Error).message);
    }
  }

  async function makeActive(id: string) {
    await api.post(`/api/models/${id}/activate`);
    reloadModels();
  }
  async function remove(id: string) {
    try {
      await api.del(`/api/models/${id}`);
      reloadModels();
    } catch (e) {
      setErr((e as Error).message);
    }
  }

  if (opts.error) return <ErrorNote error={opts.error} />;
  if (!opts.data) return <Loading />;
  const families = [...new Set(opts.data.models.map((m) => m.family))];

  return (
    <div className="page">
      <header className="page-head">
        <h1>Train a model</h1>
        <p className="lede">
          Training runs the same nested cross-validation as the benchmark, so the scores are honest, then fits the final
          model on all 260 trials. Use it for predictions when you are happy with it.
        </p>
      </header>

      <div className="grid-2">
        <Plate title="Settings">
          <div className="stack" style={{ marginTop: 10 }}>
            <label className="field">
              <span>Model</span>
              <select value={modelKey} onChange={(e) => setModelKey(e.target.value)}>
                {families.map((f) => (
                  <optgroup key={f} label={f}>
                    {opts.data!.models.filter((m) => m.family === f).map((m) => (
                      <option key={m.key} value={m.key} disabled={!m.available}>{m.name}{m.available ? "" : " (library not installed)"}</option>
                    ))}
                  </optgroup>
                ))}
              </select>
              {selected && <small>{selected.description}{Object.keys(selected.grid).length > 0 && <> Tuned: {Object.entries(selected.grid).map(([k, v]) => `${k.replace(/^(clf|est|pca|sel)__/, "")} ∈ {${v.join(", ")}}`).join("; ")}.</>}</small>}
            </label>
            <fieldset className="field" style={{ border: 0, padding: 0, margin: 0 }}>
              <span>Features</span>
              {opts.data.feature_sets.map((f) => (
                <label key={f.key} style={{ display: "grid", gridTemplateColumns: "20px 1fr", gap: 6, alignItems: "start" }}>
                  <input type="radio" name="fs" checked={featureSet === f.key} onChange={() => setFeatureSet(f.key)} style={{ marginTop: 5 }} />
                  <span><b style={{ fontWeight: 600 }}>{f.label}</b><br /><small>{f.description}</small></span>
                </label>
              ))}
            </fieldset>
            <fieldset className="field" style={{ border: 0, padding: 0, margin: 0 }}>
              <span>Evaluate on</span>
              <div className="checks">
                {opts.data.schemes.map((s) => (
                  <label key={s.key}>
                    <input type="checkbox" checked={schemes.includes(s.key)}
                      onChange={(e) => setSchemes((cur) => (e.target.checked ? [...cur, s.key] : cur.filter((x) => x !== s.key)))} />
                    {s.label} ({s.folds} folds)
                  </label>
                ))}
              </div>
            </fieldset>
            <div className="checks"><label><input type="checkbox" checked={activate} onChange={(e) => setActivate(e.target.checked)} /> Use for predictions when finished</label></div>
            <div>
              <button className="btn" onClick={start} disabled={running || schemes.length === 0 || !selected?.available}>
                {running ? "Training…" : "Start training"}
              </button>
            </div>
            {err && <ErrorNote error={err} />}
          </div>
        </Plate>

        <Plate title="Progress">
          {!job ? (
            <p className="muted" style={{ marginTop: 10 }}>
              Start a run to see its progress here. Fast models (SVM, logistic regression, LDA) finish in seconds; random
              forests, boosting and the ensemble take a few minutes.
            </p>
          ) : (
            <div className="stack" style={{ marginTop: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
                {job.status === "done" ? <Status kind="good">Finished</Status> : job.status === "failed" ? <Status kind="bad">Failed</Status> : <Status kind="info">{job.status === "queued" ? "Waiting" : "Running"}</Status>}
                <span className="small num">{Math.round(job.progress * 100)}%</span>
              </div>
              <div className="progress" role="progressbar" aria-valuenow={Math.round(job.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
                <div style={{ width: `${job.progress * 100}%` }} />
              </div>
              <p className="small">{job.message}</p>
              {job.error && <ErrorNote error={job.error} />}
              {job.result && (
                <>
                  <ResultView card={job.result} />
                  {models?.active !== job.result.model_id && (
                    <div><button className="btn" onClick={() => makeActive(job.result!.model_id)}>Use this model for predictions</button></div>
                  )}
                </>
              )}
              <details>
                <summary className="small">Log</summary>
                <pre className="log">{job.log.join("\n")}</pre>
              </details>
            </div>
          )}
        </Plate>
      </div>

      <section className="section" aria-labelledby="trained">
        <h2 id="trained">Trained models</h2>
        <p className="section-note">Scores are out-of-fold: every trial was predicted by a model that never saw its listener (or its clip).</p>
        <Plate>
          {!models ? <Loading /> : models.models.length === 0 ? <div className="empty">No models yet. Start a training run above.</div> : (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Model</th><th>Features</th><th className="r">New listener</th><th className="r">New sounds</th><th>Trained</th><th>Status</th><th /></tr></thead>
                <tbody>
                  {models.models.map((m) => (
                    <tr key={m.model_id} className={m.active ? "selected" : ""}>
                      <td>{m.model_name}</td>
                      <td>{m.feature_set_label}</td>
                      <td className="r">{pct(m.evaluation.loso?.accuracy)}</td>
                      <td className="r">{pct(m.evaluation.lco?.accuracy)}</td>
                      <td className="small">{new Date(m.created_at).toLocaleString()}</td>
                      <td>{m.active ? <Status kind="good">Used for predictions</Status> : <span className="muted small">Stored</span>}</td>
                      <td style={{ whiteSpace: "nowrap", textAlign: "right" }}>
                        {!m.active && (
                          <>
                            <button className="btn small secondary" onClick={() => makeActive(m.model_id)}>Use for predictions</button>{" "}
                            <button className="btn small secondary" onClick={() => remove(m.model_id)} aria-label={`Delete ${m.model_name}`}>Delete</button>
                          </>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Plate>
      </section>
    </div>
  );
}
