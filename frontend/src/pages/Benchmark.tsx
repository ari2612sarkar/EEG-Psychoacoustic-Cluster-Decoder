import { useMemo, useState } from "react";
import { DotPlot, Heatmap, HBars, Histogram } from "../components/charts";
import { Status } from "../components/Marks";
import { ErrorNote, Loading, Plate } from "../components/Plate";
import { useApi } from "../hooks";
import { div, pct, SCHEME_COLOR, SCHEME_LABEL, SCHEME_SHAPE, SCHEME_SHORT } from "../theme";

export interface BenchModel {
  feature_set: string; scheme: string; model_key: string; model: string; family: string;
  accuracy: number; macro_f1: number; balanced_assignment: number; seconds: number;
}
export interface Benchmark {
  generated_at: string; quick: boolean; n_trials: number; chance: number; threshold_p05: number;
  threshold_bonferroni: number; n_model_set_combinations: number; runtime_seconds: number;
  feature_sets: Record<string, { label: string; description: string }>;
  ablation: { feature_set: string; normalisation: string; scheme: string; model: string; accuracy: number }[];
  models: BenchModel[];
  svm_sensitivity: { scheme: string; C: number; gamma: string; accuracy: number }[];
  nested_selection: { pipeline: string; scheme: string; accuracy: number; macro_f1: number; balanced_assignment: number | null; blocks_chosen: Record<string, number> }[];
  permutation: { name: string; observed: number; p: number; n_perm: number; null_mean: number; null_p95: number; null_max: number; hist: { counts: number[]; edges: number[] } }[];
  pitfalls: { name: string; kind: string; accuracy: number }[];
  ratings_models: { inputs: string; model: string; accuracy: number; balanced_assignment: number }[];
}

const KIND_COLOR: Record<string, string> = { correct: "#0ca30c", leaky: "#d03b3b", biased: "#fab219", optimistic: "#fab219" };
const KIND_LABEL: Record<string, string> = { correct: "Leak-free", leaky: "Leaks test information", biased: "Biased evaluation", optimistic: "Selection bias" };

export default function BenchmarkPage() {
  const { data: b, error, loading } = useApi<Benchmark>("/api/benchmark");
  const [fs, setFs] = useState<"A" | "B">("B");

  const view = useMemo(() => {
    if (!b) return null;
    const rows = b.models.filter((m) => m.feature_set === fs);
    const schemes = [...new Set(rows.map((r) => r.scheme))];
    const names = [...new Set(rows.map((r) => r.model))];
    const get = (n: string, s: string) => rows.find((r) => r.model === n && r.scheme === s);
    const order = names.sort((a, c) => (get(c, "loso")?.accuracy ?? 0) - (get(a, "loso")?.accuracy ?? 0));
    return { rows, schemes, order, get };
  }, [b, fs]);

  if (error) return <ErrorNote error={error} hint="Generate it with `python -m scripts.benchmark` in the backend folder." />;
  if (loading || !b || !view) return <Loading />;

  const ablRows = [...new Set(b.ablation.map((a) => `${a.feature_set} | ${a.normalisation}`))];
  const ablCols = ["loso", "lco"].flatMap((s) => ["LR", "SVM-RBF", "RF"].map((m) => ({ s, m })));
  const ablVal = (r: string, s: string, m: string) => b.ablation.find((a) => `${a.feature_set} | ${a.normalisation}` === r && a.scheme === s && a.model === m)?.accuracy ?? null;
  const Cs = [...new Set(b.svm_sensitivity.map((r) => r.C))];
  const sensLoso = b.svm_sensitivity.filter((r) => r.scheme === "loso").map((r) => r.accuracy).sort((x, y) => y - x);
  const sensPeak = { max: sensLoso[0], lo: sensLoso[sensLoso.length - 1] };
  const sensTopC = b.svm_sensitivity.filter((r) => r.scheme === "loso").sort((x, y) => y.accuracy - x.accuracy)[0]?.C;
  const ceiling = Math.max(...b.models.map((m) => m.accuracy));
  const gammas = [...new Set(b.svm_sensitivity.map((r) => r.gamma))];

  return (
    <div className="page">
      <header className="page-head">
        <h1>Model benchmark</h1>
        <p className="lede">
          Every model family, tuned inside the training folds and scored on {b.n_trials} out-of-fold predictions.
          Chance is 25%. A single model chosen in advance needs {pct(b.threshold_p05, 0)} to beat chance (p &lt; .05);
          after correcting for all {b.n_model_set_combinations} model and feature-set combinations it needs {pct(b.threshold_bonferroni)}.
        </p>
        {b.quick && <div className="note warn">This is a quick benchmark run with fewer models. Run the full version for final numbers.</div>}
      </header>

      <section aria-labelledby="zoo">
        <h2 id="zoo" style={{ marginBottom: 12 }}>All models on one feature set</h2>
        <div className="toolbar">
          <div className="seg" role="group" aria-label="Feature set">
            {(["B", "A"] as const).map((k) => (
              <button key={k} aria-pressed={fs === k} onClick={() => setFs(k)}>{b.feature_sets[k].label}</button>
            ))}
          </div>
          <span className="small muted">{b.feature_sets[fs].description}</span>
        </div>
        <div className="stack">
          <Plate title="Accuracy by evaluation scheme" sub="Grey band: not significantly better than chance for a single pre-chosen model.">
            <div className="legend" style={{ marginBottom: 6 }}>
              {view.schemes.map((s) => (
                <span key={s}>
                  <svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="5" fill={SCHEME_COLOR[s]} /></svg>
                  {SCHEME_LABEL[s]}
                </span>
              ))}
            </div>
            <DotPlot
              title="Accuracy of every model"
              rows={view.order}
              domain={[0.15, 0.4]}
              band={[0.15, b.threshold_p05]}
              refs={[{ x: 0.25, label: "chance" }]}
              xLabel="accuracy on held-out trials"
              series={view.schemes.map((s) => ({
                key: s, label: SCHEME_SHORT[s], color: SCHEME_COLOR[s], shape: SCHEME_SHAPE[s],
                values: Object.fromEntries(view.order.map((n) => [n, view.get(n, s)?.accuracy ?? null])),
              }))}
            />
          </Plate>
          <Plate title="Scores" sub="Sorted by accuracy on unseen listeners.">
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    {view.schemes.map((s) => <th key={s} className="r">{s === "loso" ? "New listener" : s === "lco" ? "New sounds" : "Seen"}</th>)}
                    <th className="r">F1</th>
                  </tr>
                </thead>
                <tbody>
                  {view.order.map((n) => (
                    <tr key={n}>
                      <td>{n}</td>
                      {view.schemes.map((s) => <td key={s} className="r">{pct(view.get(n, s)?.accuracy)}</td>)}
                      <td className="r">{pct(view.get(n, "loso")?.macro_f1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Plate>
        </div>
      </section>

      <section className="section" aria-labelledby="ablation">
        <h2 id="ablation">Which representation of the EEG works</h2>
        <p className="section-note">
          Three fast models with fixed settings on nine feature sets, with and without per-subject z-scoring. Relative
          band power without normalisation is the only configuration above the threshold for both new listeners and new
          sounds. Picking it from this table is itself a choice made on the data, so the next sections re-check it.
        </p>
        <Plate title="Accuracy (%) per feature set" sub="Blue above chance, red below.">
          <div className="table-wrap">
            <Heatmap
              title="Ablation accuracy"
              rows={ablRows}
              cols={ablCols.map((c) => `${c.m} ${c.s === "loso" ? "(listener)" : "(sounds)"}`)}
              values={ablRows.map((r) => ablCols.map((c) => ablVal(r, c.s, c.m)))}
              color={(v) => div((0.25 - v) / 0.1)}
              format={(v) => (v * 100).toFixed(1)}
              cell={[92, 26]}
              rowLabelWidth={300}
              tip={(i, j, v) => <><b>{ablRows[i]}</b><br />{ablCols[j].m}, {SCHEME_SHORT[ablCols[j].s]}: {pct(v)}</>}
              maxWidth={900}
            />
          </div>
        </Plate>
      </section>

      <section className="section" aria-labelledby="fragile">
        <h2 id="fragile">How fragile is the best configuration</h2>
        <p className="section-note">
          RBF-SVM on relative band power across its two settings. For new listeners accuracy ranges from{" "}
          {pct(sensPeak.lo)} to {pct(sensPeak.max)} depending on C and gamma; the top score comes from C = {sensTopC}. That
          spread is why the honest estimate below tunes both inside each fold.
        </p>
        <div className="grid-2">
          {["loso", "lco"].map((s) => (
            <Plate key={s} title={SCHEME_SHORT[s]}>
              <Heatmap
                title={`SVM sensitivity, ${SCHEME_SHORT[s]}`}
                rows={Cs.map((c) => `C = ${c}`)}
                cols={gammas.map((g) => (g === "scale" ? "γ scale" : `γ ${g}`))}
                values={Cs.map((c) => gammas.map((g) => b.svm_sensitivity.find((r) => r.scheme === s && r.C === c && r.gamma === g)?.accuracy ?? null))}
                color={(v) => div((0.25 - v) / 0.1)}
                format={(v) => (v * 100).toFixed(1)}
                cell={[76, 28]}
                rowLabelWidth={64}
                maxWidth={420}
              />
            </Plate>
          ))}
        </div>
      </section>

      <section className="section" aria-labelledby="nested">
        <h2 id="nested">Honest estimate when everything is chosen inside the folds</h2>
        <p className="section-note">
          Here the pipeline itself picks the feature set (12 candidate blocks), the normalisation and the settings using
          only the training listeners. This is the number to quote if nothing was decided in advance.
        </p>
        <Plate>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Pipeline</th><th>Evaluation</th><th className="r">Accuracy</th><th className="r">F1</th><th>Feature blocks chosen in the outer folds</th></tr>
              </thead>
              <tbody>
                {b.nested_selection.map((r) => (
                  <tr key={r.pipeline + r.scheme}>
                    <td>{r.pipeline}</td>
                    <td>{SCHEME_SHORT[r.scheme]}</td>
                    <td className="r">{pct(r.accuracy)}</td>
                    <td className="r">{pct(r.macro_f1)}</td>
                    <td className="small">{Object.entries(r.blocks_chosen).map(([k, v]) => `${k} (${v})`).join(", ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Plate>
      </section>

      <section className="section" aria-labelledby="perm">
        <h2 id="perm">Is it better than chance</h2>
        <p className="section-note">
          Labels are shuffled within each listener (keeping five clips per cluster), the whole leave-one-subject-out
          evaluation is repeated, and the real accuracy is compared with that null distribution.
        </p>
        <div className="grid-3">
          {b.permutation.map((p) => (
            <Plate key={p.name} title={p.name} caption={<>p = {p.p.toFixed(3)} from {p.n_perm} shuffles; 95% of shuffles stay below {pct(p.null_p95)}.</>}>
              <Histogram
                title={`Permutation null, ${p.name}`}
                counts={p.hist.counts}
                edges={p.hist.edges}
                xLabel="accuracy with shuffled labels"
                markers={[{ x: p.observed, label: `real ${pct(p.observed)}` }]}
                format={(v) => `${Math.round(v * 100)}%`}
              />
            </Plate>
          ))}
        </div>
      </section>

      <section className="section" aria-labelledby="pitfalls">
        <h2 id="pitfalls">How inflated numbers happen</h2>
        <p className="section-note">
          Common shortcuts and what they do to the score on this exact data. The best leak-free model reaches{" "}
          {pct(ceiling)}, so anything far above that from this file should be treated as leakage until proven otherwise.
        </p>
        <Plate>
          <div className="legend" style={{ marginBottom: 8 }}>
            <Status kind="good">Leak-free</Status>
            <Status kind="bad">Leaks test information</Status>
            <Status kind="warn">Biased or selected after the fact</Status>
          </div>
          <HBars
            title="Accuracy under correct and incorrect evaluation"
            data={b.pitfalls.map((p) => ({ label: p.name, value: p.accuracy, color: KIND_COLOR[p.kind] ?? "#6b7781",
              tip: <><b>{p.name}</b><br />{KIND_LABEL[p.kind] ?? p.kind}: {pct(p.accuracy)}</> }))}
            domain={[0, 0.4]}
            refLine={{ x: 0.25, label: "chance" }}
            labelWidth={400}
          />
        </Plate>
      </section>

      <section className="section" aria-labelledby="ratings">
        <h2 id="ratings">Reference point: the listeners' own ratings</h2>
        <p className="section-note">Outside the problem statement (which asks for EEG only), but it shows how separable the clusters are perceptually.</p>
        <Plate>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Inputs</th><th>Model</th><th className="r">New listener</th><th className="r">With 5-per-cluster assignment</th></tr></thead>
              <tbody>
                {b.ratings_models.map((r) => (
                  <tr key={r.inputs + r.model}>
                    <td>{r.inputs}</td><td>{r.model}</td><td className="r">{pct(r.accuracy)}</td><td className="r">{pct(r.balanced_assignment)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Plate>
        <p className="small muted" style={{ marginTop: 12 }}>
          Benchmark generated {new Date(b.generated_at).toLocaleString()} in {Math.round(b.runtime_seconds / 60)} min.
        </p>
      </section>
    </div>
  );
}
