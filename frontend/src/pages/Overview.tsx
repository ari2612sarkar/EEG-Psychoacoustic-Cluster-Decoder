import { useState } from "react";
import { Link } from "react-router-dom";
import { Overview as OverviewT } from "../api";
import { ScalpMap } from "../components/charts";
import { ClusterGlyph } from "../components/Marks";
import { ErrorNote, Loading } from "../components/Plate";
import { useApi } from "../hooks";
import { div, fmt, pct } from "../theme";
import type { Benchmark } from "./Benchmark";

type FriedmanMap = { map: { channels: string[]; bands: string[]; neglog10_p: number[][]; cluster_means: Record<string, number[][]> } };

export function bestModel(b: Benchmark | null, fs: string, scheme = "loso") {
  if (!b) return null;
  return [...b.models].filter((m) => m.feature_set === fs && m.scheme === scheme).sort((a, c) => c.accuracy - a.accuracy)[0] ?? null;
}

export default function Overview() {
  const ov = useApi<OverviewT>("/api/overview");
  const fr = useApi<FriedmanMap>("/api/eda/friedman");
  const bench = useApi<Benchmark>("/api/benchmark");
  const [k, setK] = useState(3);
  const [band, setBand] = useState(3);

  if (ov.error) return <ErrorNote error={ov.error} hint="Is the backend running on port 8000?" />;
  if (!ov.data) return <Loading />;
  const o = ov.data;
  const h = o.headline;
  const b = bench.data;
  const bestB = bestModel(b, "B");
  const svm = b?.models.find((m) => m.feature_set === "B" && m.scheme === "loso" && m.model_key === "svm_rbf");
  const bestA = bestModel(b, "A");
  const perm = b?.permutation?.[0];
  const ratingOnly = b?.ratings_models?.filter((r) => r.inputs.startsWith("rating")).map((r) => r.accuracy) ?? [];
  const top = bestB?.accuracy ?? h.active_model?.loso?.accuracy;
  const nFamilies = new Set(b?.models.filter((m) => m.feature_set === "A" && m.model_key !== "ensemble").map((m) => m.model_key)).size;

  const map = fr.data?.map;
  const values: Record<string, number | null> = {};
  if (map) map.channels.forEach((ch, i) => (values[ch] = map.cluster_means[String(k)][i][band]));
  const pOf = (ch: string) => (map ? 10 ** -map.neglog10_p[map.channels.indexOf(ch)][band] : null);

  return (
    <div className="page">
      <section className="hero" aria-labelledby="question">
        <div className="hero-copy">
          <h1 id="question" className="hero-question">Which kind of street sound is this listener hearing?</h1>
          <p className="hero-answer">
            From 14-channel EEG band power alone, the best model names the right sound cluster for{" "}
            <b>{pct(top, 0)}</b> of trials from listeners it has never seen. Guessing gets <b>25%</b>.
            {h.blind_nested != null && <> If the feature set is also chosen blind inside the cross-validation, it gets <b>{pct(h.blind_nested, 0)}</b>.</>}
          </p>
          <dl className="facts">
            <div><dt>Listeners</dt><dd>{o.overview.n_subjects}</dd></div>
            <div><dt>Sound clips</dt><dd>{o.overview.n_clips}</dd></div>
            <div><dt>Trials</dt><dd>{o.overview.n_trials}</dd></div>
            <div><dt>EEG channels</dt><dd>{o.overview.n_channels}</dd></div>
          </dl>
          <p className="small muted" style={{ maxWidth: "52ch" }}>
            Kolkata street recordings were grouped into four clusters by loudness, sharpness, roughness and fluctuation
            strength. Each listener heard five clips per cluster while wearing an Emotiv EPOC X headset.
          </p>
        </div>
        <div className="scalp-panel">
          {map ? (
            <>
              <div className="scalp-controls">
                <div className="seg" role="group" aria-label="Cluster">
                  {[1, 2, 3, 4].map((c) => (
                    <button key={c} aria-pressed={k === c} onClick={() => setK(c)} style={{ display: "inline-flex", gap: 5, alignItems: "center" }}>
                      <ClusterGlyph k={c} size={10} />C{c}
                    </button>
                  ))}
                </div>
                <div className="seg" role="group" aria-label="Frequency band">
                  {map.bands.map((bd, i) => (
                    <button key={bd} aria-pressed={band === i} onClick={() => setBand(i)}>{bd}</button>
                  ))}
                </div>
              </div>
              <ScalpMap
                animate
                title={`Mean change in ${map.bands[band]} power while hearing cluster ${k}`}
                values={values}
                color={(v) => div(v / 0.35)}
                tip={(ch, v) => (
                  <>
                    <b>{ch}</b>, {map.bands[band]}, cluster {k}<br />
                    mean within-subject z: {fmt(v, 2)}<br />
                    Friedman p (all clusters): {fmt(pOf(ch), 3)}
                  </>
                )}
              />
              <div className="legend" style={{ justifyContent: "center" }}>
                <span><svg width="96" height="10" aria-hidden="true">{Array.from({ length: 24 }, (_, i) => <rect key={i} x={i * 4} y={0} width={4} height={10} fill={div(-1 + (i / 23) * 2)} />)}</svg></span>
                <span>lower power ← 0 → higher power (±0.35 SD)</span>
              </div>
              <p className="small muted" style={{ textAlign: "center", maxWidth: "46ch" }}>
                How much {map.bands[band]} power at each electrode shifts while listeners hear cluster {k}. Every effect
                is smaller than 0.35 SD and none survives correction for multiple tests.
              </p>
            </>
          ) : (
            <Loading what="Loading scalp map" />
          )}
        </div>
      </section>

      <section className="section" aria-labelledby="found">
        <h2 id="found">What the study found</h2>
        <p className="section-note">All numbers come from cross-validation that never lets a test listener or test clip leak into training.</p>
        <ul className="findings">
          <li>
            <strong>The listener dominates the EEG</strong>
            <span>Who is listening explains a median {pct(o.variance_median.subject, 0)} of the variance of each band-power
              feature; the sound cluster explains {pct(o.variance_median.cluster_subject_z, 1)}, which is noise level ({pct(o.noise_level, 1)}).</span>
          </li>
          <li>
            <strong>No single feature separates the clusters</strong>
            <span>{o.friedman.engineered.n_q05} of {o.friedman.engineered.n_features} features differ between clusters after
              false-discovery correction ({o.friedman.engineered.n_p05} pass p &lt; .05, about {Math.round(o.friedman.engineered.expected_by_chance)} would by chance).</span>
          </li>
          <li>
            <strong>Relative band power carries a weak, real signal</strong>
            <span>{bestB ? <>{bestB.model} reaches {pct(bestB.accuracy)} on unseen listeners{svm ? <>, the RBF-SVM alone {pct(svm.accuracy)}</> : null}.</> : "Run the benchmark to see model scores."}
              {perm && <> A fixed RBF-SVM beats {perm.n_perm} label shuffles (p = {fmt(perm.p, 3)}).</>}</span>
          </li>
          <li>
            <strong>The model family matters less than the features</strong>
            <span>{bestA ? <>On per-subject normalised engineered features the best of {nFamilies} model families reaches only {pct(bestA.accuracy)} ({bestA.model}). </> : null}
              The ceiling comes from one averaged spectrum per clip.</span>
          </li>
          <li>
            <strong>Listeners clearly hear the difference</strong>
            <span>Subjective ratings separate the clusters strongly (Kendall W = {fmt(o.ratings_friedman.kendall_w, 2)});
              {ratingOnly.length ? <> the rating alone predicts the cluster {pct(Math.min(...ratingOnly), 0)}–{pct(Math.max(...ratingOnly), 0)} of the time.</> : " it is a much stronger cue than EEG band power."}</span>
          </li>
          <li>
            <strong>The spreadsheet has two traps</strong>
            <span>The PostEC columns are one constant per subject (a preprocessing bug), and Clip and Epoch contain the
              answer. Both are excluded. <Link to="/data">See the data audit</Link>.</span>
          </li>
        </ul>
      </section>

      <section className="section">
        <h2>Where to go from here</h2>
        <p className="section-note">
          The <Link to="/benchmark">model benchmark</Link> has every score, the <Link to="/predict">Predict</Link> page
          scores your own band-power files, and <Link to="/plan">Next steps</Link> lists what would raise accuracy. The
          full analysis notebook is available as a <a href="/report" target="_blank" rel="noreferrer">report</a>.
        </p>
      </section>
    </div>
  );
}
