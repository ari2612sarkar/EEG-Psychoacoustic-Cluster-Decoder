import { useState } from "react";
import { Bars, Heatmap, Histogram, LineChart, LogStrip, Scatter } from "../components/charts";
import { ClusterLegend } from "../components/Marks";
import { ErrorNote, Loading, Plate } from "../components/Plate";
import { useApi } from "../hooks";
import { CLUSTER_COLOR, CLUSTER_SHAPE, div, fmt, pct, seq } from "../theme";

type Eda = {
  overview: { channels: string[]; bands: string[] };
  variance: { features: { feature: string; subject: number; cluster_raw: number; cluster_subject_z: number }[]; median: Record<string, number>; noise_level: number };
  friedman: {
    log_power: { n_features: number; n_p05: number; n_q05: number; expected_by_chance: number };
    engineered: { n_features: number; n_p05: number; n_q05: number; expected_by_chance: number; top: { feature: string; chi2: number; p: number; q: number; kendall_w: number; means: number[] }[] };
    map: { channels: string[]; bands: string[]; neglog10_p: number[][]; cluster_means: Record<string, number[][]> };
  };
  pca: {
    raw: { explained: number[]; points: { x: number; y: number; subject: number; cluster: number; trial_id: string }[]; centroids: { subject: number; x: number; y: number }[] };
    subject_z: { cumulative: number[]; n_for: Record<string, number>; points: { x: number; y: number; subject: number; cluster: number; trial_id: string }[]; top_loadings: Record<string, string[]> };
    silhouette: { raw_by_subject: number; raw_by_cluster: number; subject_z_by_cluster: number };
  };
  correlation: { labels: string[]; matrix: number[][]; mean_abs_same_band: number; mean_abs_cross_band: number; pairs_above_0_8: number };
  channels: { per_channel: { channel: string; median: number; outlier_pct: number }[]; median_relative_power: number[][]; outlier_rows_pct: number; trials_with_outlier_pct: number };
  distributions: Record<string, { raw: { counts: number[]; edges: number[]; skew: number }; log: { counts: number[]; edges: number[]; skew: number } }>;
};

export default function Exploration() {
  const { data: e, error } = useApi<Eda>("/api/eda");
  const [band, setBand] = useState("alpha");
  if (error) return <ErrorNote error={error} />;
  if (!e) return <Loading />;
  const { channels, bands } = e.overview;
  const v = e.variance;
  const fm = e.friedman.map;
  const dist = e.distributions[band];

  return (
    <div className="page">
      <header className="page-head">
        <h1>Exploration</h1>
        <p className="lede">
          Before any model: how the band powers are distributed, where the artefacts are, how much of the variation
          belongs to the listener rather than the sound, and whether any single feature separates the clusters.
        </p>
      </header>

      <section aria-labelledby="variance">
        <h2 id="variance">Who explains the variation: the listener or the sound</h2>
        <p className="section-note">
          η² is the share of a feature's variance explained by a grouping. Listener identity explains a median{" "}
          {pct(v.median.subject, 0)}; the sound cluster explains {pct(v.median.cluster_subject_z, 1)} after removing
          each listener's offset, which is what pure noise gives ({pct(v.noise_level, 1)}).
        </p>
        <Plate title="η² for each of the 70 log band-power features" sub="Dots are features; the dark bar is the median.">
          <LogStrip
            title="Variance explained by listener and by cluster"
            rows={[
              { label: "Listener (raw log power)", values: v.features.map((f) => ({ v: f.subject, name: f.feature })) },
              { label: "Cluster (raw log power)", values: v.features.map((f) => ({ v: f.cluster_raw, name: f.feature })) },
              { label: "Cluster (per-subject z-score)", values: v.features.map((f) => ({ v: f.cluster_subject_z, name: f.feature })) },
            ]}
            refLine={{ x: v.noise_level, label: "noise level" }}
            xLabel="η² (log scale)"
            domain={[1e-5, 1]}
          />
        </Plate>
      </section>

      <section className="section" aria-labelledby="dist">
        <h2 id="dist">Band-power distributions</h2>
        <p className="section-note">Power is strongly right-skewed; a log10 transform makes it close to Gaussian, which suits linear models and distance-based methods.</p>
        <div className="toolbar">
          <div className="seg" role="group" aria-label="Band">
            {bands.map((b) => <button key={b} aria-pressed={band === b} onClick={() => setBand(b)}>{b}</button>)}
          </div>
        </div>
        <div className="grid-2">
          <Plate title={`Raw ${band} power`} sub={`3640 channel-trials, skewness ${fmt(dist.raw.skew, 1)}`}>
            <Histogram title={`Raw ${band} power`} counts={dist.raw.counts} edges={dist.raw.edges} xLabel="power (µV²/Hz)" format={(x) => x.toFixed(0)} color="#86b6ef" />
          </Plate>
          <Plate title={`log10 ${band} power`} sub={`skewness ${fmt(dist.log.skew, 2)}`}>
            <Histogram title={`log10 ${band} power`} counts={dist.log.counts} edges={dist.log.edges} xLabel="log10 power" format={(x) => x.toFixed(1)} color="#86b6ef" />
          </Plate>
        </div>
      </section>

      <section className="section" aria-labelledby="artefacts">
        <h2 id="artefacts">Channels and artefacts</h2>
        <p className="section-note">
          Frontal channels next to the eyes (AF3/AF4, F7/F8) are dominated by delta, the signature of blinks and eye
          movements. {pct(e.channels.trials_with_outlier_pct / 100, 0)} of trials have at least one channel with
          |robust z| &gt; 3.5 in total power.
        </p>
        <div className="grid-2">
          <Plate title="Median relative power" sub="Share of total power per channel and band.">
            <Heatmap title="Median relative power" rows={channels} cols={bands} values={e.channels.median_relative_power}
              color={(x) => seq(x / 0.75)} format={(x) => x.toFixed(2)} cell={[60, 22]} rowLabelWidth={46}
              tip={(r, c, x) => <><b>{channels[r]}</b> {bands[c]}: {fmt(x, 3)} of total power</>} maxWidth={430} />
          </Plate>
          <Plate title="Outlier rate per channel" sub="% of trials with |robust z| > 3.5 in log total power.">
            <Bars title="Outlier rate per channel" data={e.channels.per_channel.map((c) => ({ label: c.channel, value: c.outlier_pct, color: "#6da7ec" }))}
              domain={[0, Math.max(8, ...e.channels.per_channel.map((c) => c.outlier_pct))]} yLabel="% of trials" format={(x) => x.toFixed(0)} barMax={24} />
          </Plate>
        </div>
      </section>

      <section className="section" aria-labelledby="tests">
        <h2 id="tests">Does any single feature separate the clusters</h2>
        <p className="section-note">
          Friedman test per feature on each listener's cluster means (the right test for a within-subject design), with
          false-discovery-rate correction. Log band power: {e.friedman.log_power.n_p05} of {e.friedman.log_power.n_features} features
          at p &lt; .05 (about {Math.round(e.friedman.log_power.expected_by_chance)} expected by chance), {e.friedman.log_power.n_q05} after correction.
          All {e.friedman.engineered.n_features} engineered features: {e.friedman.engineered.n_q05} after correction.
        </p>
        <div className="grid-3">
          <Plate title="Evidence per electrode and band" sub="−log10 p; 1.3 corresponds to p = .05 before correction.">
            <Heatmap title="Friedman evidence" rows={fm.channels} cols={fm.bands.map((b) => b.slice(0, 3))} values={fm.neglog10_p}
              color={(x) => seq(x / 3)} format={(x) => x.toFixed(1)} cell={[46, 22]} rowLabelWidth={44}
              tip={(r, c, x) => <><b>{fm.channels[r]}</b> {fm.bands[c]}<br />p = {x == null ? "–" : (10 ** -x).toFixed(3)}</>} maxWidth={330} />
          </Plate>
          {[1, 2, 3, 4].map((k) => (
            <Plate key={k} title={<span style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>Cluster {k}: mean z of log power</span>}
              sub="Within-subject z; blue lower, red higher than the listener's average.">
              <Heatmap title={`Cluster ${k} mean z`} rows={fm.channels} cols={fm.bands.map((b) => b.slice(0, 3))}
                values={fm.cluster_means[String(k)]} color={(x) => div(x / 0.35)} format={(x) => x.toFixed(2)} cell={[46, 22]} rowLabelWidth={44}
                tip={(r, c, x) => <><b>{fm.channels[r]}</b> {fm.bands[c]}, cluster {k}: z = {fmt(x, 3)}</>} maxWidth={330} showText={false} />
            </Plate>
          ))}
        </div>
        <Plate title="Strongest individual features (all fail FDR correction)" className="section" >
          <div className="table-wrap">
            <table>
              <thead><tr><th>Feature</th><th className="r">χ²</th><th className="r">p</th><th className="r">q (FDR)</th><th className="r">Kendall W</th>
                {[1, 2, 3, 4].map((k) => <th key={k} className="r">Mean z C{k}</th>)}</tr></thead>
              <tbody>
                {e.friedman.engineered.top.slice(0, 10).map((t) => (
                  <tr key={t.feature}>
                    <td>{t.feature}</td><td className="r">{fmt(t.chi2, 1)}</td><td className="r">{fmt(t.p, 4)}</td><td className="r">{fmt(t.q, 2)}</td>
                    <td className="r">{fmt(t.kendall_w, 2)}</td>{t.means.map((m, i) => <td key={i} className="r">{fmt(m, 2)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Plate>
      </section>

      <section className="section" aria-labelledby="corr">
        <h2 id="corr">Redundancy between features</h2>
        <p className="section-note">
          Neighbouring channels in the same band move together (mean |r| = {fmt(e.correlation.mean_abs_same_band, 2)} versus{" "}
          {fmt(e.correlation.mean_abs_cross_band, 2)} across bands), so the 70 numbers behave like far fewer independent
          variables. This is why regularisation and PCA are used inside the models.
        </p>
        <Plate title="Correlation of the 70 log band-power features" sub="Blocks are bands (delta to gamma), 14 channels each; within-subject z-scores.">
          <div style={{ maxWidth: 560 }}>
            <Heatmap title="Feature correlation matrix" rows={e.correlation.labels.map(() => "")} cols={e.correlation.labels.map(() => "")}
              values={e.correlation.matrix} color={(x) => div(x)} showText={false} cell={[7, 7]} rowLabelWidth={4} colLabelHeight={4}
              tip={(r, c, x) => <>{e.correlation.labels[r]} × {e.correlation.labels[c]}: r = {fmt(x, 2)}</>} maxWidth={560} />
          </div>
        </Plate>
      </section>

      <section className="section" aria-labelledby="pca">
        <h2 id="pca">Principal component analysis</h2>
        <p className="section-note">
          On raw log power the first component is the overall power level ({pct(e.pca.raw.explained[0], 0)} of variance) and
          trials group by listener (silhouette {fmt(e.pca.silhouette.raw_by_subject, 2)}). After per-subject
          normalisation the clusters overlap completely (silhouette {fmt(e.pca.silhouette.subject_z_by_cluster, 2)}).
        </p>
        <div className="grid-3">
          <Plate title="Cumulative explained variance" sub="245 engineered features, per-subject z-scored."
            caption={<>{e.pca.subject_z.n_for["80"]} components explain 80% of the variance, {e.pca.subject_z.n_for["90"]} explain 90% and {e.pca.subject_z.n_for["95"]} explain 95%.</>}>
            <LineChart title="Cumulative explained variance" ys={e.pca.subject_z.cumulative} xLabel="number of components" yLabel="explained"
              marks={[80, 90, 95].map((t) => ({ i: e.pca.subject_z.n_for[String(t)], label: `${e.pca.subject_z.n_for[String(t)]} components explain ${t}%` }))} />
          </Plate>
          <Plate title="Raw log power: trials group by listener" sub="Labels mark each listener's centre.">
            <Scatter title="PCA of raw log power" xLabel="PC1" yLabel="PC2" size={6}
              points={e.pca.raw.points.map((p) => ({ x: p.x, y: p.y, color: "#9aa5ad", tip: <>{p.trial_id}<br />listener {p.subject}, cluster {p.cluster}</> }))}
              labels={e.pca.raw.centroids.map((c) => ({ x: c.x, y: c.y, text: `S${String(c.subject).padStart(2, "0")}` }))} />
          </Plate>
          <Plate title="After per-subject z-score: by cluster" sub={<ClusterLegend />}>
            <Scatter title="PCA after per-subject normalisation" xLabel="PC1" yLabel="PC2" size={8}
              points={e.pca.subject_z.points.map((p) => ({ x: p.x, y: p.y, color: CLUSTER_COLOR[p.cluster], shape: CLUSTER_SHAPE[p.cluster],
                tip: <>{p.trial_id}<br />cluster {p.cluster}</> }))} />
          </Plate>
        </div>
      </section>
    </div>
  );
}
