import { Overview } from "../api";
import { Bars, Heatmap } from "../components/charts";
import { ClusterBadge, ClusterLegend, Status } from "../components/Marks";
import { ErrorNote, Loading, Plate } from "../components/Plate";
import { useApi } from "../hooks";
import { CLUSTER_COLOR, fmt } from "../theme";

type Ratings = {
  friedman: { chi2: number; p: number; kendall_w: number };
  by_cluster: { cluster: number; mean: number; sd: number; median: number; n: number }[];
  by_clip: { clip: number; cluster: number; mean: number; sem: number }[];
};
type Order = { subjects: number[]; matrix: number[][]; chi2: number; p: number };

const SHEET_NOTES: Record<string, string> = {
  Sound_Results: "Main table: one row per listener, clip and channel with band powers and baseline-normalised versions.",
  Pre_Baselines: "Resting baselines recorded before the clips (eyes closed and eyes open).",
  Post_Baseline: "Eyes-closed baseline recorded after the clips.",
  Ratings: "The listener's 0–10 rating of each clip.",
  Sheet1: "Scratch sort of TotalPower; not used.",
  Sheet3: "Scratch subset with median / SD formulas; not used.",
};

function statusOf(c: { ok: boolean; severity?: string }) {
  if (c.ok) return <Status kind="good">Pass</Status>;
  if (c.severity === "error") return <Status kind="bad">Problem</Status>;
  if (c.severity === "warning") return <Status kind="warn">Caution</Status>;
  return <Status kind="info">Note</Status>;
}

export default function DataAudit() {
  const ov = useApi<Overview>("/api/overview");
  const ratings = useApi<Ratings>("/api/eda/ratings");
  const order = useApi<Order>("/api/eda/order");
  if (ov.error) return <ErrorNote error={ov.error} />;
  if (!ov.data) return <Loading />;
  const o = ov.data;

  return (
    <div className="page">
      <header className="page-head">
        <h1>Data audit</h1>
        <p className="lede">
          What is in the workbook, which columns can be used as model input and which must not be. The unit of analysis
          is one trial: one listener hearing one clip, with 14 channels × 5 frequency bands.
        </p>
      </header>

      <section aria-labelledby="checks">
        <h2 id="checks" style={{ marginBottom: 12 }}>Integrity checks</h2>
        <Plate>
          <ul className="audit">
            {o.audit.map((c) => (
              <li key={c.id}>
                <div>
                  <div style={{ display: "flex", gap: 12, alignItems: "baseline", flexWrap: "wrap" }}>
                    {statusOf(c)}
                    <strong>{c.title}</strong>
                  </div>
                  <p>{c.detail}</p>
                </div>
              </li>
            ))}
          </ul>
        </Plate>
      </section>

      <section className="section" aria-labelledby="sheets">
        <h2 id="sheets">Workbook contents</h2>
        <p className="section-note">
          The information per trial is 70 band powers. Relative power, dB and %-change columns are re-expressions of them,
          useful for normalisation but not new information.
        </p>
        <div className="grid-wide-narrow">
          <Plate>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Sheet</th><th className="r">Rows</th><th className="r">Columns</th><th>Role</th></tr></thead>
                <tbody>
                  {Object.entries(o.overview.sheets).map(([k, v]) => (
                    <tr key={k}><td>{k}</td><td className="r">{v.rows}</td><td className="r">{v.columns}</td><td className="small">{SHEET_NOTES[k] ?? ""}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Plate>
          <Plate title="Clips in each cluster" sub="The first digit of a clip code is its cluster.">
            <div className="table-wrap">
              <table>
                <thead><tr><th>Cluster</th><th>Clips</th><th className="r">Trials</th></tr></thead>
                <tbody>
                  {Object.entries(o.overview.clips).map(([k, clips]) => (
                    <tr key={k}>
                      <td><ClusterBadge k={Number(k)} /></td>
                      <td className="num">{clips.join(", ")}</td>
                      <td className="r">{o.overview.class_counts[k]}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Plate>
        </div>
      </section>

      <section className="section" aria-labelledby="order">
        <h2 id="order">Presentation order</h2>
        <p className="section-note">
          Each listener heard the 20 clips in their own random order, so slow drifts in the EEG (fatigue, electrode
          contact) cannot line up with a cluster.
          {order.data && <> Cluster versus block: χ² = {fmt(order.data.chi2, 2)}, p = {fmt(order.data.p, 2)}.</>}
        </p>
        <Plate title="Cluster heard at each position" sub="Rows are listeners, columns are presentation positions 1–20.">
          <ClusterLegend />
          {order.data ? (
            <div className="table-wrap" style={{ marginTop: 8 }}>
              <Heatmap
                title="Cluster heard at each presentation position"
                rows={order.data.subjects.map((s) => `S${String(s).padStart(2, "0")}`)}
                cols={Array.from({ length: order.data.matrix[0].length }, (_, i) => String(i + 1))}
                values={order.data.matrix}
                color={(v) => CLUSTER_COLOR[v]}
                format={(v) => String(v)}
                cell={[34, 24]}
                rowLabelWidth={40}
                tip={(r, c, v) => <>Listener {order.data!.subjects[r]}, position {c + 1}: cluster {v}</>}
                maxWidth={900}
              />
            </div>
          ) : <Loading />}
        </Plate>
      </section>

      <section className="section" aria-labelledby="ratings">
        <h2 id="ratings">Subjective ratings</h2>
        {ratings.data ? (
          <>
            <p className="section-note">
              Listeners rated the clusters very differently: Friedman χ² = {fmt(ratings.data.friedman.chi2, 1)},
              p = {ratings.data.friedman.p.toExponential(1)}, Kendall W = {fmt(ratings.data.friedman.kendall_w, 2)}.
              The clusters are perceptually real; the question is whether band power reflects them.
            </p>
            <div className="grid-wide-narrow">
              <Plate title="Mean rating per clip" sub="Bars ± standard error over 13 listeners; colour is the clip's cluster.">
                <ClusterLegend />
                <Bars
                  title="Mean rating per clip"
                  data={ratings.data.by_clip.map((c) => ({ label: String(c.clip), value: c.mean, err: c.sem, color: CLUSTER_COLOR[c.cluster],
                    tip: <><b>Clip {c.clip}</b> (cluster {c.cluster})<br />mean {fmt(c.mean, 2)} ± {fmt(c.sem, 2)}</> }))}
                  domain={[0, 10]}
                  yLabel="rating (0–10)"
                  format={(v) => v.toFixed(0)}
                  barMax={26}
                />
              </Plate>
              <Plate title="Mean rating per cluster" sub="Bars ± one standard deviation.">
                <Bars
                  title="Mean rating per cluster"
                  data={ratings.data.by_cluster.map((c) => ({ label: `C${c.cluster}`, value: c.mean, err: c.sd, color: CLUSTER_COLOR[c.cluster],
                    tip: <><b>Cluster {c.cluster}</b><br />mean {fmt(c.mean, 2)}, SD {fmt(c.sd, 2)}, n = {c.n}</> }))}
                  domain={[0, 10]}
                  yLabel="rating (0–10)"
                  format={(v) => v.toFixed(0)}
                />
              </Plate>
            </div>
          </>
        ) : ratings.error ? <ErrorNote error={ratings.error} /> : <Loading />}
      </section>
    </div>
  );
}
