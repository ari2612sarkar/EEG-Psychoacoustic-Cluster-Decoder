import { useEffect, useMemo, useState } from "react";
import { TrialProfile, TrialRow } from "../api";
import { Heatmap, ProbBar, ScalpMap } from "../components/charts";
import { ClusterBadge, Status } from "../components/Marks";
import { ErrorNote, Loading, Plate } from "../components/Plate";
import { useApi } from "../hooks";
import { fmt, pct, seq } from "../theme";

type TrialsResp = { active_model: string | null; trials: TrialRow[] };

export default function Trials() {
  const all = useApi<TrialsResp>("/api/trials");
  const [subject, setSubject] = useState<number | null>(null);
  const [trialId, setTrialId] = useState<string | null>(null);
  const [band, setBand] = useState(2);
  const prof = useApi<TrialProfile>(trialId ? `/api/trials/${trialId}` : null);

  const subjects = useMemo(() => [...new Set(all.data?.trials.map((t) => t.subject) ?? [])], [all.data]);
  useEffect(() => { if (subject == null && subjects.length) setSubject(subjects[0]); }, [subjects, subject]);
  const rows = useMemo(() => (all.data?.trials ?? []).filter((t) => t.subject === subject).sort((a, b) => a.order - b.order), [all.data, subject]);
  useEffect(() => { if (rows.length) setTrialId(rows[0].trial_id); }, [subject]); // eslint-disable-line react-hooks/exhaustive-deps

  if (all.error) return <ErrorNote error={all.error} />;
  if (!all.data) return <Loading />;
  const overall = all.data.trials.filter((t) => t.oof_pred != null);
  const acc = (xs: TrialRow[]) => xs.filter((t) => t.oof_pred === t.cluster).length / Math.max(1, xs.length);
  const p = prof.data;

  return (
    <div className="page">
      <header className="page-head">
        <h1>Trials</h1>
        <p className="lede">
          Every trial with the prediction it received when its listener was left out of training, so these are the
          honest out-of-fold predictions of the model in use ({pct(acc(overall))} correct overall).
        </p>
      </header>

      <div className="toolbar">
        <span className="small muted">Listener</span>
        <div className="chips" role="group" aria-label="Listener">
          {subjects.map((s) => (
            <button key={s} className="chip" aria-pressed={s === subject} onClick={() => setSubject(s)}>S{String(s).padStart(2, "0")}</button>
          ))}
        </div>
      </div>

      <div className="grid-wide-narrow">
        <Plate title={`Listener ${subject}: ${pct(acc(rows), 0)} correct`} sub="In the order the clips were played. Select a row to inspect the trial.">
          <div className="table-wrap">
            <table>
              <thead><tr><th className="r">#</th><th>Clip</th><th>True</th><th>Predicted</th><th>Scores</th><th className="r">Rating</th><th>Result</th></tr></thead>
              <tbody>
                {rows.map((t) => (
                  <tr key={t.trial_id} className={`clickable${t.trial_id === trialId ? " selected" : ""}`} onClick={() => setTrialId(t.trial_id)}
                    tabIndex={0} onKeyDown={(e) => e.key === "Enter" && setTrialId(t.trial_id)} aria-selected={t.trial_id === trialId}>
                    <td className="r">{t.order}</td>
                    <td className="num">{t.clip}</td>
                    <td><ClusterBadge k={t.cluster} label={`C${t.cluster}`} /></td>
                    <td><ClusterBadge k={t.oof_pred} label={t.oof_pred ? `C${t.oof_pred}` : undefined} /></td>
                    <td>{t.oof_proba ? <ProbBar proba={t.oof_proba} width={110} /> : null}</td>
                    <td className="r">{fmt(t.rating, 0)}</td>
                    <td>{t.oof_pred == null ? null : t.oof_pred === t.cluster ? <Status kind="good">Correct</Status> : <Status kind="bad">Wrong</Status>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Plate>

        <div className="stack">
          {p ? (
            <>
              <Plate title={`Trial ${p.trial_id}`} sub={`Clip ${p.clip}, played at position ${p.order} of 20, rated ${fmt(p.rating, 0)} out of 10`}>
                <div className="scalp-controls" style={{ justifyContent: "flex-start", marginBottom: 6 }}>
                  <div className="seg" role="group" aria-label="Band">
                    {p.bands.map((b, i) => <button key={b} aria-pressed={band === i} onClick={() => setBand(i)}>{b}</button>)}
                  </div>
                </div>
                <ScalpMap
                  title={`Relative ${p.bands[band]} power for trial ${p.trial_id}`}
                  values={Object.fromEntries(p.channels.map((ch, i) => [ch, p.relative[i][band]]))}
                  color={(v) => seq(v / Math.max(...p.relative.map((r) => r[band])))}
                  tip={(ch, v) => <><b>{ch}</b> relative {p.bands[band]}: {fmt(v, 3)}</>}
                  size={300}
                />
                <dl className="kv" style={{ marginTop: 8 }}>
                  <dt>True cluster</dt><dd><ClusterBadge k={p.cluster} /></dd>
                  <dt>Predicted</dt><dd>{p.oof ? <ClusterBadge k={p.oof.pred} /> : "–"}</dd>
                </dl>
              </Plate>
              <Plate title="Relative power, all channels and bands" sub="Share of the channel's total power.">
                <Heatmap title="Relative power" rows={p.channels} cols={p.bands.map((b) => b.slice(0, 3))} values={p.relative}
                  color={(v) => seq(v / 0.8)} format={(v) => v.toFixed(2)} cell={[50, 21]} rowLabelWidth={44} maxWidth={360}
                  tip={(r, c, v) => <><b>{p.channels[r]}</b> {p.bands[c]}: {fmt(v, 3)} (absolute {fmt(p.absolute[r][c], 1)})</>} />
              </Plate>
            </>
          ) : prof.error ? <ErrorNote error={prof.error} /> : <Loading />}
        </div>
      </div>
    </div>
  );
}
