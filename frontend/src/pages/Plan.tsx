import { Link } from "react-router-dom";

export default function Plan() {
  return (
    <div className="page">
      <header className="page-head">
        <h1>Next steps</h1>
        <p className="lede">
          With one averaged spectrum per clip in five broad bands, the ceiling on this data is about 33–35% for four
          clusters. Better classifiers will not move it much; better features and more data will. In priority order:
        </p>
      </header>

      <ol className="plan">
        <li>
          <div>
            <h3>Freeze the evaluation protocol</h3>
            <p>Report leave-one-subject-out accuracy as the main number and leave-clips-out as the second. Tune inside the
              training folds only, add a label-shuffle permutation test, and correct for the number of configurations
              tried. Never feed <code>Clip</code>, <code>Epoch</code>, <code>Part</code>, <code>Trial</code> or{" "}
              <code>PostEC_*</code> to a model.</p>
          </div>
        </li>
        <li>
          <div>
            <h3>Fix the preprocessing</h3>
            <p>Recompute the post-baseline features per trial (they are currently one constant per listener) and add
              artefact handling such as ICA with ICLabel, or ASR, so eye movements stop dominating frontal delta and muscle
              activity stops dominating temporal gamma.</p>
          </div>
        </li>
        <li>
          <div>
            <h3>Re-extract features from the epoched EEG</h3>
            <p>This is the biggest lever. The <code>.set</code> epoch files hold far more information than one spectrum per clip.</p>
            <ul>
              <li>Cut each clip into 2-second windows with 50% overlap: many more training samples. Average the window
                predictions per trial and never split one trial's windows between training and testing.</li>
              <li>Per window: relative power and differential entropy in finer bands (θ, α1, α2, β1, β2, γ), 1 Hz
                log-spectra from 1–45 Hz, the aperiodic 1/f slope, spectral entropy and Hjorth parameters.</li>
              <li>Spatial features: band-filtered channel covariance matrices mapped to the Riemannian tangent space
                (pyriemann), re-centred per listener for cross-subject transfer; coherence between T7–T8 and F3–F4.</li>
              <li>Stimulus-locked features: onset auditory evoked responses and envelope tracking (mTRF or CCA between
                1–8 Hz EEG and each clip's loudness envelope). Loudness, roughness and fluctuation strength are envelope
                properties, so this is the most direct EEG correlate of the variables that defined the clusters.</li>
            </ul>
          </div>
        </li>
        <li>
          <div>
            <h3>Match the models to the richer features</h3>
            <p>RBF-SVM, shrinkage LDA and CatBoost on differential-entropy and Riemannian features. EEGNet or
              ShallowConvNet only once windowing gives thousands of samples, trained leave-one-subject-out with early
              stopping on held-out listeners and data augmentation. A soft-voting ensemble of 3–5 diverse models.</p>
          </div>
        </li>
        <li>
          <div>
            <h3>Reframe the target if four classes stay weak</h3>
            <p>Report pairwise results, regress each clip's continuous psychoacoustic values (loudness, sharpness,
              roughness, fluctuation strength) instead of the four labels, or, if the problem statement allows behavioural
              input, combine EEG with the rating, which alone already reaches about 50%.</p>
          </div>
        </li>
        <li>
          <div>
            <h3>Collect more data</h3>
            <p>More listeners, each clip repeated two or three times, and longer exposure per clip. With 13 listeners and
              5 clips per cluster, every estimate here carries a few points of uncertainty.</p>
          </div>
        </li>
      </ol>

      <section className="section">
        <h2>Read the full analysis</h2>
        <p className="section-note">
          The notebook behind these pages, with every figure and table, is available as a{" "}
          <a href="/report" target="_blank" rel="noreferrer">report</a>. The scores on this site come from the same
          protocol: see the <Link to="/benchmark">model benchmark</Link>.
        </p>
      </section>
    </div>
  );
}
