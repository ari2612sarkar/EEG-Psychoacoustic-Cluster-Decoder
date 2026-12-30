# EEG Psychoacoustic Cluster Decoder

B.Tech project: predict which of four **psychoacoustic sound clusters** a listener is hearing from
**14-channel EEG band power**. Recordings of Kolkata street sounds were grouped by hierarchical clustering on
loudness, sharpness, roughness and fluctuation strength; 13 listeners heard 5 clips of each cluster while wearing an
Emotiv EPOC X headset (260 trials, chance = 25 %).

The project has three parts:

| Part | What it is |
|---|---|
| **Backend** (`backend/`) | Python package `eeg_cluster` (data audit, features, leak-free cross-validation, 18 model families + ensemble, EDA, training, inference) and a **FastAPI** REST API with background training jobs |
| **Frontend** (`frontend/`) | **React + TypeScript (Vite)** dashboard: data audit, exploration, model benchmark, training, prediction on your own files, per-trial browser, next steps |
| **Analysis** (`notebooks/`, `docs/`) | The executed Jupyter notebook with every figure (EDA, feature statistics, PCA, model comparison, permutation tests) and its HTML export |

![Overview page](docs/images/overview.png)

## Results at a glance

| | Accuracy (4 classes, chance 25 %) |
|---|---|
| Best model on unseen listeners (leave-one-subject-out): soft-voting ensemble on **relative band power** | **35.4 %** (33.1 % on unseen sounds) |
| Best single model: RBF-SVM on relative band power, tuned inside the folds | **34.6 %** (32.7 % on unseen sounds) |
| Fully blind estimate (feature set *and* hyper-parameters chosen inside each training fold) | **30.0 %** |
| Best model on per-subject-normalised engineered features (245) | 31.5 % (LightGBM / HistGB), not significant after correction |
| Fixed RBF-SVM (C = 1) on relative power vs 1000 within-subject label shuffles | 35.8 %, p = 0.001 |
| Threshold to beat chance with 260 trials (p < .05) | 30.0 % for one pre-chosen model, 33.5 % after correcting for 36 model × feature-set combinations |

What the data says:

* **The listener dominates the EEG.** Subject identity explains a median 64 % of the variance of each band-power
  feature; the sound cluster explains 1.1 %, which is the level expected from noise.
* **No single feature** separates the clusters after false-discovery-rate correction (0 of 245).
* **Relative band power** (band ÷ total power) carries a weak but real signal; absolute power does not.
* **The classifier matters less than the features.** NN, Random Forest, AdaBoost, XGBoost, LightGBM and CatBoost do not
  beat a well-chosen RBF-SVM. The bottleneck is one averaged Welch spectrum per clip in five broad bands.
* **Listeners clearly perceive the clusters**: their ratings separate them strongly (Kendall W = 0.91) and the rating
  alone predicts the cluster ~45–51 % of the time.
* **Two data traps**: the `PostEC_*` columns are one constant per subject (a preprocessing bug), and `Clip` / `Epoch`
  contain the label. Both are excluded from every model.

The app ships with two trained models: the **soft-voting ensemble** (active, used for predictions) and the
**RBF-SVM**. Both are on relative band power; you can train others from the app or the command line.

## Screenshots

| Model benchmark | Train a model |
|---|---|
| ![Benchmark](docs/images/benchmark.png) | ![Train](docs/images/train.png) |
| **Predict** | **Trials** |
| ![Predict](docs/images/predict.png) | ![Trials](docs/images/trials.png) |

## Project structure

For a file-by-file walkthrough of the code — what each module does, what it depends on and what the
important lines mean — see **[CODE_GUIDE.md](CODE_GUIDE.md)**.

```
EEG-Psychoacoustic-Cluster-Decoder/
├── README.md
├── start.sh / start.bat          one-command start (creates a venv, installs, runs the server)
├── Dockerfile                    optional container build (frontend + backend)
├── data/
│   └── Result05_BandPower_Final_Results_with_Rating.xlsx
├── docs/
│   ├── analysis_report.html      executed notebook, every figure (also served at /report)
│   ├── BTP_Problem_Statement.pdf
│   └── images/                   screenshots used in this README
├── notebooks/
│   └── EEG_Cluster_Prediction_Analysis.ipynb
├── samples/                      example upload files for the Predict page
│   ├── example_long_format.csv   one listener, Sound_Results layout (one row per trial x channel)
│   └── example_wide_format.csv   same trials, one row per trial
├── backend/
│   ├── requirements.txt          runtime dependencies
│   ├── requirements-dev.txt      + tests and notebook
│   ├── eeg_cluster/              core ML package
│   │   ├── config.py             paths and constants (overridable with env vars)
│   │   ├── data.py               Excel loading, trial table, integrity audit
│   │   ├── features.py           relative / log power, ratios, asymmetry, deployable feature sets
│   │   ├── validation.py         LOSO / leave-clips-out / stratified CV, nested tuning, permutation tests
│   │   ├── models.py             model zoo (18 families) + soft-voting ensemble
│   │   ├── analysis.py           EDA, Friedman tests, PCA, correlation (JSON-ready)
│   │   ├── training.py           train + evaluate + save / load / activate models
│   │   ├── inference.py          parse uploaded CSV / XLSX for prediction
│   │   └── benchmark.py          full research benchmark (same protocol as the notebook)
│   ├── app/                      FastAPI application
│   │   ├── main.py               app, startup, static frontend, /report
│   │   ├── jobs.py               in-process background job queue
│   │   ├── state.py              cached dataset / EDA
│   │   └── routers/              data.py, models.py, predict.py
│   ├── scripts/
│   │   ├── train.py              CLI: train / evaluate / activate a model
│   │   └── benchmark.py          CLI: regenerate artifacts/benchmark.json
│   ├── artifacts/
│   │   ├── benchmark.json        precomputed benchmark shown on the dashboard
│   │   ├── active_model.json     which trained model the prediction API uses
│   │   └── models/<model_id>/    model.joblib + card.json (metrics, out-of-fold predictions)
│   └── tests/                    pytest suite (data, CV leakage checks, features, inference, API)
└── frontend/
    ├── package.json, vite.config.ts, tsconfig.json, index.html
    ├── src/
    │   ├── App.tsx, main.tsx, api.ts, hooks.ts, theme.ts, styles.css
    │   ├── components/           charts (SVG), scalp map, tooltip, badges
    │   └── pages/                Overview, DataAudit, Exploration, Benchmark, Train, Predict, Trials, Plan
    └── dist/                     production build, served by the backend
```

## Quick start

Requirements: **Python 3.10+**. Node.js is only needed if you want to change the frontend (the built version is
included in `frontend/dist`).

### Option A: one command

```bash
./start.sh          # Linux / macOS
start.bat           # Windows (double-click or run in a terminal)
```

The first run creates `backend/.venv` and installs the dependencies (a few minutes). Then open
**http://localhost:8000**.

### Option B: manual

```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000     # add --reload while developing
```

* App: http://localhost:8000
* Interactive API docs (Swagger): http://localhost:8000/docs
* Full analysis report: http://localhost:8000/report

On startup the server loads the workbook, pre-computes the exploratory analysis and checks the active model. If
no model is saved (or it was saved with a different scikit-learn version) it trains the default RBF-SVM in a few
seconds.

### Frontend development (hot reload)

```bash
# terminal 1
cd backend && uvicorn app.main:app --port 8000 --reload
# terminal 2  (Node.js 20.19+ or 22.12+)
cd frontend
npm install
npm run dev                          # http://localhost:5173, proxies /api to :8000
npm run build                        # writes frontend/dist, which the backend serves
npm run typecheck                    # optional TypeScript check
```

### Docker (optional)

```bash
docker build -t eeg-decoder .
docker run -p 8000:8000 eeg-decoder
```

## Using the app

| Page | What you can do |
|---|---|
| **Overview** | The research question, the headline result, an interactive scalp map of how each cluster shifts power per electrode and band, and the main findings |
| **Data audit** | Integrity checks (including the `PostEC_*` bug and label-leaking columns), workbook contents, randomised presentation order, subjective ratings per clip and cluster |
| **Exploration** | Variance explained by listener vs cluster, band-power distributions, artefacts per channel, Friedman tests per feature with FDR, feature correlations, PCA |
| **Model benchmark** | All 18 model families + ensemble on two feature sets and three evaluation schemes, feature-set ablation, SVM sensitivity, blind nested estimate, permutation tests, how leaky evaluation inflates accuracy, ratings as a reference |
| **Train a model** | Pick any model and feature set; a background job runs nested cross-validation (with live progress), fits the final model and shows its confusion matrix and per-listener accuracy. Make any trained model the one used for predictions |
| **Predict** | Upload a CSV / Excel file of band powers (or use the examples) and get the predicted cluster with per-cluster scores; scored automatically if the file has `Clip` or `cluster`. Trials that were in the training data are flagged as in-sample |
| **Trials** | Every trial with its honest out-of-fold prediction (made by a model that never saw that listener), with a scalp map and relative-power table per trial |
| **Next steps** | The prioritised plan for raising accuracy |

## Prediction input formats

Two layouts are accepted (`.csv`, `.xlsx`; an Excel file with a `Sound_Results` sheet is read from that sheet):

**Long** (same as `Sound_Results`): one row per trial and channel.

| Required | Optional |
|---|---|
| `Channel` (AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4), `delta`, `theta`, `alpha`, `beta`, `gamma`, and a trial identifier: `trial_id`, or `Subject` + `Epoch` / `Clip` | `TotalPower`, `RelDelta` … `RelGamma`, `Clip` or `cluster` (for scoring) |

**Wide**: one row per trial with 70 columns `AF3_delta, AF3_theta, …, AF4_gamma`; optional `<channel>_TotalPower`,
`trial_id`, `subject`, `cluster` or `Clip`. Download a blank template from the Predict page or `GET /api/predict/template`.

Values must be band **power** (not dB). If `TotalPower` is missing, relative power is computed from the sum of the
five bands (in this dataset the bands sum to about 1.024 × TotalPower, so results shift very slightly).

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status, dataset, active model |
| GET | `/api/overview` | Dataset summary, integrity audit, headline numbers |
| GET | `/api/eda` · `/api/eda/{section}` | Exploratory analysis (`overview`, `ratings`, `variance`, `friedman`, `pca`, `correlation`, `channels`, `distributions`, `order`) |
| GET | `/api/trials?subject=5` · `/api/trials/{trial_id}` | Trials with out-of-fold predictions; one trial's band powers |
| GET | `/api/benchmark` | The stored research benchmark |
| GET | `/api/models/options` | Available models, feature sets and evaluation schemes |
| GET | `/api/models` · `/api/models/{id}` | Trained models (model cards with metrics) |
| POST | `/api/models/{id}/activate` | Use a model for predictions |
| DELETE | `/api/models/{id}` | Delete a stored model (not the active one) |
| POST | `/api/train` | Start a training job: `{"model_key": "svm_rbf", "feature_set": "relative", "schemes": ["loso","lco"], "activate": false}` |
| GET | `/api/jobs` · `/api/jobs/{id}` | Job status, progress and result |
| POST | `/api/predict` | Multipart upload (`file`), optional `?model_id=` |
| POST | `/api/predict/json` | `{"trials": [{"trial_id": "t1", "bands": {"AF3": {"delta": 40.1, ...}, ...}}]}` |
| GET | `/api/predict/template` · `/api/samples/{name}` | Blank template; example files |

```bash
curl -F "file=@samples/example_wide_format.csv" http://localhost:8000/api/predict
```

The class scores returned for SVM models are a softmax of the decision values, not calibrated probabilities.

## Command-line tools

Run from `backend/` (with the virtual environment active):

```bash
python -m scripts.train                                   # RBF-SVM on relative band power
python -m scripts.train --model ensemble --activate       # train, evaluate and use the 5-model ensemble
python -m scripts.train --model catboost --features engineered --schemes loso,lco
python -m scripts.train --list                            # trained models, * = active

python -m scripts.benchmark --quick                       # smoke test (~8 min on 2 cores)
python -m scripts.benchmark                               # full protocol (~30 min on 2 cores, faster on more)

pip install -r requirements-dev.txt
python -m pytest -q                                       # 32 tests: data, leakage checks, features, inference, API
```

Model keys: `ensemble`, `logreg_l2`, `logreg_l1`, `lda`, `svm_rbf`, `svm_linear`, `knn`, `gnb`, `pca_lr`, `pca_svm`,
`anova_lr`, `mlp`, `random_forest`, `extra_trees`, `adaboost`, `hist_gb`, `xgboost`, `lightgbm`, `catboost`.
Feature sets: `relative`, `log_relative`, `log_power`, `engineered`.

## Methodology

* **Unit of analysis**: one trial = one listener hearing one clip. The 3640 `Sound_Results` rows (13 × 20 × 14
  channels) are pivoted to 260 trials. Label = first digit of the clip code.
* **Features** (per trial): absolute, log and relative power for 14 channels × 5 bands; EC/EO-baseline dB; spectral
  ratios (θ/β, α/β, θ/α, β/(α+θ), (δ+θ)/(β+γ)); hemispheric asymmetry for 7 electrode pairs; regional means.
  Per-subject z-scoring is evaluated in the benchmark but not used for deployment because it needs a batch of trials
  from each new listener.
* **Evaluation**: leave-one-subject-out (primary: a new listener), leave-clips-out (new sounds of known clusters) and
  stratified 10-fold (most optimistic). All scaling, PCA, feature selection and hyper-parameter tuning happen inside
  the training folds (nested CV with group-aware inner folds). Significance: binomial threshold, multiplicity
  correction, and permutation tests with within-subject label shuffles.
* **Models**: logistic regression (L2, L1), shrinkage LDA, SVM (RBF, linear), k-NN, Gaussian NB, PCA + LR,
  PCA + SVM, ANOVA top-k + LR, MLP, Random Forest, Extra Trees, AdaBoost, HistGradientBoosting, XGBoost, LightGBM,
  CatBoost, and a soft-voting ensemble (LR, SVM, RF, CatBoost, MLP).
* **Leakage checks** shown in the benchmark: row-level splitting (each channel row as a sample), feature selection
  on the full data, and quoting the best of many configurations all inflate accuracy on this dataset.

## Next steps to raise accuracy

1. Freeze the evaluation protocol (LOSO primary, nested tuning, permutation tests, multiplicity correction).
2. Fix the preprocessing: recompute post-baseline features per trial; add ICA / ASR artefact removal.
3. Re-extract features from the epoched `.set` files: 2 s sliding windows, differential entropy in finer bands,
   1 Hz log-spectra, 1/f slope, Riemannian tangent-space covariance features, and envelope tracking (mTRF / CCA
   with each clip's loudness envelope).
4. Models for the richer data: SVM / LDA / CatBoost on DE + Riemannian features; EEGNet or ShallowConvNet once
   windowing gives thousands of samples.
5. If four classes stay weak: pairwise tasks, regression on the continuous psychoacoustic metrics, or EEG + rating
   if the problem statement allows behavioural input.
6. More data: more listeners, repeated presentations, longer clips.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `EEG_DATA_PATH` | `data/Result05_BandPower_Final_Results_with_Rating.xlsx` | Workbook location |
| `EEG_ARTIFACTS_DIR` | `backend/artifacts` | Where models and the benchmark are stored |
| `EEG_N_JOBS` | cores, capped at 4 | Worker processes for cross-validation; `-1` uses every core |
| `OMP_NUM_THREADS` etc. | `2` | BLAS threads per process. Importing `eeg_cluster` sets this (and the OpenBLAS / MKL / NumExpr / vecLib equivalents) before NumPy loads; anything you set yourself is kept |
| `EEG_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed origins for the dev server |
| `EEG_FRONTEND_DIST` | `frontend/dist` | Built frontend served at `/` |

Both defaults trade a little speed for fitting on an ordinary laptop. Cross-validation runs one worker process per
job, and each worker re-imports NumPy, SciPy and scikit-learn (150–250 MB apiece), so one worker per core needs
several GB before any model is fitted. On a machine with cores to spare and RAM free, `EEG_N_JOBS=-1` is faster.

## Troubleshooting

* **`xgboost` download is very large on Linux**: install `xgboost-cpu` instead (same import name). Any of
  `xgboost`, `lightgbm`, `catboost` can be left out; those models are then shown as unavailable.
* **Model will not load after upgrading scikit-learn**: the server retrains the default model automatically; retrain
  others from the Train page.
* **Port 8000 is busy**: `PORT=8010 ./start.sh`, `set PORT=8010 && start.bat`, or `uvicorn app.main:app --port 8010`.
* **Training is slow**: raise `EEG_N_JOBS` (`-1` for every core) if the machine has RAM to spare; boosting models and
  the ensemble take minutes on two cores.
* **`OpenBLAS error: Memory allocation still failed after 10 retries`, or `MemoryError` while cross-validating**: too
  many threads or worker processes for the free RAM. The defaults above already guard against this, so if you see it,
  something in the environment is overriding them — lower `EEG_N_JOBS`, or set `OMP_NUM_THREADS=1` and
  `OPENBLAS_NUM_THREADS=1`, and close other heavy applications.

## Data

The workbook in `data/` is the project's pre-processed EEG (Welch band power, 13 listeners, Emotiv EPOC X). Check
with your supervisor before publishing it in a public repository.
# EEG-Psychoacoustic-Cluster-Decoder
