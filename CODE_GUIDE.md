# Code guide

A file-by-file walkthrough of the EEG Psychoacoustic Cluster Decoder: what each file holds, what it
depends on, and what the important lines actually do.

[README.md](README.md) explains *what the project is* and how to run it. This document explains
*how the code works*. Every reference is written as `path:line`, so `backend/eeg_cluster/data.py:29`
is line 29 of that file.

---

## Contents

- [How to read this](#how-to-read-this)
- [Dependency map](#dependency-map)
- [Backend — the `eeg_cluster` package](#backend--the-eeg_cluster-package)
  - [`config.py`](#eeg_clusterconfigpy--paths-constants-and-resource-limits)
  - [`__init__.py`](#eeg_cluster__init__py--the-blas-thread-guard)
  - [`data.py`](#eeg_clusterdatapy--loading-the-workbook-and-auditing-it)
  - [`features.py`](#eeg_clusterfeaturespy--turning-band-powers-into-model-inputs)
  - [`validation.py`](#eeg_clustervalidationpy--leak-free-cross-validation)
  - [`models.py`](#eeg_clustermodelspy--the-model-zoo)
  - [`training.py`](#eeg_clustertrainingpy--train-evaluate-save-load-activate)
  - [`inference.py`](#eeg_clusterinferencepy--parsing-uploaded-files)
  - [`analysis.py`](#eeg_clusteranalysispy--exploratory-analysis-as-json)
  - [`benchmark.py`](#eeg_clusterbenchmarkpy--the-full-research-benchmark)
- [Backend — the FastAPI app](#backend--the-fastapi-app)
- [Backend — scripts and tests](#backend--scripts-and-tests)
- [Frontend](#frontend)
- [Build and deployment files](#build-and-deployment-files)
- [Three traced paths](#three-traced-paths)

---

## How to read this

The project has one rule that explains most of its design decisions:

> **The listener dominates the EEG signal, and the label is hidden in the spreadsheet.**

Almost every non-obvious line exists to stop one of two things leaking into a score: the *listener's*
identity, or the *label* itself. When a line looks over-careful, that is usually why, and the guide
says so at that line.

A second thing worth knowing before reading any of it: the **unit of analysis is a trial** — one
listener hearing one clip. The workbook stores one row per listener × clip × *channel* (3640 rows);
the code pivots that to 260 trial rows almost immediately, in `to_wide` (`data.py:47`). Wherever you
see "wide", it means that 260-row table.

---

## Dependency map

Arrows point from a module to what it imports. Nothing points backwards — the package is acyclic,
with one deliberate exception noted below.

```
config.py          (no project imports — the root of the tree)
   ^
   +-- data.py          -> config
   +-- features.py      -> config
   +-- validation.py    -> config
   +-- models.py        -> config            [+ validation, imported *inside* functions]
   +-- inference.py     -> config, features
   +-- analysis.py      -> config, data, features
   +-- training.py      -> config, data, features, models, validation
   +-- benchmark.py     -> config, data, features, models, validation

app/state.py       -> eeg_cluster.{analysis, config, data}
app/jobs.py        -> (standard library only)
app/routers/data.py    -> eeg_cluster.{analysis, benchmark, training} + app.state
app/routers/models.py  -> eeg_cluster.{benchmark, features, models, training} + app.{state, jobs}
app/routers/predict.py -> eeg_cluster.{config, inference, training} + app.state
app/main.py        -> eeg_cluster.{config, training} + app.{state, routers}
```

**The one cycle, and why it is safe.** `models.py` needs `tune` and `proba` from `validation.py`, but
`validation.py` must not import `models.py`. The import is therefore made *inside* the functions that
need it — `models.py:162` and `models.py:180` — not at module top. The comment at `models.py:162`
says "local import avoids a cycle". If you ever move these to the top of the file, the package stops
importing.

**Third-party dependencies**, from `backend/requirements.txt`:

| Library | Used for | Where |
|---|---|---|
| `pandas`, `numpy` | every table and array | everywhere |
| `openpyxl` | reading `.xlsx` | pulled in by `pd.read_excel` in `data.py`, `inference.py` |
| `scipy` | Friedman/chi-square tests, binomial maths, Hungarian algorithm | `validation.py`, `analysis.py`, `data.py:126` |
| `scikit-learn` | models, pipelines, CV splitters, metrics | `models.py`, `validation.py` |
| `joblib` | parallel folds, model serialisation | `validation.py:17`, `training.py:18` |
| `xgboost`, `lightgbm`, `catboost` | three boosting models | `models.py:56-71`, imported lazily |
| `fastapi`, `uvicorn`, `pydantic` | the REST API | `app/` |
| `python-multipart` | file uploads | required by `POST /api/predict` |

The three boosting libraries are **optional**. Each is imported inside a factory function
(`models.py:56`, `:62`, `:68`) rather than at module top, so a missing library does not break the
import; `is_available` (`models.py:187`) then reports the model as unavailable and the UI greys it
out.

---

## Backend — the `eeg_cluster` package

### `eeg_cluster/config.py` — paths, constants and resource limits

58 lines, no project imports. Every other module reads its constants from here.

**Paths (`:11-21`).** `BACKEND_DIR` is derived from `__file__` (`:11`), so the package works wherever
the repository is checked out. Each path can be overridden by an environment variable — `DATA_PATH`
(`:14`), `ARTIFACTS_DIR` (`:16`), `FRONTEND_DIST` (`:20`) — which is what makes the Docker build and
the test suite able to point at different folders without editing code.

**`SEED = 0` (`:23`).** Passed into every estimator and splitter that takes a `random_state`. One
constant, so a rerun reproduces a run.

**Domain constants (`:25-36`).**
- `BANDS` (`:25`) — the five frequency bands, lower-case; the canonical spelling used in column names.
- `CHANNELS` (`:27`) — the 14 Emotiv EPOC X electrodes. **The order matters**: it is left hemisphere
  front-to-back, then right hemisphere back-to-front, and the scalp map in the frontend relies on it.
- `PAIRS` (`:28`) — the 7 left/right electrode pairs, used for hemispheric asymmetry features.
- `REGIONS` (`:29`) — electrodes grouped into frontal/temporal/parietal/occipital, for regional means.
- `CHANCE` (`:36`) — computed as `1/len(CLUSTERS)`, not hard-coded as `0.25`.

**`DEFAULT_MAX_JOBS = 4` and `n_jobs()` (`:44`, `:47`).** How many worker *processes* cross-validation
may spawn. `EEG_N_JOBS` wins if set (`:56`); otherwise the core count is capped at 4 (`:58`). Each
joblib worker is a fresh interpreter that re-imports NumPy, SciPy and scikit-learn — 150–250 MB each —
so an uncapped default exhausts RAM on an ordinary laptop long before it runs out of cores. The
comment block at `:39-43` records that reasoning.

### `eeg_cluster/__init__.py` — the BLAS thread guard

41 lines. Holds `__version__` (`:20`) and one function that runs at import time.

**`_cap_blas_threads()` (`:23`, called at `:41`).** Sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`,
`MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` to `2` via `setdefault` (`:36-38`).

Two details make this work, and both are easy to break:

1. **It must run before NumPy is first imported.** OpenBLAS allocates a private buffer per thread,
   sized from the machine's core count, at load time. On a 12-core machine with little free RAM that
   allocation fails outright with `OpenBLAS error: Memory allocation still failed after 10 retries`.
   Once NumPy is loaded the variables have no effect. The package `__init__` is the one chokepoint
   every entry point crosses first — the API (`app/main.py:21`), the CLI scripts, and the tests (via
   `conftest.py:19`) — which is why the code lives here and not in `config.py`.
2. **`setdefault`, not assignment.** Anything you set yourself is kept, so `OMP_NUM_THREADS=8 uvicorn …`
   still wins.

### `eeg_cluster/data.py` — loading the workbook and auditing it

134 lines. Imports `config`. Everything downstream starts from `load_dataset`.

**`load_long` (`:22`)** reads the `Sound_Results` sheet into one row per listener × clip × channel.
- `:25` parses `"Subject 01"` → `1` with a case-insensitive regex that tolerates zero padding.
- `:28` parses `"Epoch_7"` → `7`, kept as `order`: the position at which the clip was played.
- **`:29` is the single most important line in the file:** `s["cluster"] = s["Clip"] // 10`. The
  label is the first digit of the clip code. This is also why `Clip` must never reach a model — it
  *is* the answer. The audit flags this at `:122`.
- `:30-31` drops `Sound_Results`' own `Rating` column because it is entirely empty, then `:32-36`
  merges the real ratings from the separate `Ratings` sheet. `validate="many_to_one"` (`:36`) makes
  pandas raise if that assumption is ever violated, rather than silently duplicating rows.

**`to_wide` (`:47`)** pivots 3640 channel rows into 260 trial rows.
- `:49` takes every column that is *not* metadata as a value column, so new measurements carry through
  automatically.
- `:50-51` pivot, then flatten the resulting MultiIndex to flat `<channel>_<feature>` names.
- `:55` computes `clip_idx` — each clip's rank 1–5 *within* its cluster. This is what makes the
  leave-clips-out scheme possible: holding out `clip_idx == 3` removes one clip of every cluster.
- `:56` builds `trial_id` such as `S01_C35`, the stable key used by the API and the frontend.

**`Dataset` (`:60`)** is a dataclass bundling `long`, `wide`, `baselines` and the untouched
`raw_sheets`. The `y` and `subjects` properties (`:67`, `:71`) exist so callers never re-derive labels
by hand.

**`load_dataset` (`:77`)** is wrapped in `@lru_cache(maxsize=4)` (`:76`) — the workbook is parsed once
per process, not per request. `:79-80` raises a message naming `EEG_DATA_PATH` rather than letting a
bare `FileNotFoundError` escape.

**`audit` (`:86`)** returns the list of checks shown on the Data audit page. Each entry is a dict with
`id`, `ok`, `title`, `detail` and an optional `severity`. The two that change what the models may use:

- **`postec_constant` (`:108`)** — the `PostEC_*` columns are one constant per listener × channel,
  identical across all 20 trials. `:113` proves *why* by checking they equal
  `10*log10(post-EC / pre-EC baseline)`. They carry no trial information, only listener identity, so
  they are excluded. The detail text calls it a preprocessing bug.
- **`label_leak` (`:122`)** — `Clip` and `Epoch` contain the label; hard-coded `ok=False` because it is
  a statement about the data, not a computed test.

`:126-133` runs a chi-square test of cluster against block, plus a check that no playback position
always holds the same clip, to confirm presentation order was randomised.

### `eeg_cluster/features.py` — turning band powers into model inputs

116 lines. Imports `config`. The module docstring (`:1-6`) states the constraint that shapes it: every
feature is computed **per trial**, so a trained model can score a single new trial alone. The one
exception is per-subject z-scoring, which is research-only.

**`ensure_relative` (`:24`)** guarantees `<ch>_Rel<Band>` columns exist and returns `(table, how)` so
the caller can warn the user about the method used.
- `:28-29` if the file already supplies them, use them and report `"provided"`.
- `:32-36` otherwise divide by `<ch>_TotalPower` when present, else by the sum of the five bands —
  recording the fallback in `how`. That string becomes the warning the Predict page shows. In this
  dataset the bands sum to about 1.024 × `TotalPower`, so the fallback shifts results very slightly.

**`engineer` (`:42`)** returns a dict of named feature blocks, each a DataFrame:

| Block | Line | What it is |
|---|---|---|
| `abspow` | `:46` | raw band power, 70 columns |
| `logpow` | `:47` | `log10` of it |
| `relpow` | `:48` | band ÷ total power — **the best-performing representation** |
| `logrel` | `:49` | `log10` of relative power |
| `logtotal` | `:51` | per-channel total power, only if available |
| `base_EC_dB`, `base_EO_dB` | `:52-56` | baseline-referenced dB, only if available |
| `ratios` | `:57-65` | θ/β, α/β, θ/α, β/(α+θ), (δ+θ)/(β+γ), all log10 |
| `asym` | `:66` | right − left log power for the 7 `PAIRS` |
| `region` | `:68` | mean log power per region × band |

Blocks are built conditionally (`:50`, `:54`) so an upload missing optional columns still works.

**`subject_zscore` (`:73`)** standardises each feature within a listener. The docstring (`:74-77`) is
careful about a subtle point: in leave-one-subject-out this touches only the held-out listener's own
*unlabelled* trials, so it is leak-free — but it is **transductive**, because a new listener must
contribute a batch of trials before any can be scored. `:80` guards against divide-by-zero with
`.replace(0, 1.0)`.

**`FEATURE_SETS` (`:92`)** registers the four deployable sets, each a frozen `FeatureSet` dataclass
(`:83`) carrying a `build` lambda. The `deployable` flag (`:89`) is what lets `train_model` refuse a
set that needs per-subject normalisation (`training.py:46`). `build_features` (`:113`) is the single
entry point, raising a `KeyError` that lists the valid options (`:115`).

### `eeg_cluster/validation.py` — leak-free cross-validation

185 lines. Imports `config` only. **This is the file that makes the numbers trustworthy**; the
docstring (`:1-10`) defines the three schemes.

**`make_splits` (`:29`)** returns a list of repeats, each a list of `(train_idx, test_idx)`:
- `:34` **`loso`** — 13 folds, one per listener. The primary metric: *does this work on a new listener?*
- `:36` **`lco`** — 5 folds on `clip_idx`, holding out one clip of every cluster: *new sounds?*
- `:38` **`skf`** — stratified 10-fold on trials. Most optimistic; listeners and clips are both seen
  in training.

**`inner_splits` (`:42`)** builds the *inner* folds used for hyper-parameter tuning. These are
group-aware too — `GroupKFold` on subject for `loso` (`:45`), held-out clips for `lco` (`:47-48`).
Tuning on random inner folds while testing on listener-held-out outer folds would leak listener
identity into the chosen hyper-parameters, which is exactly the mistake the benchmark quantifies.

**`proba` (`:52`)** gives every model a uniform probability interface. SVC has no `predict_proba`, so
`:56-60` softmaxes the decision function. Note the honest caveat, repeated in the README: for SVMs
these are **not calibrated probabilities**, just normalised scores. `:57-58` handles the binary case
where the decision function returns one column.

**`tune` (`:63`)** fits a model, choosing hyper-parameters by inner CV.
- `:65-67` models flagged `accepts_meta` (the ensemble) tune their own members with the same inner
  folds, by being handed `meta` and `scheme`.
- `:69-70` otherwise `GridSearchCV` over `inner_splits`, with `n_jobs=1` because parallelism already
  happens one level up at the fold level — nesting both would spawn workers multiplicatively.
  `error_score="raise"` means a broken configuration fails loudly instead of scoring `NaN`.

**`evaluate` (`:96`)** is the core loop. `:104` builds one task per fold, `:105` runs them through
`_parallel`, and `:108-115` reassembles out-of-fold probabilities so **every trial is predicted exactly
once, by a model that never saw it**. Accuracy is then pooled over all 260 predictions (`:115`) rather
than averaged across folds — with 13 unequal folds those differ.

**`_parallel` (`:81`)** wraps joblib so progress can be streamed. `:87` uses `return_as="generator"`
(joblib ≥ 1.3) to report fold-by-fold; `:90-93` falls back to a blocking call on older versions. This
is what drives the live progress bar on the Train page.

**`balanced_assign` (`:119`)** is design-aware decoding: every listener heard exactly 5 clips per
cluster, so labels can be assigned per listener by the Hungarian algorithm maximising total
log-probability (`:131`, `scipy.optimize.linear_sum_assignment`) instead of independent argmax. `:128-130`
falls back to plain argmax when a listener's design is incomplete. Reported as
`balanced_assignment_accuracy` (`:178`) and clearly marked transductive in the docstring.

**Significance testing.**
- `chance_threshold` (`:136`) — the smallest accuracy beating 1/k at level α, by the binomial quantile.
  This is where the README's "30.0% for one pre-chosen model" comes from.
- `binomial_p` (`:141`) — one-sided survival function.
- `permute_within` (`:145`) — shuffles labels **within each listener** (`:151`), preserving the
  5-per-cluster design. A global shuffle would destroy that structure and give an optimistic null.
- `permutation_test` (`:160`) — LOSO accuracy against `n_perm` shuffles; `:166` uses the
  `(1 + count) / (n + 1)` estimator, which never returns p = 0.

**`summarise` (`:169`)** converts out-of-fold probabilities into the JSON the frontend renders:
accuracy, macro-F1, balanced-assignment accuracy, confusion matrix, per-listener accuracy and
per-class recall.

### `eeg_cluster/models.py` — the model zoo

215 lines. Imports `config`; imports `validation` *inside functions* (`:162`, `:180`) to avoid the cycle.

**Version shims.** `_SK_VERSION` (`:28`) parses the scikit-learn version so `_l1_logreg` (`:31`) can
pick the right spelling of the L1 penalty — scikit-learn ≥ 1.8 deprecates `penalty` in favour of
`l1_ratio` (`:33-35`). This is why the project survives a scikit-learn upgrade.

**`ZeroBased` (`:38`)** is a small adapter: XGBoost demands labels `0..K-1`, while this project's
labels are `1..4`. `:46` maps them with `np.searchsorted` and `:53` maps them back.

**Lazy factories (`:56`, `:62`, `:68`)** import xgboost / lightgbm / catboost only when called.
All three are configured with single-threaded settings — `n_jobs=1`, `thread_count=1` — for the same
reason `tune` uses `n_jobs=1`: parallelism belongs at the fold level. `allow_writing_files=False`
(`:71`) stops CatBoost littering the working directory.

**`MODEL_SPECS` (`:92`)** is the registry: 18 `ModelSpec` records (`:78`), each with a `key`, display
`name`, `family`, a `factory` lambda, a hyper-parameter `grid`, a human `description` and an optional
`optional_dependency`. Those descriptions are what the Train page shows under each model — the UI
never hard-codes them.

Nearly every spec wraps its classifier in a `Pipeline` beginning with `_sc()` (`:74`), a
`StandardScaler`. That matters: because scaling lives *inside* the pipeline, it is refitted on the
training fold only, so test-fold statistics never leak. The same is true of PCA (`:114`, `:117`) and
`SelectKBest` (`:120`) — feature selection happens inside the folds, and the benchmark separately
measures how much accuracy you gain by cheating on this.

**`SoftVoteEnsemble` (`:150`)** averages member probabilities. `accepts_meta = True` (`:156`) is the
flag `tune` checks at `validation.py:65`. `fit` (`:161`) tunes each of the five `ENSEMBLE_MEMBERS`
(`:147`) with the same group-aware folds (`:168`), falling back to stratified 3-fold when no `meta` is
supplied (`:170`). This is the active model in the shipped app, at 35.4% LOSO.

**`is_available` (`:187`)** uses `importlib.util.find_spec` to check an optional library without
importing it; for `"ensemble"` it checks every member (`:190`). `all_model_options` (`:195`) is the
payload behind `GET /api/models/options`, stringifying grid values (`:201`) so they survive JSON.

### `eeg_cluster/training.py` — train, evaluate, save, load, activate

188 lines. The orchestration layer: imports `config`, `data`, `features`, `models`, `validation`.

**`train_model` (`:41`)** is the whole pipeline.
- `:46-47` refuses a non-deployable feature set up front.
- `:54-55` pre-counts folds so progress can be a true fraction.
- `:67-70` defines the per-fold callback. The `base=base, scheme=scheme` default arguments are
  deliberate: without them the closure would capture the loop variables by reference and every fold
  would report the last scheme's name.
- `:72` evaluates with nested CV; `:74` summarises.
- `:75` records *which* hyper-parameters won across folds, as a `Counter` of JSON strings — so the
  model card shows the spread, not just one fold's pick.
- `:77-81` for LOSO only, stores the honest out-of-fold prediction for **every trial**. This is what
  the Trials page displays.
- `:84` refits on all 260 trials for the deployable model.
- `:88` builds `model_id` as `<model>__<features>__<UTC timestamp>`.
- `:89-97` assembles the card: metrics, chosen parameters, per-trial out-of-fold predictions, timing,
  and the **library versions** (`:95-96`) that produced it.
- `:101-102` `joblib.dump`s the estimator together with `feature_names` and `sklearn_version`.

Storing `feature_names` is what makes `predict_proba` (`:183`) safe: `:186` reindexes the incoming
columns to the exact training order, so a differently ordered upload cannot silently scramble features.

**`load_model` (`:130`)** caches in `_cache` (`:30`) and converts any unpickling failure into
`ModelLoadError` (`:138-139`) — typically a scikit-learn version mismatch.

**`ensure_active_model` (`:169`)** runs at server startup. `:175` checks the stored
`sklearn_version` matches the running one and, if not, falls through to `:179` and retrains the
default RBF-SVM. That is why the app recovers by itself after a library upgrade.

**`delete_model` (`:144`)** refuses to delete the active model (`:145-146`) — the `409` the API returns.

### `eeg_cluster/inference.py` — parsing uploaded files

159 lines. Imports `config` and `features`. Everything here is defensive: the input is a file from a
user, so each failure must produce a message that says how to fix it.

**`_read` (`:31`)** dispatches on extension; `:36` prefers a `Sound_Results` sheet in an Excel file but
falls back to the first sheet.

**`_canon` (`:44`)** normalises column spellings — bands to lower case, known metadata to canonical
form via the `known` map (`:47-49`), `RelAlpha`-style names reassembled at `:57-58`. This is why
`TotalPower`, `total_power` and `Total Power` all work.

**`_wide_from_long` (`:64`)** pivots the long layout.
- `:69-73` upper-cases channel names and drops unknown ones **with a warning** rather than failing.
- `:74-79` synthesises `trial_id` from the first workable key combination, stripping a trailing
  `.set` left over from EEGLAB filenames (`:78`).
- `:81-83` rejects duplicated trial × channel rows, which would otherwise be silently averaged.
- `:89-90` preserves the original row order, so results come back in the order the user supplied.

**`parse_upload` (`:108`)** is the entry point.
- `:114-119` picks the layout by whether a `Channel` column exists.
- `:122-126` checks all 70 channel × band values are present and names up to six missing ones in the
  error — the message you saw as the `422` response.
- `:127-133` coerces to numeric, rejects missing values naming the offending trials, and rejects
  non-positive values because these must be power, not dB.
- `:139-142` derives the truth column from `cluster` if present, else `Clip // 10` — the same rule as
  `data.py:29`.
- `:150-151` warns when only some trials carry labels.

### `eeg_cluster/analysis.py` — exploratory analysis as JSON

202 lines. Imports `config`, `data`, `features`. Every function returns plain JSON-serialisable dicts;
no plotting happens server-side, because the frontend draws its own SVG.

- **`_f` (`:18`)** rounds floats for transport.
- **`overview` (`:22`)**, **`ratings` (`:35`)** — dataset summary; rating agreement.
- **`_eta2` (`:51`) / `variance_decomposition` (`:57`)** — the share of each feature's variance
  explained by listener versus cluster. This produces the headline "64% listener, 1.1% cluster".
- **`friedman` (`:69`)** — a Friedman test per feature with FDR correction; also builds the
  channel × band map the Overview scalp plot renders.
- **`pca` (`:104`)**, **`correlation` (`:133`)**, **`channels` (`:145`)**, **`distributions` (`:164`)**,
  **`presentation_order` (`:176`)** — the remaining Exploration sections.
- **`trial_profile` (`:184`)** — one trial's band powers, behind `GET /api/trials/{trial_id}`.
- **`full_eda` (`:199`)** — runs them all; cached once per process by `app/state.py:23`.

### `eeg_cluster/benchmark.py` — the full research benchmark

264 lines, dominated by `run_benchmark` (`:61`). This regenerates `artifacts/benchmark.json`, the
precomputed file the Model benchmark page reads. It is **not** run by the server — only by
`scripts/benchmark.py`, because the full protocol takes ~30 minutes on two cores.

`BlockSelect` (`:41`) is a transformer that picks one feature block inside a pipeline, so feature-set
ablation is tuned inside the folds like any other hyper-parameter. `_fast_models` (`:55`) is the
reduced set used by `--quick`.

Besides scoring every model, the benchmark deliberately **measures the leaks**: row-level splitting
(treating each channel row as a sample), feature selection on the full data, and quoting the best of
many configurations. Those rows are what the "how leaky evaluation inflates accuracy" section of the
page shows.

`save_benchmark` (`:258`) / `load_benchmark` (`:263`) are the file I/O; `load_benchmark` returns
`None` when the file is absent, which is why the API can serve a dashboard without it.

---

## Backend — the FastAPI app

### `app/main.py` — application wiring

89 lines.

- `:13-14` silences warnings **before** the scientific stack is imported, which is why these two lines
  sit above the imports and carry `# noqa: E402` markers.
- **`lifespan` (`:31`)** runs once at startup: load the dataset (`:35`), precompute the EDA (`:36`),
  and ensure a usable model exists (`:37`). This is why the first request is fast and why boot takes a
  few seconds.
- `:46-48` CORS, read from `EEG_CORS_ORIGINS`, defaulting to the Vite dev server's two origins.
- `:50-52` mounts the three routers.
- **`/api/health` (`:55`)** reports status, active model and whether the frontend is built.
- `:72-73` mounts `/assets` as static files **only if the directory exists**, so an unbuilt frontend
  does not crash the server.
- **`spa` (`:80`)** is the catch-all that makes client-side routing work. `:81-82` returns 404 for
  unknown `/api/` paths rather than serving HTML. `:83-85` serves a real file if one matches —
  including the `FRONTEND_DIST.resolve() in f.parents` check, which blocks path traversal. `:86-88`
  otherwise returns `index.html`, so a deep link like `/trials` loads the app. `:89` falls back to the
  helpful "backend is running, frontend not built" page defined at `:64`.

### `app/state.py` — shared cached state

45 lines. `dataset()` (`:17`) takes a lock (`:14`, `:18`) because the first call parses the workbook and
concurrent startup requests must not duplicate that work. `eda()` (`:23`) and `audit_checks()` (`:28`)
are `lru_cache(maxsize=1)` — computed once per process.

`training_fingerprints` (`:37`) hashes every training trial's 70 band powers, rounded to 3 decimals
(`:33`), into a `hash → trial_id` map. `match_training_trial` (`:44`) is how an upload gets flagged
**"in-sample"** on the Predict page: that is the mechanism behind the warning that 20 of 20 uploaded
trials were part of training and the honest number is the LOSO score instead.

### `app/jobs.py` — the background job queue

78 lines, standard library only. `JobManager` (`:37`) holds a `ThreadPoolExecutor` with **one** worker
(`:38-39`), so training runs never overlap and never compete for the same cores.

`Job` (`:17`) carries `status`, `progress`, `message`, `log`, `result` and `error`. `public()` (`:31`)
trims the log to the last 50 lines before sending it (`:33`). In `submit` (`:43`), the nested
`progress` closure clamps the fraction to `[0,1]` and appends to the log only when the message
actually changed (`:51`) — which keeps the Train page's log readable across 13 folds. `run` (`:54`)
catches every exception (`:59`) and records it on the job (`:60-61`) rather than killing the worker
thread.

The docstring (`:1-4`) is explicit that jobs live in memory and do not survive restart — but trained
models are on disk, so nothing important is lost.

### `app/routers/` — the three routers

All mount under `/api` and translate domain exceptions into HTTP status codes.

**`data.py`** (104 lines) — `_headline` (`:17`) assembles the Overview numbers; `overview` (`:47`),
`eda_all` (`:58`) and `eda_section` (`:63`, 404 on an unknown section). `_oof_index` (`:69`) joins the
active model's stored out-of-fold predictions onto the trial table, which is what makes `/api/trials`
(`:81`, optional `subject` filter) able to show an honest prediction per trial.

**`models.py`** (109 lines) — `TrainRequest` (`:19`) is the pydantic body for `POST /api/train`. The
endpoint (`:70`) returns **202 Accepted** (`:69`) because training is asynchronous: it submits to the
job queue and returns a job id immediately. `activate` (`:50`) and `remove` (`:59`) wrap the training
functions, turning the "cannot delete the active model" `ValueError` into a 409. `/jobs` (`:92`) and
`/jobs/{job_id}` (`:97`) are what the frontend polls every 800 ms.

**`predict.py`** (131 lines) — `_model_id` (`:23`) resolves the requested or active model. `_score`
(`:30`) is the shared core: it predicts, scores against the truth column when present, and calls
`match_training_trial` to flag in-sample trials. `POST /predict` (`:63`) takes the multipart upload;
`POST /predict/json` (`:88`) takes the structured body typed by `TrialIn` (`:75`) and `PredictJSON`
(`:82`). `/predict/template` (`:113`) streams a blank CSV, and `/samples/{name}` (`:127`) serves the
two example files.

---

## Backend — scripts and tests

**`scripts/train.py`** (54 lines) — the CLI mirror of the Train page: `--model`, `--features`,
`--schemes`, `--activate`, `--list`. `:17` inserts the backend directory on `sys.path` so the script
runs as `python -m scripts.train` from `backend/`.

**`scripts/benchmark.py`** (32 lines) — regenerates `artifacts/benchmark.json`; `--quick` runs the
reduced model set.

**`tests/`** — 32 tests, ~18 s.

`conftest.py` is the important one. `:9` points `EEG_ARTIFACTS_DIR` at a fresh temporary directory
**before** anything imports the package — note it runs above the `import pytest` at `:13`, which is
what the `# noqa: E402` markers are for — so tests can train and activate models without touching
your real artifacts. `:10` sets `EEG_N_JOBS=2`, `:11` puts `backend/` on `sys.path`. The
session-scoped `ds` fixture (`:18-20`) parses the workbook once for the whole run.

| File | Tests | Covers |
|---|---|---|
| `test_data.py` | 5 | loading, the 3640 → 260 pivot, balanced labels, ratings merge, the audit checks |
| `test_validation.py` | 8 | **the leakage guarantees** — see below |
| `test_features_inference.py` | 7 | feature shapes per set; both upload layouts; rejection of missing channels and non-positive power; that deployable sets exclude per-subject normalisation |
| `test_api.py` | 7 | the endpoints end-to-end through `TestClient`, including that `/api/trials` returns real out-of-fold predictions (`:28`), that an in-sample upload is flagged (`:33`), and the full train → activate → delete cycle (`:55`) |

`test_validation.py` is the suite worth keeping green above all others: it is the executable form of
the claim that the headline accuracy is honest. Its three structural tests are
`test_every_trial_tested_once` (`:12`), `test_loso_never_shares_subjects` (`:20`) and
`test_lco_never_shares_clips` (`:25`). It also pins behaviour that would otherwise drift silently:
`test_reference_result_reproduces` (`:45`) and `test_shuffled_labels_are_at_chance` (`:52`) — if
shuffled labels ever scored above chance, something would be leaking.

---

## Frontend

React 19 + TypeScript, built by Vite 7. React Router for navigation. **No chart library** — every
visualisation is hand-written SVG, which is why the dependency list is four packages.

```
src/
  main.tsx          mounts <App> inside BrowserRouter
  App.tsx           shell: sidebar, routes, active-model context
  api.ts            typed fetch wrapper + response interfaces
  hooks.ts          useApi, useMeasure
  theme.ts          colour, scales, formatting
  styles.css        all styling (988 lines, no CSS framework)
  components/       charts.tsx, Marks.tsx, Plate.tsx, Tooltip.tsx
  pages/            one file per route
```

### `src/api.ts` (177 lines)

`ApiError` (`:3`) carries the HTTP status. `request` (`:11`) unwraps FastAPI's `{"detail": ...}` body
(`:16-17`) so the UI shows the backend's own helpful message — that is how the "missing 70 of the 70
channel × band values" text reaches the screen. `:18-20` tolerates a non-JSON error body.

`api` (`:26`) exposes `get`/`post`/`del`. The `post` helper (`:28`) deliberately omits the
`Content-Type` header for `FormData` (`:31`) so the browser can set the multipart boundary itself —
setting it manually is a classic upload bug.

`:39-177` are interfaces mirroring the backend's JSON. They are the contract between the two halves:
if you change a response shape in `app/routers/`, change it here and `npm run typecheck` will point at
every page that needs updating.

### `src/hooks.ts` (44 lines)

`useApi` (`:5`) is the fetch-on-mount hook used by every page. The `alive` flag (`:12`, `:20-22`)
prevents a state update after unmount when you navigate away mid-request. `tick` (`:9`, `:24`) is the
`reload()` mechanism — the Train page calls it after a job finishes so the model list refreshes.

`useMeasure` (`:29`) reports an element's content width via `ResizeObserver` (`:36`), so charts lay
out at 1:1 pixel scale instead of being scaled by `viewBox` — which is what keeps axis text legible at
every window size. `:38` ignores sub-pixel changes to avoid a resize loop.

### `src/theme.ts` (61 lines)

The design rule is stated in line 1: **hue is only used for data** — cluster identity, magnitude or
status — never decoration.

- `CLUSTER_COLOR` (`:7`) is a CVD-checked categorical set, and `CLUSTER_SHAPE` (`:9`) gives each
  cluster its own marker shape so identity never depends on colour alone.
- `ramp` (`:38`) builds an interpolator; `seq` (`:45`) is the single-hue sequential scale for
  magnitudes and `div` (`:49`) the blue↔grey↔red diverging scale for signed values, used by the scalp map.
- `textOn` (`:51`) computes relative luminance (`:52-56`) and returns ink or white, so labels stay
  readable on any cell colour.
- `pct` (`:60`) and `fmt` (`:61`) render `–` for null or non-finite values rather than `NaN%`.

### `src/components/`

**`charts.tsx`** (508 lines) — the visualisation toolkit. `lin` (`:10`) is a linear scale; `niceTicks`
(`:12`) picks round tick values from a 1/2/5/10 progression. Exports: `ScalpMap` (`:31`), `Heatmap`
(`:67`), `DotPlot` (`:115`), `Bars` (`:178`), `HBars` (`:234`), `Histogram` (`:296`), `Scatter`
(`:347`), `LogStrip` (`:393`), `LineChart` (`:445`), `ProbBar` (`:483`), `ConfusionMatrix` (`:501`).

`ScalpMap` is worth reading as the model for the rest: `ELECTRODES` (`:25`) holds normalised
coordinates in a unit circle; `P` (`:37`) maps them to SVG space; `:42-44` draw the nose and ears that
make orientation obvious; each electrode group (`:53-58`) is `tabIndex={0}` (`:54`) so it is keyboard
reachable and carries a tooltip. `:40` gives the whole figure `role="img"` with an `aria-label`, and
`:41` a `<title>` element. `:57` uses `textOn(fill)` so the electrode label stays readable whatever
colour the cell takes.

**`Marks.tsx`** (72 lines) — `Marker` (`:6`) draws the four shapes as SVG paths. `ClusterBadge` (`:25`)
pairs glyph with label; `Status` (`:47`) renders tick/cross/warning/info icons with `currentColor`, so
correctness is never signalled by colour alone.

**`Plate.tsx`** (26 lines) — the figure container: `Plate` (`:3`) plus the shared `Loading` (`:15`) and
`ErrorNote` (`:19`) states. `ErrorNote` takes a `hint` prop, which is how the Predict page adds
"check the column names against the accepted layouts" beneath the backend's message.

**`Tooltip.tsx`** (45 lines) — one tooltip for the whole app via context (`:8`), rather than one per
mark. `useTipProps` (`:34`) returns the handler props every chart mark spreads onto itself, binding
both mouse and focus events so tooltips work from the keyboard.

### `src/App.tsx` (105 lines)

`NAV` (`:17`) is the single source of truth for the sidebar. `ModelsContext` (`:29`) shares the model
list and a `reloadModels` callback, so the Train page can refresh the sidebar's active-model footer
after activating a model. `Brand` (`:32`) is the inline SVG logo — four dots in the cluster colours.
`ScrollTop` (`:51`) resets scroll on navigation. `:89-99` are the routes, ending in a catch-all (`:98`)
for unknown paths.

### `src/pages/`

| Page | Lines | Reads | Notes |
|---|---|---|---|
| `Overview.tsx` | 156 | `/api/overview`, `/api/eda/friedman`, `/api/benchmark` | The hero question plus the interactive scalp map; `bestModel` (`:13`) picks the best model for a feature set |
| `DataAudit.tsx` | 172 | `/api/overview` | Renders the audit checks, including the `PostEC_*` bug |
| `Exploration.tsx` | 190 | `/api/eda/*` | Variance, distributions, Friedman, correlation, PCA |
| `Benchmark.tsx` | 272 | `/api/benchmark` | The largest page: all models × feature sets × schemes |
| `Train.tsx` | 226 | `/api/models/options`, `POST /api/train`, `/api/jobs/{id}` | Polls every 800 ms (`:77`), stops on `done`/`failed` (`:73-75`), clears the interval on unmount (`:59`) |
| `Predict.tsx` | 136 | `POST /api/predict` | Drag-and-drop zone (`:54-67`); `tabIndex={0}` (`:57`) plus an Enter/Space handler (`:59`) make it keyboard operable |
| `Trials.tsx` | 103 | `/api/trials`, `/api/trials/{id}` | Per-listener table with honest out-of-fold predictions |
| `Plan.tsx` | 84 | — | Static; the numbered list is a genuine priority sequence |

### `src/styles.css` (988 lines)

No framework. Tokens are defined on `:root` (`:5-30`) and the comment at `:1-3` states the colour rule
the whole file follows. Sections are marked by banner comments: shell (`:101`), plates (`:228`), hero
(`:295`), findings (`:382`), controls (`:411`), tables (`:534`), badges (`:588`), charts (`:682`),
progress and dropzone (`:739`), motion (`:902`), responsive (`:930`).

Three things worth knowing before editing:
- `:focus-visible` (`:64`) is styled globally — keyboard focus stays visible everywhere.
- `@media (prefers-reduced-motion: reduce)` (`:921`) disables the electrode entrance animation and the
  progress transition.
- The responsive breakpoints are `1080px` (`:932`, grids collapse) and `860px` (`:942`), where the
  sidebar becomes a horizontal scrolling bar (`.rail` at `:946-957`).

Headings use Instrument Sans's variable **width** axis (`font-variation-settings: "wdth" 75` at `:80`)
rather than a second typeface.

---

## Build and deployment files

| File | What it does |
|---|---|
| `frontend/vite.config.ts` | Dev server on 5173, proxying `/api` and `/report` to `127.0.0.1:8000`. Note it binds IPv6, so use `localhost:5173`, not `127.0.0.1:5173` |
| `frontend/package.json` | Four runtime dependencies; scripts `dev`, `build`, `typecheck`, `preview` |
| `frontend/tsconfig.json` | Strict TypeScript |
| `start.sh` / `start.bat` | Create the venv on first run, install, then serve. Both honour `PORT` |
| `Dockerfile` | Two stages: node builds the frontend, python serves both. Installs `libgomp1` because LightGBM and XGBoost need the OpenMP runtime, which slim images omit |
| `.gitignore` | Ignores locally trained models but keeps the shipped two and `benchmark.json` |

---

## Three traced paths

### A request for the Overview page

```
GET /                 main.py:80  spa()  -> frontend/dist/index.html
GET /api/overview     routers/data.py:47 -> _headline():17
                                         -> state.dataset():17  (cached)
                                         -> state.audit_checks():28 -> data.audit():86
GET /api/eda/friedman routers/data.py:63 -> state.eda():23 -> analysis.full_eda():199
GET /api/benchmark    routers/models.py:105 -> benchmark.load_benchmark():263
```

The page then renders the scalp map from the Friedman channel × band map.

### An uploaded file being scored

```
POST /api/predict           routers/predict.py:63
  -> inference.parse_upload():108
       _read():31            decode CSV/XLSX
       _canon():44           normalise column names
       _wide_from_long():64  pivot, if the long layout
       validation checks     :122-133  -> UploadError -> HTTP 422
       ensure_relative()     features.py:24  -> may add a warning
  -> _score():30
       training.predict_proba():183
         load_model():130          cached, raises ModelLoadError on mismatch
         build_features():113      features.py
         X[obj["feature_names"]]   :186  reorder to the training order
         validation.proba():52     softmax for SVC
       state.match_training_trial():44  -> flags in-sample trials
```

### A training job

```
POST /api/train      routers/models.py:70  -> 202 Accepted + job id
  jobs.submit()      jobs.py:88   one worker thread
    training.train_model()  training.py:41
      build_features():50
      make_model():53                models.py:206
      for each scheme:
        validation.evaluate():72     validation.py:96
          make_splits():29           the fold definitions
          _fold() per fold           tune():63 -> inner_splits():42
          _parallel():81             progress streamed back to the job
        summarise():74               validation.py:169
      tune() on all 260 trials :84   the final deployable fit
      joblib.dump + card.json  :101-103

GET /api/jobs/{id}   routers/models.py:97   polled every 800 ms by Train.tsx:73
```

---

## If you change one thing, check these

| You change | Also update |
|---|---|
| A response shape in `app/routers/` | The matching interface in `frontend/src/api.ts`, then run `npm run typecheck` |
| `CHANNELS` or `BANDS` in `config.py` | `ELECTRODES` in `charts.tsx:25`; the 70-column expectation in `inference.py:122` |
| A model in `MODEL_SPECS` | Nothing — the UI reads names, descriptions and grids from `all_model_options()` |
| Anything in `validation.py` | Run `tests/test_validation.py` first; it encodes the leakage guarantees |
| Frontend source | `npm run build`, or the backend keeps serving the old `dist/` |
