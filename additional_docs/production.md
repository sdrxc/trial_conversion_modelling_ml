# Production Package — Deep Dive

Dedicated reference for [`production/`](../production/): what each file does, how the modules wire together, the train/inference contract, and the design choices behind the package vs the notebook.

> Companion to [docs.md](docs.md) (which covers the notebook end-to-end). This doc focuses on the deployable artifact.

---

## 1. Layout & Responsibility Map

```
production/
├── Dockerfile                      # python:3.11-slim, non-root user, libgomp for LGBM
├── requirements.txt                # pinned runtime deps
├── pyproject.toml / setup.cfg      # console_scripts: trial-train, trial-predict
├── config/
│   └── config.yaml                 # ALL knobs: paths, lexicons, TF-IDF, CV, model, artifacts
├── scripts/
│   ├── train.py                    # Click CLI → trainer.train + save_artifacts
│   └── predict.py                  # Click CLI → predictor.predict
├── src/trial_conversion/
│   ├── config.py                   # YAML loader + typed Config dataclass
│   ├── data/loader.py              # CSV ingest + schema validation
│   ├── features/
│   │   ├── engineering.py          # master join + date/activation/community FE
│   │   ├── support_features.py     # flags, bins, interactions
│   │   └── text_features.py        # lexicon counts + OOF TF-IDF stacker
│   ├── models/
│   │   ├── pipeline.py             # ColumnTransformer + classifier factory
│   │   ├── trainer.py              # CV → OOF → threshold → full refit → bundle
│   │   └── predictor.py            # load bundle → FE → align → score
│   ├── evaluation/metrics.py       # F1/PR/ROC + threshold finder
│   └── utils/logger.py             # stdout logger config
├── artifacts/                      # runtime outputs (gitkept dir)
│   ├── model.joblib                # full bundle
│   ├── metadata.json               # metrics + config snapshot
│   └── predictions.csv             # written by predict.py
└── tests/test_smoke.py             # train→predict round-trip
```

**Separation principle:** *research* (the notebook — EDA, model zoo, Optuna, stacking, plots) is **not** in the package. The package productionizes a **single configurable model** with the **same feature pipeline** so that what's deployed is exactly what was validated.

---

## 2. The `config.yaml` Contract

Everything that's not code lives in [`production/config/config.yaml`](../production/config/config.yaml). One file controls the entire run.

| Block | What it controls | Why YAML-driven |
|---|---|---|
| `seed: 42` | RNG seed | Reproducibility across numpy/sklearn/lgbm |
| `data.data_dir` + `data.files` | Where to read each CSV from | Swap dev/staging/prod paths without code change |
| `data.date_columns` | Which cols `pd.read_csv` parses as dates | Centralized schema |
| `data.target` / `data.id_column` | `converted` / `user_id` | Single source of truth |
| `data.drop_for_modeling` | Date cols + id dropped before fit | Prevent accidental leakage |
| `features.lexicons` | 5 regex patterns (frust/billing/onboard/tech/intent) | Tweak lexicons without touching `text_features.py` |
| `features.tfidf` | ngram_range, min_df, max_df, sublinear_tf | Tune text representation |
| `cv.n_splits: 5` | StratifiedKFold splits | Used by both main CV and TF-IDF OOF |
| `model.type` | `lightgbm` \| `xgboost` \| `logreg` \| `random_forest` \| `gbm` | Swap model family by editing one string |
| `model.params` | Any kwargs forwarded to the classifier | Hyperparams stay out of code |
| `artifacts.model_dir/model_file/metadata_file` | Where bundle + metadata land | Dev=`./artifacts`, Docker=`/app/artifacts` |
| `logging.level/format` | Stdout logger | Override per env |

**Override pattern:** `train.py` / `predict.py` accept `--data-dir` and `--model-dir` CLI flags that mutate `cfg.raw["data"]["data_dir"]` etc. before running. This lets the same Docker image train against a mounted volume without rebuilding.

---

## 3. Module-by-Module Walkthrough

### 3.1 `config.py` — typed config accessor

A `@dataclass class Config` wraps the raw YAML dict and exposes typed properties (`.seed`, `.data`, `.features`, …). `load_config(path) -> Config` is the single entry point. Keeps "stringly-typed dict lookups" out of business logic and gives autocomplete on every consumer.

### 3.2 `data/loader.py` — schema-validated ingest

- `RawTables` dataclass holds the 5 raw DataFrames so downstream code never indexes by string.
- `REQUIRED_COLUMNS` declares the minimum schema per CSV (e.g. `support_prompts` needs `user_id`, `prompt_text`). `_validate()` raises `ValueError` on first missing column — **fast fail at the boundary**.
- `_read_csv` raises `FileNotFoundError` with the actual missing path (better than pandas' generic message).
- `load_raw_tables(data_cfg)` logs shape + unique_users for every table — first thing in any run log.

### 3.3 `features/engineering.py` — master FE driver

Single public function: `build_user_features(tables, feature_cfg) -> pd.DataFrame`. Pipeline:

1. `build_master_frame` — LEFT joins product_usage + support_interactions + community_activity onto trial_users on `user_id`. Same join order as the notebook (§2).
2. `_add_missing_indicators` — for each column in `MISSING_INDICATOR_CANDIDATES` that has NaNs, adds `<col>__was_missing` (int) **before any imputation**. Captures "user never contacted support" / "user never posted" signal that median-imputation would erase.
3. `_add_date_features` — `trial_duration_days`, `signup_to_trial_lag`, `signup_month/dow/quarter`.
4. `_add_activation_features` — `active_ratio`, `sessions_per_active_day`, `features_per_session`, `ttv_ratio`, `recency_norm`, `reached_value`, `still_active`, `total_minutes`, `minutes_per_active_day`, `feature_breadth`, `collab_per_project`, `has_collab`, `multi_project`. All denominators `.clip(lower=1)` to prevent div-by-zero.
5. `_add_community_features` — hand-weighted `community_engagement` (views×1 + posts×3 + tutorials×1 + clicks×2 + accepted×4), `has_community_activity`, `has_accepted_answer`.
6. `add_support_features` (delegated) — see 3.4.
7. `build_lexicon_features(support_prompts, lexicons)` — see 3.5; merges per-user agg + issue/channel pivots; fills text NaNs with 0; adds `had_support_prompt`.

The function is **idempotent**: same input → same output. No randomness inside.

### 3.4 `features/support_features.py` — support enrichment

Mirrors notebook §8. Critical subtlety: the imputations done at the top (`sent = df[...].fillna(0.0)`, `rt = ... .fillna(median)` etc.) are **local variables** used only to *derive* flags/bins/interactions. The **original NaNs in `df` are left intact** so the fold-aware pipeline imputer in `models/pipeline.py` runs cleanly inside each CV training fold.

Adds:
- Flags: `has_support_contact`, `low_sentiment`, `negative_sentiment`, `very_low_sentiment`, `slow_response`, `very_slow_response`, `has_escalation`, `low_resolution_rate`
- Intensity: `tickets_per_session`, `unresolved_count`, `resolved_count`, `support_burden`
- Non-linear bins: `response_time_bin` (`<4h/4-12h/12-24h/24-48h/>48h`), `sentiment_bin`, `resolution_bin`
- Interactions: `sent_x_tickets`, `esc_x_tickets`, `sent_x_escalation`, `neg_sent_tickets`

### 3.5 `features/text_features.py` — lexicon + OOF TF-IDF

Three public functions:

**`build_lexicon_features(support_prompts, lexicons)`**
- Lowercases prompt text, runs each lexicon regex → `kw_<name>` 0/1 per prompt.
- Per-user `groupby`: `prompt_count`, `frust_count/rate`, `billing_count`, `onboard_count`, `tech_count`, `intent_count`, `avg_prompt_len`, `total_question_marks`.
- Pivots `issue_type` and `channel` to one-column-per-category counts (`issue_*`, `chan_*`).
- Returns a wide per-user DataFrame.

**`fit_tfidf_oof(support_prompts, user_ids, y, cfg, seed, n_splits) -> (oof, vectorizer, model)`**
This is the **most important contract in the whole package**. It does TWO things:
1. **OOF loop:** 5-fold StratifiedKFold; each fold fits a fresh `TfidfVectorizer` + `LogisticRegression(class_weight='balanced')` on train users, scores val users → writes into `oof[va]`. Result is a per-user probability **never produced by a model that saw them**. This vector becomes `df['tfidf_oof_pred']` for the main pipeline → leakage-free stacking input.
2. **Final fit:** fits ONE TF-IDF + LogReg on **all** users. These are persisted for **inference time**, where there's no CV — new users are scored with the all-data model.

Returning both is the only honest way to do TF-IDF stacking + inference in the same package.

**`transform_tfidf(support_prompts, user_ids, vectorizer, model) -> np.ndarray`**
Inference path: aligns prompts per user_id (empty string if user has no prompts), vectorizes with the persisted vectorizer, scores with the persisted LR. Returns the same shape as `oof`.

### 3.6 `models/pipeline.py` — preprocess + classifier factory

`build_preprocessor(X)` → `ColumnTransformer`:
- **Numeric path:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical path:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
- `_build_ohe()` handles sklearn ≥1.2 (`sparse_output`) vs <1.2 (`sparse`) by `try/except TypeError`.

`_build_classifier(model_cfg, spw, seed)` is a small factory dispatching on `model_cfg["type"]`:
- `lightgbm` → `LGBMClassifier(scale_pos_weight=spw, random_state=seed, **params)`
- `xgboost` → `XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", ...)`
- `logreg` → `LogisticRegression(class_weight="balanced", solver="liblinear", ...)`
- `random_forest` → `RandomForestClassifier(class_weight="balanced_subsample", ...)`
- `gbm` → `GradientBoostingClassifier(...)`
- Anything else → `ValueError`.

**Defaults are set via `params.setdefault(...)`** — config overrides win, but you can't accidentally forget `class_weight` or `scale_pos_weight`.

`build_pipeline(X, model_cfg, spw, seed)` returns `Pipeline([("pre", preprocess), ("clf", classifier)])`.

### 3.7 `models/trainer.py` — the train orchestrator

`train(config) -> TrainArtifacts` is the headline function.

Step by step:
1. Seed numpy.
2. `load_raw_tables(config.data)` → 5 DataFrames.
3. `build_user_features(tables, config.features)` → engineered DataFrame.
4. Compute `tfidf_oof_pred` via `fit_tfidf_oof`, append to df. (Persist `tfidf_vec` and `tfidf_model` for inference.)
5. Drop ID + date columns (from config) + target → build `X`. Remember `feature_columns = X.columns.tolist()`.
6. Compute `spw = (1-pos_rate)/pos_rate` from observed labels.
7. `build_pipeline(X, config.model, spw, config.seed)` → fresh sklearn pipeline.
8. `_cv_oof(pipeline, X, y, n_splits, seed)` — StratifiedKFold with `clone(model)` per fold; collects OOF probabilities.
9. `find_best_threshold(y, oof)` → operating point from OOF PR curve.
10. `compute_metrics(y, oof, threshold)` → F1@0.5, F1@tuned, P/R, ROC-AUC, PR-AUC.
11. **Refit `clone(pipeline)` on the FULL data** — this is the artifact that gets shipped. CV was for evaluation; production model uses all examples.
12. Return everything in a `TrainArtifacts` dataclass.

`save_artifacts(artifacts, config)` writes the **bundle dict** to `model.joblib`:

```python
bundle = {
    "pipeline":          <fitted sklearn Pipeline>,
    "tfidf_vectorizer":  <fitted TfidfVectorizer>,
    "tfidf_model":       <fitted LogisticRegression>,
    "threshold":         <float, OOF-tuned>,
    "feature_columns":   [<exact column order seen at fit time>],
    "drop_columns":      [<id, dates, target>],
}
```

…and writes metrics + metadata (`n_rows`, `n_features`, `positive_rate`, `scale_pos_weight`, `model_type`, `seed`) to `metadata.json`. The metadata file is the audit record: every prod model has its own [metadata.json](../production/artifacts/metadata.json).

### 3.8 `models/predictor.py` — inference

`predict(config, output_path=None) -> pd.DataFrame`:
1. Load bundle (`joblib.load`).
2. `load_raw_tables` + `build_user_features` — **identical FE code path as training** (this is why FE lives in shared modules, not in train script).
3. Compute `tfidf_oof_pred` via `transform_tfidf` — uses the persisted vectorizer + model from the bundle, NOT a fresh fit.
4. Drop config-defined cols (excluding target if present, so the same code can score labeled or unlabeled data).
5. `_align_features(X, expected)` — adds NaN columns for any expected col missing, drops + warns on unexpected cols, reorders to bundle's `feature_columns`. **This is the defense against schema drift.**
6. `bundle["pipeline"].predict_proba(X)[:, 1]` → probabilities.
7. Apply bundle's threshold → `prediction`.
8. Emit `[user_id, proba, prediction, threshold]` DataFrame; optionally write CSV.

The output schema includes `threshold` per row so any consumer can re-derive `prediction` if they want a different operating point.

### 3.9 `evaluation/metrics.py`

- `find_best_threshold(y, proba)` — picks argmax F1 on the precision_recall_curve.
- `compute_metrics(y, proba, threshold=None)` — returns `{f1@0.5, f1@tuned, best_thr, precision@t, recall@t, roc_auc, pr_auc}`. All scoring uses `zero_division=0` so degenerate folds don't crash.

### 3.10 `utils/logger.py`

Idempotent root-logger config; `configure_logging` is a no-op if handlers exist. `get_logger(__name__)` is the standard module-level call.

---

## 4. The CLIs

### `scripts/train.py` (`trial-train`)

```bash
python scripts/train.py \
    --config config/config.yaml \
    --data-dir ../ \
    --model-dir artifacts/
```

Click-based. Flow: load config → optionally override paths → `train(cfg)` → log metrics → `save_artifacts(artifacts, cfg)`. Exits 0 on success.

### `scripts/predict.py` (`trial-predict`)

```bash
python scripts/predict.py \
    --config config/config.yaml \
    --data-dir ../ \
    --model-dir artifacts/ \
    --output artifacts/predictions.csv
```

Creates output parent dir if needed. Logs row count, mean probability, positive count.

Both CLIs default `--config` to `/app/config/config.yaml` so they "just work" inside the Docker image.

---

## 5. Dockerfile

`python:3.11-slim` base. Installs `libgomp1` (LightGBM runtime requirement) + `build-essential`. Sets `PYTHONPATH=/app/src` so imports resolve without an editable install. Creates **non-root `appuser`** (UID 1001) and chowns `/app` — won't run as root in prod. Default `ENTRYPOINT=["python"]` + `CMD=["scripts/train.py", "--config", "/app/config/config.yaml"]` means `docker run trial-conversion:latest` trains; override CMD with `scripts/predict.py ...` to score.

Mount pattern:
```bash
docker run --rm \
    -v "$(pwd)":/app/data \
    -v "$(pwd)/production/artifacts":/app/artifacts \
    trial-conversion:latest \
    scripts/train.py --config /app/config/config.yaml
```

---

## 6. The Bundle Contract (what's inside `model.joblib`)

| Key | Type | Why it's in the bundle |
|---|---|---|
| `pipeline` | `sklearn.pipeline.Pipeline` | The fitted preprocessor + classifier; ready for `.predict_proba` |
| `tfidf_vectorizer` | `TfidfVectorizer` (fitted on all data) | So inference doesn't refit text features (would change vocab) |
| `tfidf_model` | `LogisticRegression` (fitted on all data) | Pairs with the vectorizer to produce `tfidf_oof_pred` at inference |
| `threshold` | `float` | Decision boundary — chosen from OOF PR curve; without this, downstream defaults to 0.5 and silently destroys F1 |
| `feature_columns` | `list[str]` | Exact column order seen at fit; inference aligns to it |
| `drop_columns` | `list[str]` | IDs + dates + target; inference re-applies the same drop |

**Why a single bundle?** Atomicity. Loading 5 separate files invites mismatch (e.g. new pipeline + old vectorizer). One joblib file = one model version.

---

## 7. Train / Inference Symmetry (the leakage firewall)

The package enforces that training and inference go through **the same FE module**. Any change to `engineering.py` / `support_features.py` / `text_features.py` affects both code paths simultaneously — there is no "prep_train.py" that drifts from "prep_inference.py."

The TWO things that legitimately differ between train and infer:

| Aspect | Training | Inference |
|---|---|---|
| TF-IDF | Per-fold OOF fit for stacking column | Persisted vectorizer + LR transform |
| Threshold | Computed from OOF PR curve | Loaded from bundle |

Everything else (joins, indicators, dates, activation, support, lexicon, ColumnTransformer impute/scale/OHE) is identical code.

---

## 8. Tests

[`tests/test_smoke.py`](../production/tests/test_smoke.py) does a **round-trip train→save→load→predict** against the committed CSVs:
- asserts `pr_auc > 0` (catches a totally broken pipeline)
- asserts the saved artifact exists
- asserts predictions CSV is non-empty and has `proba` column

Minimal but catches every "I refactored something and broke the entire pipeline" mistake.

Run with: `cd production && pytest tests/`

---

## 9. Notebook → Package Diffs (intentional simplifications)

| Notebook | Package | Why |
|---|---|---|
| 9 models compared | 1 configurable model (default LGBM) | Production needs one champion, not a zoo |
| Optuna search cell | None | Hyperparams go in `config.yaml` after offline tuning |
| Stacked ensemble | None | Meta-coefs in §17 showed limited diversity; not worth 4× operational complexity |
| EDA / plots / ydata-profiling | None | Belongs in research notebooks, not deployable artifact |
| Permutation importance | None | Inspection tool, run ad-hoc against bundle |
| In-notebook DATA_DIR autodetect | YAML + CLI override | Explicit config beats magic |

---

## 10. Quick-Reference Q&A on the Package

**Q. Why a bundle dict instead of multiple files?**
Atomicity — one model version = one file. No risk of loading mismatched components.

**Q. Why persist `feature_columns` AND `drop_columns`?**
- `drop_columns` is what to remove during inference FE.
- `feature_columns` is the **post-drop column order** the pipeline was fit with. `_align_features` uses it to handle schema drift (missing cols → NaN, extra cols → dropped+warned, reorder to match).

**Q. Why TF-IDF refit on all data for inference instead of using the OOF version?**
OOF is only meaningful when you have labels. At inference time, new users have no label — there's no fold structure. The all-data fit is the best single representation of the text-→-probability mapping.

**Q. Where would I add monitoring hooks?**
Two natural seams: (a) in `predictor.predict` log the score distribution + drift stats per batch; (b) wrap `_align_features` to track which `expected` columns were missing in production batches.

**Q. How do I swap from LightGBM to LogReg in prod?**
Edit `config.yaml`: `model.type: logreg` and replace `model.params` with `{C: 1.0}` etc. Rerun `trial-train`. The bundle structure stays identical.

**Q. How does inference avoid retraining the TF-IDF?**
The bundle holds the fitted vectorizer + LR. `predictor.predict` calls `transform_tfidf(support_prompts, user_ids, bundle["tfidf_vectorizer"], bundle["tfidf_model"])` which is `.transform(...)` + `.predict_proba(...)`, never `.fit(...)`.

**Q. What's in `metadata.json` and why does it matter?**
Metrics + run metadata (`n_rows`, `n_features`, `positive_rate`, `scale_pos_weight`, `model_type`, `seed`, `threshold`). This is the audit record — every prod model can be traced back to its training-time scorecard. Useful for champion/challenger comparisons and incident postmortems.

**Q. Why Click instead of argparse?**
Decorators are cleaner for typed options + automatic help. No real preference; could be argparse.

**Q. How would you wire this into Airflow / Prefect?**
Two tasks: `train_task` calls `trial-train` (or imports `train()` directly and saves to an S3-mounted artifact dir), `predict_task` depends on `train_task`'s artifact path and calls `trial-predict`. Schedule monthly. Add a `validate_task` between them that fails the DAG if PR-AUC dropped >10% vs the previous run.

**Q. How would you serve this as an API?**
Wrap `predictor.predict` in a FastAPI endpoint. Load the bundle once at startup. Accept a JSON payload of user_ids + (optionally) the prompt text. For low latency, pre-batch via async queueing or precompute features in a feature store and only run inference at request time.
