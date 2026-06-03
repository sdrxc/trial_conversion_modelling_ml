# Trial Conversion Modeling — Production Package
This is the productiononzed version of the trial_conversion_modeling_notebook.ipynb

## Layout

```
production/
├── Dockerfile
├── requirements.txt
├── setup.cfg / pyproject.toml
├── config/
│   └── config.yaml          # data paths, FE knobs, model hyperparams, threshold target
├── scripts/
│   ├── train.py             # CLI: trial-train
│   └── predict.py           # CLI: trial-predict
├── src/trial_conversion/
│   ├── config.py            # YAML loader / typed accessor
│   ├── data/loader.py       # CSV ingest + schema validation
│   ├── features/
│   │   ├── engineering.py   # master join, date / activation / community features
│   │   ├── support_features.py
│   │   └── text_features.py # lexicon counts + OOF TF-IDF stacker
│   ├── models/
│   │   ├── pipeline.py      # ColumnTransformer + classifier factory (lgbm/xgb/rf/gbm/logreg)
│   │   ├── trainer.py       # CV → OOF → threshold tuning → full refit → save
│   │   └── predictor.py     # load bundle, run inference, write CSV
│   ├── evaluation/metrics.py
│   └── utils/logger.py
├── artifacts/               # populated at runtime (model.joblib, metadata.json, predictions.csv)
└── tests/test_smoke.py      # round-trip smoke test
```

## What the pipeline does

1. **Load** five CSVs with schema checks (`data/loader.py`).
2. **Feature engineering** (`features/`):
   - Left-join `product_usage`, `support_interactions`, `community_activity` onto `trial_users`.
   - Missing-indicator columns *before* imputation (preserves "user never contacted support" signal).
   - Date / activation / engagement / collaboration / community features.
   - Support binary flags, non-linear bins, interaction terms.
   - Regex lexicon counts (frustration / billing / onboarding / tech / intent) plus
     `issue_type` and `channel` pivots on `support_prompts`.
   - **OOF TF-IDF + LogReg stacker** producing one `tfidf_oof_pred` column.
3. **Preprocess + model** (`models/`):
   - `ColumnTransformer`: median-impute + scale numerics, most-frequent-impute + one-hot categoricals.
   - Configurable classifier (LightGBM default; XGBoost / RF / GBM / LogReg supported).
   - `scale_pos_weight` / `class_weight='balanced'` set from the observed positive rate.
4. **Evaluation** (`evaluation/metrics.py`): F1 at default and tuned threshold, precision, recall,
   ROC-AUC, PR-AUC. Threshold picked on the OOF precision-recall curve.
5. **Persist** model bundle (`pipeline`, `tfidf_vectorizer`, `tfidf_model`, `threshold`,
   `feature_columns`, `drop_columns`) to `artifacts/model.joblib`; metrics + metadata
   to `artifacts/metadata.json`.
6. **Inference** (`scripts/predict.py`): reloads the bundle, re-runs feature engineering,
   transforms TF-IDF with the saved vectorizer, aligns columns, emits a CSV with
   `user_id, proba, prediction, threshold`.

## Run locally

```bash
cd production
pip install -r requirements.txt
PYTHONPATH=src python scripts/train.py \
    --config config/config.yaml \
    --data-dir ../ \
    --model-dir artifacts/
PYTHONPATH=src python scripts/predict.py \
    --config config/config.yaml \
    --data-dir ../ \
    --model-dir artifacts/ \
    --output artifacts/predictions.csv
```

## Run in Docker

```bash
# build
docker build -t trial-conversion:latest -f production/Dockerfile production/

# train (mount the CSVs and the artifacts dir)
docker run --rm \
    -v "$(pwd)":/app/data \
    -v "$(pwd)/production/artifacts":/app/artifacts \
    trial-conversion:latest \
    scripts/train.py --config /app/config/config.yaml

# predict
docker run --rm \
    -v "$(pwd)":/app/data \
    -v "$(pwd)/production/artifacts":/app/artifacts \
    trial-conversion:latest \
    scripts/predict.py --config /app/config/config.yaml \
        --output /app/artifacts/predictions.csv
```

On Windows PowerShell replace `$(pwd)` with `${PWD}` (or an absolute path).

## Configuration

Everything lives in [`config/config.yaml`](config/config.yaml). To swap models,
change `model.type` (`lightgbm` | `xgboost` | `logreg` | `random_forest` | `gbm`)
and pass any classifier kwargs under `model.params`.

## Notes vs. the notebook

- The notebook trains many models for comparison; this package productionizes a
  single configurable model with the same feature pipeline.
- TF-IDF stacker is fit two ways: 5-fold OOF (for training) and once on all data
  (for downstream inference) — both are persisted.
- Visualizations, EDA cells, and Optuna search are intentionally omitted —
  they belong in research notebooks, not the deployable artifact.
