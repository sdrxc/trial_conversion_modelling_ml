# Trial Conversion Analysis and Predictive Modeling  
### Created By: Soumya Deep Roy
### Submitted on: 14th May, 2026
---

## Primary Task
Build a predictive model to determine whether a user converts (`converted`) using the dataset provided in `trial_users.csv`.

---

## Submission Overview

The complete end-to-end solution is fully documented and implemented inside:

### `trial_conversion_modeling_notebook.ipynb`

---

## Proposed Process Flow
0. Environment setup (Colab, Kaggle, local)  
1. Load and profile all five CSVs (`trial_users.csv`, `product_usage.csv`, `support_interactions.csv`, `support_prompts.csv`, `community_activity.csv`)  
2. Master join on `user_id` with an explicit feature-provenance map  
3. Target distribution and class-imbalance analysis  
4. Missing-value analysis and missing-indicator features  
5. Univariate EDA (numeric & categorical) by target  
6. Correlation analysis (Pearson & Spearman) and multicollinearity checks  
7. Deep feature engineering: ratios, date-derived features, activation metrics, normalization  
8. Extra signals from `support_interactions.csv` — interaction counts, bins, efficiency metrics  
9. Lexicon features from `support_prompts.csv` — frustration, billing, issue-type pivots  
10. TF-IDF features from `support_prompts.csv` with out-of-fold (OOF) LogReg stacker  
11. PCA visualization and scree plot  
12. Preprocessing pipeline with Stratified K-Fold CV (preprocessing inside-fold)  
13. Baseline: Logistic Regression (`class_weight='balanced'`)  
14. Tree models: RandomForest, GBM, LightGBM, XGBoost (with `scale_pos_weight` where appropriate)  
15. Imbalance experiments: SMOTE-inside-fold, class-weight, undersampling  
16. Tuned LightGBM via RandomizedSearchCV (and Optuna in advanced work)  
17. Stacked ensemble: LogReg + LGBM + TF-IDF meta-learner  
18. Threshold optimization on OOF predictions (precision-recall curve)  
19. Feature importance and permutation importance analysis  
20. Final evaluation (F1, PR-AUC, ROC-AUC, thresholded metrics)  
21. Leakage discussion and sensitivity tests  
22. Comparative analysis: Threshold vs F1 vs Precision-Recall across models  
23. Final leaderboard with best model details  
24. Submission write-up describing pipeline and results

Notebook includes path auto-detection to run on Kaggle, Colab, or local Jupyter.

---

## Summary

**Approach**
- Treated as imbalanced binary classification (positive rate ≈ 12.9%).  
- Left-joined all five CSVs onto `trial_users` by `user_id`. `support_prompts` aggregated to user level.  
- Built 60+ features. Used Stratified 5-Fold CV across multiple model families and imbalance strategies.  
- All preprocessing (impute → scale → encode → resample) executed inside training folds to avoid leakage.  
- Tuned decision threshold on OOF precision-recall curve; threshold tuning raised F1 from 0.045 to 0.339.

**Key Features**
- From `product_usage`: activation ratio (`active_days / trial_duration`), session intensity, time-to-value, normalized recency.  
- From `support_interactions`: sentiment, response-time, resolution bins, interaction-derived features (e.g., `sentiment × tickets`).  
- From `support_prompts`: keyword lexicon (frustration, billing, onboarding, intent), `issue_type × channel` pivots, OOF TF-IDF → LogReg stacker collapsed to a single text-prediction feature.  
- Missing-indicator flags for support/community columns (missingness = no contact → informative).  
- Categoricals one-hot encoded (`country`, `acquisition_channel`, `plan_type`, `primary_product`).

**Evaluation & Results**
- Stratified 5-Fold CV reported F1, PR-AUC, ROC-AUC, and the OOF F1-optimal threshold.  
- Winning model: RandomForest (`class_weight='balanced'`) at threshold 0.260.  
  - F1 = 0.339 (precision 0.253, recall 0.512)  
  - PR-AUC = 0.248 (≈ 2× random baseline)  
  - ROC-AUC = 0.671  
- Other models were within ~0.05 F1 of the winner — data signal is the main limit, not model class.  
- Production framing: model flags ~26% of trials and captures ~51% of converters — designed as a lead-prioritization signal for sales.

## Part 2 — End-to-End Walkthrough of the Notebook

| § | Section | What it does | Why it's there |
|---|---|---|---|
| 0 | Env setup | Path auto-detect (Kaggle/Colab/local), install lgbm/xgb/imblearn, fix `SEED=42` | Portability + reproducibility |
| 1 | Load 5 CSVs | `parse_dates=` on date cols, print shapes/unique users | Confirms 4 tables are 1-row-per-user, support_prompts is long-format (568 rows / 344 users) |
| 1.1 | Per-table profiler | Hand-rolled `dtype/n_missing/n_unique/sample` table | Catches dtype surprises (e.g. `accepted_answers` is a boolean stored as float) |
| 2 | Master join | **LEFT join** product_usage + support + community on `user_id` | Left-join preserves all 650 users — inner join would silently drop dropouts. NaNs after join are informative |
| 2.0 | ydata-profiling | Full HTML report on master df | EDA sanity check |
| 2.1 | Provenance map | Prints which columns come from which CSV | Audit trail + proof all 5 CSVs are used |
| 3 | Target distribution | 12.9% positive → `scale_pos_weight ≈ 6.7` | Accuracy is useless; need F1 + PR-AUC + StratifiedKFold |
| 4 | Missing-value analysis | Heatmap → table of `pct_missing` → conv-rate lift when missing vs present → add `*__was_missing` indicator columns BEFORE imputation | Missingness is MAR/MNAR (a user with no support tickets has NaN sentiment — that's signal). Imputing destroys it |
| 5 | Univariate EDA | KDE per-class for numerics, conversion rate per bucket for categoricals | Builds intuition; every later "important feature" should map back to a visual story |
| 6 | Correlation | Pearson + Spearman heatmaps, top \|ρ\| with target, pairs with \|ρ\|>0.85 | Spearman handles non-linear monotonic; multicollinearity flagged for LogReg only — trees handle it |
| 7 | Deep FE | date (trial_duration, signup_month/dow/quarter), activation (active_ratio, sessions/active_day, features/session, ttv_ratio, recency_norm), volume (total_minutes), collab flags, hand-weighted community_engagement composite | Ratios beat raw counts because they normalize across context (10 sessions in 7 days ≠ 10 sessions in 30 days) |
| 8 | Support features | Binary flags, bins (response_time `<4h/4-12h/...`, sentiment, resolution), interactions (`sentiment×tickets`, `escalation×tickets`, `unresolved_count`), composite `support_burden`. Local-copy imputation only for derivation; original NaNs preserved | Tickets, sentiment, escalations are rare-but-strong signals. Bins capture non-linear thresholds |
| 9 | Lexicon features | 5 regex intent counts (frust/billing/onboard/tech/intent) + pivots on `issue_type` and `channel` | Interpretable text features defensible without "heavy NLP" |
| 10 | OOF TF-IDF stacker | Concat each user's prompts → 5-fold Stratified CV → `TfidfVectorizer(1-2grams)` + balanced LogReg per fold → write validation preds into `tfidf_oof_pred` (a single column) | Compresses high-dim text into ONE leakage-free column that won't drown the ~60 tabular features in a tree model |
| 11 | PCA | Scree (80% line) + 2D class scatter + top PC1 loadings | Diagnostic only, not used in model (uninterpretable PCs hurt the write-up) |
| 12 | Preprocess + CV harness | `ColumnTransformer`: numeric→median+StandardScaler; categorical→most_frequent+OneHotEncoder(handle_unknown='ignore'). `cv_oof()` Stratified 5-fold → OOF probas. `report_oof()` → F1@0.5, F1@tuned, P/R, ROC-AUC, PR-AUC | The most important block. Imputer/scaler/SMOTE INSIDE the fold prevents silent leakage |
| 13 | Baseline LogReg | `class_weight='balanced'`, liblinear, C=1.0 | Fast, interpretable, real lower bound |
| 14 | Trees | RF (`balanced_subsample`), GBM, LightGBM + XGBoost (`scale_pos_weight=6.7`) | Diverse families in try/except so notebook won't crash if lib missing |
| 15 | Imbalance experiments | SMOTE-inside-fold vs random undersample vs class-weight | Class-weight usually wins on tiny minority counts |
| 16 | Tuned LightGBM | RandomizedSearchCV 30 iters, scoring=`average_precision` (PR-AUC) | PR-AUC most honest on imbalance; F1 directly would over-fit one threshold |
| 17 | Stacked ensemble | Meta-LogReg over [LogReg_OOF, LGBM_OOF, XGB_OOF, tfidf_oof] with another 5-fold | Only valuable if meta-coefs aren't dominated by one base |
| 18 | Leaderboard | Sorted by `f1@tuned`, shows F1@0.5 vs F1@tuned to expose the threshold lift | The gap between the two columns IS the imbalance lesson |
| 19 | Threshold tuning | PR curve + F1-vs-threshold of best model, optimal vs default 0.5, CM + classification_report | Flat-vs-peaky shape near peak = production robustness |
| 20 | Permutation importance | Refit best on full data for inspection only, permute 8x, score=F1 | Unbiased vs tree `feature_importances_` (which biases toward high-cardinality columns) |
| 21 | Leakage discussion | Suspects: `last_active_days_ago`, `recency_norm`, `still_active`, `accepted_answers`, `has_accepted_answer`. Re-run best without them | Quantifies cost of being conservative (~0.04 F1 drop) = honest production estimate |
| 22 | Comparative plots | F1-vs-threshold AND PR curves overlaid for every model + peak table | Visual proof of dominance + threshold robustness |
| 23 | Final leaderboard + winner | Color-graded table, 3-panel summary (CM + PR + F1-thr), HEADLINE banner | Winner: **RandomForest balanced @ thr=0.260, F1=0.339, P=0.253, R=0.512, PR-AUC=0.248** |
| 24 | Write-up | The 400-word submission + bonus advanced improvements | Explicitly hits all rubric items |

---

## Annex
- Notebook solution was also refactored into a production codebase (see `src/` and `production/` directories).  
- **Please go through the README_production.md for the detailed walkthrough**.

**Production Package Structure**

## What's in ⁠ production/ ⁠

| File / Directory | Purpose |
|---|---|
| ⁠ Dockerfile ⁠ | Uses Python 3.11-slim, creates a non-root user, and mounts ⁠ /app/data ⁠ + ⁠ /app/artifacts ⁠ volumes |
| ⁠ requirements.txt ⁠ | Pinned dependencies: ⁠ pandas ⁠, ⁠ scikit-learn ⁠, ⁠ lightgbm ⁠, ⁠ xgboost ⁠, ⁠ imbalanced-learn ⁠, ⁠ joblib ⁠, ⁠ pyyaml ⁠, ⁠ click ⁠ |
| ⁠ config/config.yaml ⁠ | Central configuration for paths, lexicons, TF-IDF params, model type/hyperparameters, and CV folds |
| ⁠ src/trial_conversion/data/loader.py ⁠ | CSV ingestion with schema validation |
| ⁠ src/trial_conversion/features/ ⁠ | Feature engineering layer: master joins, date/activation/community features, binary flags, bins, interactions, regex lexicon counts, issue-type/channel pivots, and OOF TF-IDF stacker (vectorizer + LR model persisted) |
| ⁠ src/trial_conversion/models/pipeline.py ⁠ | Builds preprocessing + modeling pipeline using ⁠ ColumnTransformer ⁠ (median+scale / most-frequent+OHE) and classifier factory (⁠ LightGBM ⁠, ⁠ XGBoost ⁠, ⁠ RandomForest ⁠, ⁠ GradientBoosting ⁠, ⁠ LogisticRegression ⁠) |
| ⁠ src/trial_conversion/models/trainer.py ⁠ | Stratified 5-fold OOF training → PR-curve threshold tuning → full-data refit → saves model bundle + ⁠ metadata.json ⁠ |
| ⁠ src/trial_conversion/models/predictor.py ⁠ | Loads saved bundle, reruns feature engineering, applies persisted TF-IDF vectorizer, aligns columns, and writes ⁠ predictions.csv ⁠ |
| ⁠ src/trial_conversion/evaluation/metrics.py ⁠ | Evaluation metrics: ⁠ F1@0.5 ⁠, ⁠ F1@tuned ⁠, ⁠ Precision ⁠, ⁠ Recall ⁠, ⁠ ROC-AUC ⁠, ⁠ PR-AUC ⁠ |
| ⁠ scripts/train.py ⁠ | Click-based training CLI |
| ⁠ scripts/predict.py ⁠ | Click-based inference CLI |
| ⁠ tests/test_smoke.py ⁠ | End-to-end smoke test for train + predict round-trip |
| ⁠ README.md ⁠ | Project layout, local/Docker run instructions, and configuration notes |

---

# Quick Run

## Build Docker Image

```bash
cd production
docker build -t trial-conversion:latest .
