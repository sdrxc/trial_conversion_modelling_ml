# Trial Conversion Modeling — Interview Prep Docs

Complete end-to-end walkthrough of the proposed method

![Process Flow](process_flow.png)

---

## Part 1 — The Problem in One Paragraph

You were given 5 CSVs from a product-led SaaS company (650 trial users, ~13% conversion rate). The task: predict the `converted` column in `trial_users.csv`. It's a **small, imbalanced, tabular binary classification** problem with one long-format table (`support_prompts.csv`) of free-text support requests. Optional: use the text. Deliverable: code + ≤400-word write-up covering approach, features, evaluation, one limitation, and what you'd do next.

**Why this framing matters:** every choice you made (metric = F1/PR-AUC not accuracy, StratifiedKFold not random split, threshold tuning, class weighting, OOF stacking instead of full-data text features) flows directly from those three facts: small / imbalanced / mixed-modality.

---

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

## Part 3 — Key Decisions and Tradeoffs

| Decision | What you did | Why | Tradeoff |
|---|---|---|---|
| Joins | LEFT joins on user_id; long-format `support_prompts` aggregated separately | Keep all 650 users incl. dropouts; multi-row text needs roll-up | More NaNs but informative |
| Missing values | Indicator columns BEFORE imputation, then median/most_frequent inside pipeline | Preserves "never contacted support" signal | Doubles a few columns; not a real cost |
| Metric | F1 + PR-AUC primary, ROC-AUC secondary, accuracy ignored | Imbalanced; PR-AUC's random baseline is 0.129 not 0.5 | F1 requires picking a threshold → drove threshold tuning |
| CV | StratifiedKFold(5) + cv_oof for OOF probas | Each fold ~17 positives; OOF enables stacking + threshold tuning without leakage | High variance with only 84 positives |
| Imbalance | `class_weight='balanced'` / `scale_pos_weight≈6.7` chosen over SMOTE | No info loss, no synthetic neighbors, faster | None — SMOTE was tested and lost |
| Text | Lexicon + 1 OOF TF-IDF column (not raw TF-IDF matrix) | High-dim TF-IDF would dominate the ~60 tabular features in a tree model | Loses some text expressiveness, captured by stacker |
| Tuning | RandomizedSearchCV, 30 iters, scoring=PR-AUC | Cheaper than Optuna for 90-min budget | Could squeeze more with Optuna |
| Stacking | Meta-LogReg over 4 OOF columns | Combines linear + non-linear + text views | If meta-coef dominated by one base, ensemble adds no value |
| Threshold | Picked from OOF PR curve | No held-out set (small data); OOF gives unbiased estimate | Slight optimism, quantified by §21 rerun |
| Importance | Permutation (F1), not tree built-in | Unbiased across model classes | Slower (8 repeats × n_features) |
| Production | Single configurable model in package; Optuna + EDA stay in notebook | Notebook = research, package = deployable | Drops some experimentation flexibility |

---

## Part 4 — Production Package (`production/`)

Mirrors the notebook but strips research-only code:

- **Config-driven** (`config/config.yaml`): file paths, lexicon regexes, TF-IDF params, CV folds, model type + hyperparams, threshold target — change YAML, no code edits.
- **Modules**: `data/loader.py` (CSV + schema), `features/` (engineering, support, text), `models/` (`pipeline.py` factory for lgbm/xgb/rf/gbm/logreg, `trainer.py` CV→OOF→threshold→full refit→save, `predictor.py` reload + score), `evaluation/metrics.py`, `utils/logger.py`.
- **CLIs**: `scripts/train.py`, `scripts/predict.py` → `trial-train` / `trial-predict` entry points.
- **Artifacts**: `model.joblib` bundles `pipeline + tfidf_vectorizer + tfidf_model + threshold + feature_columns + drop_columns`; `metadata.json` carries metrics.
- **TF-IDF in prod**: fit two ways — 5-fold OOF for training, once on all data for inference. Both persisted.
- **Docker + smoke test**: round-trip in `tests/test_smoke.py`.

---

## Part 5 — Interview Q&A Bank (Principal AI Engineer)

### A. Problem framing & business sense

**Q1. Why F1 and not accuracy or AUC?**
With a 12.9% positive rate, "predict no" gets 87% accuracy — useless. ROC-AUC is fine for ranking but overly optimistic on imbalance because TNR dominates the FPR axis. F1 balances precision and recall on the *minority* class; PR-AUC is the threshold-independent imbalance-aware companion (its random baseline = the positive prior 0.129, not 0.5).

**Q2. Why is your F1 ~0.34? Isn't that low?**
With only 84 positives and 60+ features, signal is genuinely weak — all 9 models clustered within ~0.05 F1, meaning the bottleneck is **data, not model**. Threshold tuning alone took F1 from 0.045 → 0.339, a 7.5× lift. PR-AUC ≈ 0.248 is ~2× the random baseline. Framed correctly: the model captures 51% of converters by flagging 26% of trials — a useful **lead-prioritization** signal, not an auto-decision system.

**Q3. How would you frame this to a non-ML stakeholder?**
"We can rank trial users by conversion likelihood. If sales contacts the top 26% the model flags, they'll reach ~half of all future converters — roughly twice as efficient as random outreach. We're not blocking anyone; we're prioritizing limited human bandwidth."

**Q4. What's the business cost of FP vs FN?**
FP = sales spends time on a non-converter (cost ≈ minutes of CSM time). FN = a likely converter is ignored (cost ≈ lost LTV). With LTV >> CAC, recall is usually more valuable than precision — which is why threshold 0.26 (recall-leaning) is defensible. The "right" threshold is **cost-sensitive**: argmax over `recall × LTV − (FP_rate × outreach_cost)`.

### B. Data / EDA

**Q5. Why left join and not inner?**
Inner join silently drops users absent from any per-user table — exactly the users who churned out of the trial. Left join keeps all 650; resulting NaNs are encoded as `*__was_missing` indicators so the model can use "this user never showed up here" directly.

**Q6. Why didn't you join `support_prompts` into the master?**
It's long-format (multiple rows per user). Joining directly would explode the master frame and break the 1-row-per-user assumption. I aggregate it to user level in §9-10 (counts, pivots, OOF TF-IDF) and merge the aggregates.

**Q7. How did you handle dtype where `accepted_answers` is a float with 2 unique values?**
The profiler in §1.1 flagged it. It's a boolean masked by NaN. I added a `has_accepted_answer` flag, kept the original for the imputer, and added it to the leakage suspect list because it's sparse and correlated with active community users.

### C. Feature engineering

**Q8. Walk me through your most useful feature.**
`active_ratio = active_days / trial_duration_days` — normalizes engagement across variable trial lengths. 10 active days in a 14-day trial (71%) is qualitatively different from 10 in a 30-day trial (33%). Raw `active_days` can't distinguish them.

**Q9. Why ratios and bins instead of raw values?**
Ratios normalize context (sessions per day vs total sessions); bins capture **non-linear thresholds** that linear models can't express and tree models would need extra splits for. A 24h response time isn't "twice as bad" as 12h — there's a customer-experience cliff. Bins let any model express that cheaply.

**Q10. How did you avoid leakage when building support features?**
In §8 I impute on **local copies** (`sent = df['sentiment_score'].fillna(0.0)`) only for **derivation** of flags/bins/interactions. The original NaNs in `df` are preserved so the ColumnTransformer imputer in §12 runs **inside each CV fold**, using only that fold's training rows.

**Q11. Your `community_engagement` composite uses hand-weights (1, 3, 1, 2, 4). Why not let the model learn weights?**
(1) For 84 positives, every extra free parameter is a risk; a small composite with reasonable priors generalizes better. (2) The weights encode **domain rarity** — viewing a post is cheap, an accepted answer means the user is genuinely invested. The model still sees the individual components, so it can override the composite if needed.

### D. Imbalance

**Q12. Why did SMOTE lose to class-weight?**
With 84 positives, SMOTE interpolates between very few points — synthetic neighbors don't add new patterns, they amplify existing ones (incl. noise). `class_weight='balanced'` re-weights the loss without inventing data, so no synthetic-distribution mismatch at inference. Faster too.

**Q13. Did you try focal loss / calibrated boosting / EasyEnsemble?**
Not in the 90-min budget. Focal loss is a strong candidate for the next iteration. I mention isotonic calibration in the write-up because raw boosted probabilities are over-confident at the tails, which matters when picking a threshold by P-R curve.

**Q14. How does `scale_pos_weight` differ from `is_unbalance` in LightGBM?**
`scale_pos_weight = neg/pos` is a multiplicative weight on positive-class gradients — you control the value. `is_unbalance=True` auto-computes `neg/pos`. I used `scale_pos_weight` explicitly so the value is logged and reproducible.

### E. Modeling

**Q15. Why did RandomForest win over LightGBM here?**
With 84 positives, gradient boosting's per-step refinement overfits noise; RF's bagging averages variance away. RF is also forgiving to heterogeneous feature mix. On larger data, tuned LGBM would likely win — this is a small-sample advantage for low-variance methods. The leaderboard cluster within 0.05 F1 confirms data is the bottleneck.

**Q16. Why no neural net?**
650 rows, 60 features. NNs need orders of magnitude more data. README explicitly says deep learning is not required.

**Q17. Why didn't tuning help much?**
Only 84 positives across 5 folds → ~17 positives per validation fold. CV signal is dominated by sampling noise above F1 ~0.05 differences. Tuning past regularized defaults overfits to fold composition.

### F. CV, evaluation, threshold

**Q18. Why StratifiedKFold over a held-out test set?**
With 84 positives, an 80/20 split gives 17 positives in test — one bad fold of luck wipes out your estimate. 5-fold CV uses every positive as both train and validation, dramatically reducing variance, and OOF predictions are unbiased for downstream threshold tuning and stacking.

**Q19. Isn't tuning the threshold on the same OOF predictions you report on a form of leakage?**
Yes, mildly. The threshold is selected on the same OOF curve I report F1 on, which slightly inflates F1. Proper alternative: nested CV (inner fold picks threshold, outer fold scores). I quantify the optimism implicitly in §21 (no-suspects model: F1 drops ~0.04). With more time, nested CV.

**Q20. Why is `f1@0.5` so much worse than `f1@tuned`?**
With a 13% positive prior, average predicted probability is ~0.13, not 0.5. At threshold 0.5, almost no positives clear the bar → tons of FNs → recall collapses → F1 collapses. Threshold should be picked from data, not defaulted.

**Q21. PR-AUC vs ROC-AUC — when do you use which?**
PR-AUC for imbalanced — baseline = positive prior, so it punishes precision drops on the small minority. ROC-AUC for balanced or for "general ranking ability" — less informative on imbalance because the FPR denominator (negatives) is huge, so even bad models look ok.

**Q22. How do you know your model isn't overfitting?**
Three pieces of evidence: (1) train vs OOF gap (small for RF, LR; larger for tuned LGBM = overfit sign). (2) 9-model leaderboard within 0.05 F1 — if one were dramatically better, suspect leakage. (3) Removing leakage suspects in §21 drops F1 by only ~0.04, consistent with genuine signal.

### G. Leakage

**Q23. Walk me through your leakage analysis.**
Two suspects: `last_active_days_ago` and `accepted_answers`. If "last active" is measured at snapshot time *after* trial end, then by construction a converted user is still using the product → near-perfect predictor that won't exist at scoring time. `accepted_answers` is sparse and entangles "engaged community user" with "converter." In §21 I drop both (plus derived `recency_norm`, `still_active`, `has_accepted_answer`) and re-run. F1 drops ~0.04 — my conservative production-realistic estimate.

**Q24. Other leakage you considered?**
TF-IDF: per-fold OOF, never on val rows. Imputers/scalers: inside ColumnTransformer inside each fold. SMOTE: inside train split only. Threshold tuning: acknowledged as mild optimism (Q19). Date-based leakage: I didn't do time-aware CV — known gap, would close with a temporal split.

**Q25. How would you build time-aware CV here?**
Sort by `signup_date`, walk-forward splits: train on first 60%, val on next 20%, test on final 20%. Matches deployment, where you score new users with a model trained on older cohorts. Current random KFold can leak macroeconomic / seasonal effects across folds.

### H. Text features

**Q26. Why a lexicon AND TF-IDF?**
Lexicon is interpretable, defendable in a 400-word write-up, fast, zero leakage risk. TF-IDF + LogReg captures patterns the regex misses (e.g. "keeps crashing every five minutes" fires `crash` but the bigram `every five` adds info). OOF-stacking compresses TF-IDF into one column so the tree model isn't overwhelmed by ~5000 sparse text features.

**Q27. Why didn't you use embeddings (BERT / sentence-transformers)?**
Time budget + dataset size. With 568 prompts and 344 users, embeddings would be overkill and hard to defend without held-out validation. TF-IDF is the right ceiling for this scale. With more time + data, I'd swap in `sentence-transformers/all-MiniLM-L6-v2`, mean-pool per user, same OOF-stacker pattern.

**Q28. What about LLM-based zero-shot classification on prompts?**
Viable for richer intent labels with confidences, but adds latency, cost, and a calibration step. For this assignment it'd be over-engineering; for production at scale, run offline batch and persist the labels.

### I. Stacking & ensembles

**Q29. When does stacking actually help?**
When base models make **uncorrelated errors**. The meta-learner weights their predictions to cancel mistakes. If meta-coefs collapse to "0.05, 0.05, 2.3, 0.1," the stack has become a single model — diversity wasn't there. I print meta-coefs in §17 specifically to check.

**Q30. Why a LogReg meta-learner and not another GBM?**
Stacking inputs are already probabilities in [0,1]; a linear blender is the standard and avoids meta-overfitting on what is effectively a 4-feature dataset.

### J. Feature importance

**Q31. Why permutation importance over tree-based importance?**
Tree built-in (impurity gain) is **biased toward high-cardinality features** — anything with many split points scores high even if it's noise. Permutation shuffles one column, measures actual F1 drop, model-agnostic. Cost: slower (`n_repeats × n_features` refits).

**Q32. What if two permuted features are correlated?**
Permutation underestimates correlated features (model routes info through the other one). Solutions: drop one of each correlated pair before permuting, or grouped permutation. I noted multicollinearity in §6 but didn't drop because trees are robust.

### K. Production / MLOps

**Q33. Walk me through your production package.**
Config-driven training+inference in `production/`. Single `model.joblib` bundles the sklearn pipeline (ColumnTransformer + classifier), persisted TF-IDF vectorizer & LR for inference-time text features, the chosen threshold, and the column schema. `train.py` reproduces CV → tunes threshold → refits on all data → saves bundle + `metadata.json`. `predict.py` reloads, re-runs feature engineering (same module), TF-IDFs with persisted vectorizer, aligns columns, scores, writes `user_id, proba, prediction, threshold` CSV. Dockerized; smoke test does round-trip train→predict on the included CSVs.

**Q34. Why is the threshold persisted with the model?**
Because the operating point is part of the deployment contract. If you only save `proba`, downstream consumers default to 0.5 and silently destroy F1. Persisting the threshold makes the bundle a complete decision artifact.

**Q35. How would you monitor this in production?**
Four layers: (1) **input drift** — PSI/KL on feature distributions vs training. (2) **prediction drift** — daily score distribution and predicted positive rate. (3) **label feedback** with delay — once true conversion is observed (~30 days post-trial), recompute F1/PR-AUC on rolling cohort. (4) **business KPI** — actual converters reached by sales as a function of model rank. Alert on drift > threshold or F1 degradation > 10% relative.

**Q36. How would you retrain?**
Cadence: monthly or when monitoring trips. Append new cohorts, re-run the trainer CLI, gate the new model behind champion-challenger (shadow score 2 weeks, promote if PR-AUC ≥ champion). Persist every artifact in MLflow with config hash and data snapshot.

**Q37. What happens if a new categorical level appears at inference?**
`OneHotEncoder(handle_unknown='ignore')` zeroes it out. The `*__was_missing` indicator structure also gracefully handles new NaN patterns. New columns entirely would require retraining.

**Q38. Latency / throughput?**
RF + sklearn pipeline scores ~100k users/sec single-threaded; TF-IDF transform is the bottleneck but linear in prompt length. Easily batchable. For sub-100ms per-user serving, export with ONNX or run inside a FastAPI worker with `joblib.Memory` caching.

**Q39. Scaling to 10M users?**
Move feature engineering to Spark / Snowflake SQL (master_join and aggregates are SQL-translatable). Train on a 1-2M stratified sample. Use SQL features as the contract between training and serving (feature store pattern) so prod feature definitions match training exactly.

**Q40. Reproducibility?**
`SEED=42` everywhere (numpy, random, sklearn, lgbm, xgb). Config + data version logged. `pip freeze` in Docker image. CV indices deterministic via `StratifiedKFold(random_state=SEED)`.

### L. Honest limitations

**Q41. What's wrong with your approach?**
(1) Random KFold instead of time-aware → likely overestimates F1 vs deployment. (2) Threshold picked on the same OOF I report on → mild optimism. (3) Only 84 positives → CV variance wide; leaderboard order is partly noise. (4) Leakage suspects kept in headline number — no-suspect rerun is the honest production estimate. (5) No probability calibration → tree probabilities over-confident; matters if threshold migrates to cost-sensitive optimization.

**Q42. Two more hours — what do you do?**
(1) Time-aware CV (jan-feb train, mar test). (2) Isotonic calibration on best model. (3) Optuna for LGBM over PR-AUC. (4) Cohort error analysis by `acquisition_channel` and `plan_type` to find systematic FN clusters. (5) Cost-sensitive threshold: maximize `LTV·recall − cost·FP_rate`.

### M. Soft / judgment questions

**Q43. If I gave you 10x more data and 10x more time, what changes?**
Switch to gradient boosting (LGBM tuned with Optuna), add a small NN on TF-IDF + tabular concat as additional stack input, time-aware CV with multiple held-out cohorts, calibrate probabilities, frame threshold as business optimization. Likely F1 lift: 0.05–0.10. But bigger ROI is shipping it: feature store + monitoring + A/B framework.

**Q44. What would you do differently with hindsight?**
Spend less time on the stacking experiment (meta-coefs revealed it was effectively LGBM-dominated) and more on time-aware CV. Also: drop leakage suspects from the headline number rather than relegating to §21 — cleaner story.

**Q45. How do you decide when a model is "good enough" to ship?**
Three gates: (1) beats the current operating-rule baseline (random outreach or "contacted support = call them") by a meaningful business margin. (2) Stable across cohorts/segments — no large precision drops in any plan_type or geography. (3) Monitoring + rollback in place. Without (3), don't ship even a great model.

**Q46. Defend treating this as classification vs regression on probability of conversion.**
Downstream consumer wants a *rank* and a *call/don't-call* decision, both classification framings. Modeling probability directly is equivalent if calibrated, but classification metrics (F1, PR-AUC) map more directly to the business question.

**Q47. Why is your production package single-model, not the ensemble?**
Simplicity > marginal F1. The stacked ensemble's meta-coefs showed limited diversity — the cost of maintaining 4 base models + 1 meta isn't worth the ~0.01 F1 lift. Productionizing one configurable model (swappable via YAML) gives 95% of the value at 20% of the operational complexity. Also matches the rubric: production-quality packaging wasn't expected — I made it but kept it lean.



When asked "tell me about your approach," lead with the three facts (650 rows / 13% positive / mixed modality) and let every choice fall out of them. That framing alone signals senior judgment.
