from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def build_lexicon_features(
    support_prompts: pd.DataFrame,
    lexicons: dict[str, str],
) -> pd.DataFrame:
    sp = support_prompts.copy()
    sp["prompt_text_lc"] = sp["prompt_text"].str.lower().fillna("")

    for name, pattern in lexicons.items():
        sp[f"kw_{name}"] = sp["prompt_text_lc"].str.contains(pattern, regex=True).astype(int)

    sp["prompt_len"] = sp["prompt_text_lc"].str.len()
    sp["question_marks"] = sp["prompt_text_lc"].str.count(r"\?")

    agg = sp.groupby("user_id").agg(
        prompt_count=("prompt_text", "count"),
        frust_count=("kw_frust", "sum") if "kw_frust" in sp else ("prompt_text", "count"),
        frust_rate=("kw_frust", "mean") if "kw_frust" in sp else ("prompt_text", "count"),
        billing_count=("kw_billing", "sum") if "kw_billing" in sp else ("prompt_text", "count"),
        onboard_count=("kw_onboard", "sum") if "kw_onboard" in sp else ("prompt_text", "count"),
        tech_count=("kw_tech", "sum") if "kw_tech" in sp else ("prompt_text", "count"),
        intent_count=("kw_intent", "sum") if "kw_intent" in sp else ("prompt_text", "count"),
        avg_prompt_len=("prompt_len", "mean"),
        total_question_marks=("question_marks", "sum"),
    ).reset_index()

    if "issue_type" in sp.columns:
        issue_piv = (
            sp.pivot_table(
                index="user_id",
                columns="issue_type",
                values="prompt_text",
                aggfunc="count",
                fill_value=0,
            )
            .add_prefix("issue_")
            .reset_index()
        )
        agg = agg.merge(issue_piv, on="user_id", how="outer")

    if "channel" in sp.columns:
        chan_piv = (
            sp.pivot_table(
                index="user_id",
                columns="channel",
                values="prompt_text",
                aggfunc="count",
                fill_value=0,
            )
            .add_prefix("chan_")
            .reset_index()
        )
        agg = agg.merge(chan_piv, on="user_id", how="outer")

    return agg


def _user_text_aligned(support_prompts: pd.DataFrame, user_ids: pd.Series) -> np.ndarray:
    grouped = (
        support_prompts.assign(prompt_text=lambda d: d["prompt_text"].astype(str).str.lower())
        .groupby("user_id")["prompt_text"]
        .apply(" ".join)
    )
    return grouped.reindex(user_ids).fillna("").values


def fit_tfidf_oof(
    support_prompts: pd.DataFrame,
    user_ids: pd.Series,
    y: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    n_splits: int = 5,
) -> tuple[np.ndarray, TfidfVectorizer, LogisticRegression]:
    """Return OOF probabilities for stacking AND a final fit (vectorizer+model) for inference."""
    user_text = _user_text_aligned(support_prompts, user_ids)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(user_text))
    for tr, va in skf.split(user_text, y):
        vec = TfidfVectorizer(
            ngram_range=tuple(cfg.get("ngram_range", (1, 2))),
            min_df=cfg.get("min_df", 2),
            max_df=cfg.get("max_df", 0.9),
            sublinear_tf=cfg.get("sublinear_tf", True),
        )
        Xtr = vec.fit_transform(user_text[tr])
        Xva = vec.transform(user_text[va])
        m = LogisticRegression(
            max_iter=2000,
            C=1.0,
            class_weight="balanced",
            solver="liblinear",
            random_state=seed,
        )
        m.fit(Xtr, y[tr])
        oof[va] = m.predict_proba(Xva)[:, 1]

    final_vec = TfidfVectorizer(
        ngram_range=tuple(cfg.get("ngram_range", (1, 2))),
        min_df=cfg.get("min_df", 2),
        max_df=cfg.get("max_df", 0.9),
        sublinear_tf=cfg.get("sublinear_tf", True),
    )
    Xall = final_vec.fit_transform(user_text)
    final_model = LogisticRegression(
        max_iter=2000,
        C=1.0,
        class_weight="balanced",
        solver="liblinear",
        random_state=seed,
    )
    final_model.fit(Xall, y)
    return oof, final_vec, final_model


def transform_tfidf(
    support_prompts: pd.DataFrame,
    user_ids: pd.Series,
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
) -> np.ndarray:
    user_text = _user_text_aligned(support_prompts, user_ids)
    X = vectorizer.transform(user_text)
    return model.predict_proba(X)[:, 1]
