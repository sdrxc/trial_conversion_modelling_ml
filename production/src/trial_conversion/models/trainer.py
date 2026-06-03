import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from ..config import Config
from ..data import load_raw_tables
from ..evaluation import compute_metrics, find_best_threshold
from ..features import build_user_features, fit_tfidf_oof
from ..utils.logger import get_logger
from .pipeline import build_pipeline

log = get_logger(__name__)


@dataclass
class TrainArtifacts:
    pipeline: Any
    tfidf_vectorizer: Any
    tfidf_model: Any
    threshold: float
    feature_columns: list[str]
    drop_columns: list[str]
    metrics: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)


def _cv_oof(model, X: pd.DataFrame, y: pd.Series, n_splits: int, seed: int) -> np.ndarray:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        m = clone(model)
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        log.info("Fold %d done — val positives=%d", fold, int(y.iloc[va].sum()))
    return oof


def train(config: Config) -> TrainArtifacts:
    np.random.seed(config.seed)

    tables = load_raw_tables(config.data)
    df = build_user_features(tables, config.features)

    target = config.data["target"]
    if target not in df.columns:
        raise KeyError(f"Target column `{target}` not found after feature engineering.")
    y = df[target].astype(int)
    user_ids = df[config.data["id_column"]]

    tfidf_oof, tfidf_vec, tfidf_model = fit_tfidf_oof(
        tables.support_prompts,
        user_ids,
        y.values,
        config.features["tfidf"],
        seed=config.seed,
        n_splits=config.cv["n_splits"],
    )
    df["tfidf_oof_pred"] = tfidf_oof

    drop_cols = list(config.data["drop_for_modeling"]) + [target]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    feature_columns = X.columns.tolist()

    pos_rate = float(y.mean())
    spw = (1.0 - pos_rate) / pos_rate
    log.info("Positive rate=%.4f, scale_pos_weight=%.2f", pos_rate, spw)

    pipeline, _, _ = build_pipeline(X, config.model, spw, config.seed)

    log.info("Running %d-fold CV for OOF predictions", config.cv["n_splits"])
    oof = _cv_oof(pipeline, X, y, n_splits=config.cv["n_splits"], seed=config.seed)
    thr_result = find_best_threshold(y.values, oof)
    metrics = compute_metrics(y.values, oof, threshold=thr_result.threshold)
    log.info("OOF metrics: %s", metrics)

    log.info("Refitting pipeline on full data")
    final_pipeline = clone(pipeline)
    final_pipeline.fit(X, y)

    return TrainArtifacts(
        pipeline=final_pipeline,
        tfidf_vectorizer=tfidf_vec,
        tfidf_model=tfidf_model,
        threshold=thr_result.threshold,
        feature_columns=feature_columns,
        drop_columns=drop_cols,
        metrics=metrics,
        metadata={
            "n_rows": int(len(df)),
            "n_features": int(X.shape[1]),
            "positive_rate": pos_rate,
            "scale_pos_weight": spw,
            "model_type": config.model["type"],
            "seed": config.seed,
        },
    )


def save_artifacts(artifacts: TrainArtifacts, config: Config) -> Path:
    out_dir = Path(config.artifacts["model_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "pipeline": artifacts.pipeline,
        "tfidf_vectorizer": artifacts.tfidf_vectorizer,
        "tfidf_model": artifacts.tfidf_model,
        "threshold": artifacts.threshold,
        "feature_columns": artifacts.feature_columns,
        "drop_columns": artifacts.drop_columns,
    }
    model_path = out_dir / config.artifacts["model_file"]
    joblib.dump(bundle, model_path)
    log.info("Saved model bundle to %s", model_path)

    meta = {
        "metrics": artifacts.metrics,
        "metadata": artifacts.metadata,
        "threshold": artifacts.threshold,
    }
    meta_path = out_dir / config.artifacts["metadata_file"]
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    log.info("Saved metadata to %s", meta_path)
    return model_path
