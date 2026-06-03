from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..config import Config
from ..data import load_raw_tables
from ..features import build_user_features, transform_tfidf
from ..utils.logger import get_logger

log = get_logger(__name__)


def _load_bundle(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}")
    return joblib.load(path)


def _align_features(X: pd.DataFrame, expected: list[str]) -> pd.DataFrame:
    missing = [c for c in expected if c not in X.columns]
    for col in missing:
        X[col] = np.nan
    extra = [c for c in X.columns if c not in expected]
    if extra:
        log.warning("Dropping %d unexpected columns: %s", len(extra), extra[:5])
        X = X.drop(columns=extra)
    return X[expected]


def predict(config: Config, output_path: Path | None = None) -> pd.DataFrame:
    bundle_path = Path(config.artifacts["model_dir"]) / config.artifacts["model_file"]
    bundle = _load_bundle(bundle_path)

    tables = load_raw_tables(config.data)
    df = build_user_features(tables, config.features)

    user_ids = df[config.data["id_column"]]
    df["tfidf_oof_pred"] = transform_tfidf(
        tables.support_prompts,
        user_ids,
        bundle["tfidf_vectorizer"],
        bundle["tfidf_model"],
    )

    drop_cols = bundle["drop_columns"]
    target = config.data["target"]
    if target in df.columns:
        drop_cols = [c for c in drop_cols if c != target]
        df_truth = df[target].astype(int) if target in df else None
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = _align_features(X, bundle["feature_columns"])

    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    threshold = bundle["threshold"]
    pred = (proba >= threshold).astype(int)

    out = pd.DataFrame({
        config.data["id_column"]: user_ids.values,
        "proba": proba,
        "prediction": pred,
        "threshold": threshold,
    })

    if output_path is not None:
        out.to_csv(output_path, index=False)
        log.info("Wrote predictions to %s", output_path)
    return out
