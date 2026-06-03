from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _build_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    num_feats = X.select_dtypes(include=np.number).columns.tolist()
    cat_feats = X.select_dtypes(include="object").columns.tolist()
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                ]),
                num_feats,
            ),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", _build_ohe()),
                ]),
                cat_feats,
            ),
        ],
        remainder="drop",
    )
    return pre, num_feats, cat_feats


def _build_classifier(model_cfg: dict[str, Any], spw: float, seed: int):
    mtype = model_cfg["type"].lower()
    params = dict(model_cfg.get("params", {}))

    if mtype == "lightgbm":
        from lightgbm import LGBMClassifier

        params.setdefault("scale_pos_weight", spw)
        params.setdefault("random_state", seed)
        return LGBMClassifier(**params)

    if mtype == "xgboost":
        from xgboost import XGBClassifier

        params.setdefault("scale_pos_weight", spw)
        params.setdefault("random_state", seed)
        params.setdefault("eval_metric", "logloss")
        return XGBClassifier(**params)

    if mtype in {"logreg", "logistic_regression"}:
        params.setdefault("max_iter", 2000)
        params.setdefault("class_weight", "balanced")
        params.setdefault("solver", "liblinear")
        params.setdefault("random_state", seed)
        return LogisticRegression(**params)

    if mtype in {"random_forest", "rf"}:
        params.setdefault("n_estimators", 500)
        params.setdefault("class_weight", "balanced_subsample")
        params.setdefault("random_state", seed)
        params.setdefault("n_jobs", -1)
        return RandomForestClassifier(**params)

    if mtype in {"gbm", "gradient_boosting"}:
        params.setdefault("random_state", seed)
        return GradientBoostingClassifier(**params)

    raise ValueError(f"Unsupported model type: {mtype}")


def build_pipeline(
    X: pd.DataFrame,
    model_cfg: dict[str, Any],
    spw: float,
    seed: int,
) -> tuple[Pipeline, list[str], list[str]]:
    pre, num_feats, cat_feats = build_preprocessor(X)
    clf = _build_classifier(model_cfg, spw, seed)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe, num_feats, cat_feats
