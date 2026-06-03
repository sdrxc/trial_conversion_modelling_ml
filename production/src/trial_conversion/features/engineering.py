from typing import Any

import numpy as np
import pandas as pd

from ..data.loader import RawTables
from ..utils.logger import get_logger
from .support_features import add_support_features
from .text_features import build_lexicon_features

log = get_logger(__name__)


MISSING_INDICATOR_CANDIDATES = [
    "avg_session_time_minutes",
    "avg_response_time_hours",
    "sentiment_score",
    "resolved_rate",
    "num_tickets",
    "accepted_answers",
]


def build_master_frame(tables: RawTables) -> pd.DataFrame:
    df = (
        tables.trial_users
        .merge(tables.product_usage, on="user_id", how="left")
        .merge(tables.support_interactions, on="user_id", how="left")
        .merge(tables.community_activity, on="user_id", how="left")
    )
    log.info("Master frame shape after joins: %s", df.shape)
    return df


def _add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    for col in MISSING_INDICATOR_CANDIDATES:
        if col in df.columns and df[col].isna().any():
            df[f"{col}__was_missing"] = df[col].isna().astype(int)
    return df


def _add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df["trial_duration_days"] = (df["trial_end_date"] - df["trial_start_date"]).dt.days
    df["signup_to_trial_lag"] = (df["trial_start_date"] - df["signup_date"]).dt.days
    df["signup_month"] = df["signup_date"].dt.month
    df["signup_dow"] = df["signup_date"].dt.dayofweek
    df["signup_quarter"] = df["signup_date"].dt.quarter
    return df


def _add_activation_features(df: pd.DataFrame) -> pd.DataFrame:
    td = df["trial_duration_days"].clip(lower=1)
    ad = df["active_days_in_trial"].clip(lower=1)
    sess = df["sessions"].clip(lower=1)

    df["active_ratio"] = df["active_days_in_trial"] / td
    df["sessions_per_active_day"] = df["sessions"] / ad
    df["features_per_session"] = df["features_used_count"] / sess
    df["ttv_ratio"] = df["days_to_first_value"] / td
    df["recency_norm"] = df["last_active_days_ago"] / td
    df["reached_value"] = (df["days_to_first_value"] <= df["active_days_in_trial"]).astype(int)
    df["still_active"] = (df["last_active_days_ago"] <= 3).astype(int)

    avg_sess = df["avg_session_time_minutes"].fillna(df["avg_session_time_minutes"].median())
    df["total_minutes"] = df["sessions"] * avg_sess
    df["minutes_per_active_day"] = df["total_minutes"] / ad

    max_features = df["features_used_count"].max()
    if max_features and max_features > 0:
        df["feature_breadth"] = df["features_used_count"] / max_features
    else:
        df["feature_breadth"] = 0.0

    df["collab_per_project"] = df["collaborators_invited"] / df["projects_created"].clip(lower=1)
    df["has_collab"] = (df["collaborators_invited"] > 0).astype(int)
    df["multi_project"] = (df["projects_created"] > 1).astype(int)
    return df


def _add_community_features(df: pd.DataFrame) -> pd.DataFrame:
    df["community_engagement"] = (
        df["posts_viewed"]
        + df["posts_created"].fillna(0) * 3
        + df["tutorials_viewed"]
        + df["solution_clicks"] * 2
        + df["accepted_answers"].fillna(0) * 4
    )
    df["has_community_activity"] = (df["community_engagement"] > 0).astype(int)
    df["has_accepted_answer"] = (df["accepted_answers"].fillna(0) > 0).astype(int)
    return df


def build_user_features(
    tables: RawTables,
    feature_cfg: dict[str, Any],
) -> pd.DataFrame:
    df = build_master_frame(tables)
    df = _add_missing_indicators(df)
    df = _add_date_features(df)
    df = _add_activation_features(df)
    df = _add_community_features(df)
    df = add_support_features(df)

    lex = build_lexicon_features(tables.support_prompts, feature_cfg["lexicons"])
    df = df.merge(lex, on="user_id", how="left")
    lex_cols = [c for c in lex.columns if c != "user_id"]
    df[lex_cols] = df[lex_cols].fillna(0)
    df["had_support_prompt"] = (df.get("prompt_count", pd.Series(0, index=df.index)) > 0).astype(int)

    log.info("Engineered feature frame shape: %s", df.shape)
    return df
