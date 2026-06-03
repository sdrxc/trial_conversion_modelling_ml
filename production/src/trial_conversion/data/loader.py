from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class RawTables:
    trial_users: pd.DataFrame
    product_usage: pd.DataFrame
    support_interactions: pd.DataFrame
    community_activity: pd.DataFrame
    support_prompts: pd.DataFrame


REQUIRED_COLUMNS = {
    "trial_users": ["user_id", "signup_date", "trial_start_date", "trial_end_date"],
    "product_usage": ["user_id"],
    "support_interactions": ["user_id"],
    "community_activity": ["user_id"],
    "support_prompts": ["user_id", "prompt_text"],
}


def _read_csv(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    return pd.read_csv(path, parse_dates=parse_dates)


def _validate(df: pd.DataFrame, name: str) -> None:
    required = REQUIRED_COLUMNS.get(name, [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_raw_tables(data_cfg: dict[str, Any]) -> RawTables:
    data_dir = Path(data_cfg["data_dir"])
    files = data_cfg["files"]
    parse_dates = data_cfg.get("date_columns", {})

    log.info("Loading raw tables from %s", data_dir)

    tables: dict[str, pd.DataFrame] = {}
    for key, fname in files.items():
        df = _read_csv(data_dir / fname, parse_dates.get(key))
        _validate(df, key)
        log.info("Loaded %s: shape=%s, unique_users=%d", key, df.shape, df["user_id"].nunique())
        tables[key] = df

    return RawTables(**tables)
