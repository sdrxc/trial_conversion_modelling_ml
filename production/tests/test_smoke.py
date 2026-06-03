"""Smoke test: train + predict end-to-end on the sample CSVs."""
from pathlib import Path

import pytest

from trial_conversion.config import load_config
from trial_conversion.models.predictor import predict
from trial_conversion.models.trainer import save_artifacts, train


def test_train_predict_roundtrip(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "production" / "config" / "config.yaml")
    cfg.raw["data"]["data_dir"] = str(repo_root)
    cfg.raw["artifacts"]["model_dir"] = str(tmp_path)

    artifacts = train(cfg)
    assert artifacts.metrics["pr_auc"] > 0.0
    save_artifacts(artifacts, cfg)

    out_path = tmp_path / "predictions.csv"
    out = predict(cfg, output_path=out_path)
    assert "proba" in out.columns
    assert out_path.exists()
    assert len(out) > 0
