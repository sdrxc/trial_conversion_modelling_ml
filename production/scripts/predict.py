from pathlib import Path

import click

from trial_conversion.config import load_config
from trial_conversion.models.predictor import predict
from trial_conversion.utils.logger import configure_logging, get_logger


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("/app/config/config.yaml"),
    show_default=True,
)
@click.option(
    "--data-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Override data directory.",
)
@click.option(
    "--model-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Override model directory.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("/app/artifacts/predictions.csv"),
    show_default=True,
    help="Where to write the predictions CSV.",
)
def main(config_path: Path, data_dir: Path | None, model_dir: Path | None, output: Path) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.logging.get("level", "INFO"), cfg.logging.get("format"))
    log = get_logger("predict")

    if data_dir:
        cfg.raw["data"]["data_dir"] = str(data_dir)
    if model_dir:
        cfg.raw["artifacts"]["model_dir"] = str(model_dir)

    output.parent.mkdir(parents=True, exist_ok=True)
    log.info("Running inference")
    out = predict(cfg, output_path=output)
    log.info("Predicted %d rows  | mean proba=%.3f | positives=%d",
             len(out), out["proba"].mean(), int(out["prediction"].sum()))


if __name__ == "__main__":
    main()
