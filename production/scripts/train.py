from pathlib import Path

import click

from trial_conversion.config import load_config
from trial_conversion.models.trainer import save_artifacts, train
from trial_conversion.utils.logger import configure_logging, get_logger


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("/app/config/config.yaml"),
    show_default=True,
    help="Path to YAML config.",
)
@click.option(
    "--data-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Override data directory from config.",
)
@click.option(
    "--model-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Override model output directory from config.",
)
def main(config_path: Path, data_dir: Path | None, model_dir: Path | None) -> None:
    cfg = load_config(config_path)
    configure_logging(cfg.logging.get("level", "INFO"), cfg.logging.get("format"))
    log = get_logger("train")

    if data_dir:
        cfg.raw["data"]["data_dir"] = str(data_dir)
    if model_dir:
        cfg.raw["artifacts"]["model_dir"] = str(model_dir)

    log.info("Starting training run")
    artifacts = train(cfg)
    log.info("Training metrics: %s", artifacts.metrics)
    save_artifacts(artifacts, cfg)
    log.info("Training complete")


if __name__ == "__main__":
    main()
