import logging
import sys
from os import environ

from decouple import config


def main() -> None:
    """Run the official Kaggle CLI with credentials loaded through decouple."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        value = config(name, default="")
        if value:
            environ[name] = value

    from kaggle.cli import main as kaggle_main

    kaggle_main()
