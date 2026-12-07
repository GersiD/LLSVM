"""The repo's config.toml: settings for the experiment scripts and figures.

    from llsvm.config import load_config
    cfg = load_config()                      # <repo>/config.toml
    cfg["experiment"]["train_budget_seconds"]
"""

import tomllib
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.toml"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """The parsed TOML file. Tables keep their order, so [classifiers] order is plot order."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def options(table: dict[str, Any], *display_keys: str) -> dict[str, Any]:
    """A config table without "kind" and the given display-only keys: the constructor's keyword arguments."""
    return {k: v for k, v in table.items() if k not in {"kind", *display_keys}}
