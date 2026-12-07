"""config.toml: every table experiment.py and the figures read is complete and buildable."""

import importlib.util
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from llsvm.config import load_config, options

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config()


@pytest.fixture(scope="module")
def experiment():
    spec = importlib.util.spec_from_file_location("experiment", ROOT / "experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_experiment_settings_name_known_datasets_and_embedders():
    settings = CONFIG["experiment"]
    assert set(settings["datasets"]) <= set(CONFIG["datasets"])
    assert set(settings["embedders"]) <= set(CONFIG["embedders"])
    assert settings["class_weight"] in {"none", "balanced"}
    assert settings["train_budget_seconds"] > 0


def test_every_dataset_has_its_names_and_a_folder():
    for name, d in CONFIG["datasets"].items():
        assert {"title", "name", "claude_task"} <= set(d), name
        assert (ROOT / "datasets" / name / "download.py").exists(), name


@pytest.mark.parametrize("name", list(CONFIG["classifiers"]))
@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_every_classifier_builds(experiment, name, class_weight):
    spec = CONFIG["classifiers"][name]
    assert {"kind", "full_name", "short_name"} <= set(spec)
    clf = experiment.build_classifier(spec, class_weight, FakeEmbedder())
    if spec["kind"] != "kmeans":
        assert clf.class_weight == class_weight


def test_embedder_kinds_are_known(experiment):
    for name, spec in CONFIG["embedders"].items():
        assert spec["kind"] in experiment.EMBEDDER_KINDS, name
        assert "name" in spec, name


def test_claude_settings(experiment):
    claude = CONFIG["claude"]
    assert claude["dataset"] in CONFIG["datasets"]
    assert claude["model"] in claude["prices"]
    assert set(claude["concurrency"]) == {"claude-code", "api"}
    assert "{task}" in claude["system_prompt"] and "{labels}" in claude["system_prompt"]


def test_options_drops_kind_and_display_keys():
    assert options({"kind": "x", "name": "N", "k": 1}, "name") == {"k": 1}
