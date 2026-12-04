"""BudgetedFitter: fits in a spawned worker under a wall-clock budget."""

import time

import numpy as np
import pytest

from fakes import FakeEmbedder
from llsvm.budgeted_fit import BudgetedFitter
from llsvm.logistic_regression import LogisticRegressionClassifier
from llsvm.text_classifier import TextClassifier

TEXTS = [f"c{i % 2} text {i}" for i in range(20)]
LABELS = [i % 2 for i in range(20)]


class SleepyClassifier(TextClassifier):
    """Takes `seconds` to fit, then predicts class 0."""

    def __init__(self, embedder, seconds: float):
        super().__init__(embedder)
        self.seconds = seconds

    def config(self) -> dict:
        return {"seconds": self.seconds}

    def _fit(self, X, y) -> None:
        time.sleep(self.seconds)

    def _predict(self, X) -> np.ndarray:
        return np.zeros(len(X), dtype=np.int64)


# Factories must be module-level: the spawned worker unpickles them by name.
def make_logistic(embedder):
    return LogisticRegressionClassifier(embedder)


def make_sleepy(embedder):
    return SleepyClassifier(embedder, seconds=60)


@pytest.fixture(scope="module")
def fitter():
    with BudgetedFitter(FakeEmbedder(), TEXTS) as f:
        yield f


def test_fit_returns_classifier_on_the_parents_embedder(fitter):
    clf, seconds = fitter.fit(make_logistic, TEXTS, LABELS, budget=30)
    assert clf.embedder is fitter.embedder
    assert seconds >= 0
    assert clf.predict(TEXTS) == LABELS


def test_fit_past_budget_returns_none_and_the_next_fit_works(fitter):
    start = time.perf_counter()
    assert fitter.fit(make_sleepy, TEXTS, LABELS, budget=1) is None
    assert time.perf_counter() - start < 30  # killed, not waited out
    clf, _ = fitter.fit(make_logistic, TEXTS, LABELS, budget=30)  # the pool replaced the killed worker
    assert clf.predict(TEXTS) == LABELS


def test_fit_errors_propagate(fitter):
    with pytest.raises(ValueError):
        fitter.fit(make_logistic, TEXTS, [0] * len(TEXTS), budget=30)  # one class
