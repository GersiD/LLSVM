"""Targeted XGBoostClassifier tests. General behavior is covered by the contract suite."""

import numpy as np
import pytest

from fakes import FakeEmbedder
from llsvm.xgboost_classifier import XGBoostClassifier


@pytest.mark.parametrize("kwargs", [{"n_estimators": 10}, {"max_depth": 2}, {"seed": 1}], ids=lambda kw: next(iter(kw)))
def test_hyperparameters_reach_config_hash(kwargs):
    emb = FakeEmbedder()
    clf = XGBoostClassifier(emb, **kwargs)
    assert all(clf.config()[k] == v for k, v in kwargs.items())
    assert clf.config_hash != XGBoostClassifier(emb).config_hash


def test_n_jobs_does_not_change_config_hash():
    emb = FakeEmbedder()
    assert XGBoostClassifier(emb, n_jobs=1).config_hash == XGBoostClassifier(emb).config_hash


def test_balanced_class_weight_predicts_the_rare_class_more_often():
    # Two overlapping 1-D classes, 95% / 5%: reweighting moves the boundary toward the common class.
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(np.int64)
    X = (rng.normal(size=4000) + 1.5 * y).astype(np.float32)[:, None]
    grid = np.linspace(-1, 3, 200, dtype=np.float32)[:, None]
    rare = {}
    for cw in (None, "balanced"):
        clf = XGBoostClassifier(FakeEmbedder(), n_estimators=50, max_depth=2, class_weight=cw)
        clf._fit(X, y)
        rare[cw] = (clf._predict(grid) == 1).sum()
    assert rare["balanced"] > rare[None]
