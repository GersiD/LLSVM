"""Targeted QDAClassifier tests. General classifier behavior is covered by the contract suite."""

import numpy as np

from fakes import FakeEmbedder
from llsvm.logistic_regression import LogisticRegressionClassifier
from llsvm.qda import QDAClassifier


def test_shrinkage_reaches_config_hash():
    emb = FakeEmbedder()
    assert QDAClassifier(emb, shrinkage=0.2).config_hash != QDAClassifier(emb).config_hash


def test_separates_classes_by_spread_where_linear_cannot():
    # Both classes are centered at the origin; only their spread differs, so no
    # hyperplane separates them but per-class covariances do. Calls _fit/_predict
    # directly to feed hand-made 2-D features.
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(scale=0.1, size=(200, 2)), rng.normal(scale=1.0, size=(200, 2))])
    y = np.array([0] * 200 + [1] * 200)

    qda = QDAClassifier(FakeEmbedder(), shrinkage=0.0)
    qda._fit(X, y)
    assert (qda._predict(X) == y).mean() > 0.9

    linear = LogisticRegressionClassifier(FakeEmbedder())
    linear._fit(X, y)
    assert (linear._predict(X) == y).mean() < 0.7


def test_balanced_class_weight_uses_equal_priors():
    texts = [f"c0 {i}" for i in range(18)] + ["c1 a", "c1 b"]
    labels = [0] * 18 + [1] * 2
    clf = QDAClassifier(FakeEmbedder(), class_weight="balanced").fit(texts, labels)
    np.testing.assert_allclose(clf._model.priors_, [0.5, 0.5])
    unweighted = QDAClassifier(FakeEmbedder()).fit(texts, labels)
    np.testing.assert_allclose(unweighted._model.priors_, [0.9, 0.1])
