"""TfidfTextEmbedder-specific tests (the shared contract runs via conftest)."""

import numpy as np
import pytest

from conftest import TFIDF_CORPUS
from llsvm.svm import LinearSVM
from llsvm.tfidf_text_embedder import TfidfTextEmbedder


@pytest.fixture(scope="module")
def tfidf():
    return TfidfTextEmbedder(TFIDF_CORPUS)


def test_size_is_vocabulary_size(tfidf):
    assert tfidf.size == len(tfidf.vocabulary) > 0


def test_unit_length_by_default(tfidf):
    norms = np.linalg.norm(tfidf.embed(TFIDF_CORPUS), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_out_of_vocabulary_text_is_zero(tfidf):
    np.testing.assert_array_equal(tfidf.embed(["zzz qqq"]), 0.0)


def test_lowercases_by_default(tfidf):
    np.testing.assert_array_equal(tfidf.embed(["PRIZE Reward"]), tfidf.embed(["prize reward"]))


def test_shared_words_closer_than_unrelated(tfidf):
    a, b, c = tfidf.embed(["claim your prize", "prize reward winner", "see you at the station"])
    assert a @ b > a @ c


def test_max_features_caps_size():
    assert TfidfTextEmbedder(TFIDF_CORPUS, max_features=5).size == 5


def test_min_df_drops_rare_terms(tfidf):
    pruned = TfidfTextEmbedder(TFIDF_CORPUS, min_df=2)
    assert 0 < pruned.size < tfidf.size
    assert "delivery" not in pruned.vocabulary  # in one corpus text only


def test_bigrams_extend_vocabulary(tfidf):
    bigrams = TfidfTextEmbedder(TFIDF_CORPUS, ngram_range=(1, 2))
    assert "prize reward" in bigrams.vocabulary
    assert set(tfidf.vocabulary) < set(bigrams.vocabulary)


def test_corpus_changes_hash(tfidf):
    assert TfidfTextEmbedder(TFIDF_CORPUS[:-1]).model_hash != tfidf.model_hash


@pytest.mark.parametrize("kwargs", [
    {"ngram_range": (1, 2)}, {"min_df": 2}, {"max_features": 5}, {"sublinear_tf": True}, {"norm": None},
], ids=lambda kw: next(iter(kw)))
def test_params_change_hash(tfidf, kwargs):
    assert TfidfTextEmbedder(TFIDF_CORPUS, **kwargs).model_hash != tfidf.model_hash


def test_same_corpus_in_another_order_same_hash(tfidf):
    # Vocabulary and IDF don't depend on document order.
    assert TfidfTextEmbedder(TFIDF_CORPUS[::-1]).model_hash == tfidf.model_hash


def test_empty_vocabulary_raises():
    with pytest.raises(ValueError):
        TfidfTextEmbedder(["a", "b"])  # the default tokenizer drops one-character tokens


def test_trains_a_classifier(tfidf):
    texts = ["claim your prize now", "you are a winner, claim your reward", "see you at the station",
             "ok see you at 7"]
    labels = ["spam", "spam", "ham", "ham"]
    clf = LinearSVM(tfidf).fit(texts, labels)
    assert clf.predict(["claim your prize reward", "see you at the station later"]) == ["spam", "ham"]
