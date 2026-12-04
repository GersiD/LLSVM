"""TextEmbedder backed by a TF-IDF bag of words (scikit-learn), fitted on a training corpus."""

import hashlib
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from llsvm.text_embedder import TextEmbedder


class TfidfTextEmbedder(TextEmbedder):
    """Fits a TF-IDF vectorizer on `corpus` and embeds texts as dense TF-IDF vectors.

    Unlike a pretrained model, the vocabulary and IDF weights come from the corpus,
    so fit on the training split only. Words not in the vocabulary are ignored; a
    text with none of them embeds to the zero vector. Keyword defaults match
    scikit-learn's TfidfVectorizer.

    Args:
        corpus: Texts to learn the vocabulary and IDF weights from.
        ngram_range: (min_n, max_n) word n-gram lengths, e.g. (1, 2) for unigrams and bigrams.
        min_df: Drop terms in fewer than this many corpus texts (int) or this fraction of them (float).
        max_df: Drop terms in more than this many corpus texts (int) or this fraction of them (float).
        max_features: Keep only this many terms, the most frequent across the corpus;
            None keeps all. The embedding is dense with one dimension per term, so this
            bounds the memory and time of every classifier on top (QDA, for one, builds
            a size x size covariance per class).
        sublinear_tf: Use 1 + log(tf) instead of the raw term count.
        lowercase: Lowercase texts before tokenizing.
        norm: "l2" (unit-length vectors, as the Hugging Face embedders produce), "l1" or None.
    """

    def __init__(
        self,
        corpus: list[str],
        ngram_range: tuple[int, int] = (1, 1),
        min_df: int | float = 1,
        max_df: int | float = 1.0,
        max_features: int | None = None,
        sublinear_tf: bool = False,
        lowercase: bool = True,
        norm: str | None = "l2",
    ):
        self._params = {
            "ngram_range": list(ngram_range),
            "min_df": min_df,
            "max_df": max_df,
            "max_features": max_features,
            "sublinear_tf": sublinear_tf,
            "lowercase": lowercase,
            "norm": norm,
        }
        self._vectorizer = TfidfVectorizer(
            ngram_range=tuple(ngram_range),
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            sublinear_tf=sublinear_tf,
            lowercase=lowercase,
            norm=norm,
            dtype=np.float32,
        ).fit(corpus)
        self._size = len(self._vectorizer.vocabulary_)
        self._fitted_hash = _fitted_state_hash(self._vectorizer)

    def config(self) -> dict[str, Any]:
        # The fitted vocabulary and IDF weights determine the embeddings along with the
        # parameters; a digest of them stands in for the corpus they were learned from.
        return {**self._params, "fitted_hash": self._fitted_hash}

    @property
    def size(self) -> int:
        return self._size

    @property
    def vocabulary(self) -> list[str]:
        """The term behind each embedding dimension, in order."""
        return self._vectorizer.get_feature_names_out().tolist()

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._vectorizer.transform(texts).toarray()


def _fitted_state_hash(vectorizer: TfidfVectorizer) -> str:
    """SHA-256 of the fitted vocabulary (terms in dimension order) and IDF weights."""
    h = hashlib.sha256()
    h.update("\n".join(vectorizer.get_feature_names_out()).encode("utf-8"))
    h.update(np.asarray(vectorizer.idf_, dtype="<f8").tobytes())
    return h.hexdigest()
