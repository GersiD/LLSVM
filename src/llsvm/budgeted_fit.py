"""Fit TextClassifiers in a worker process under a wall-clock training budget.

A fit that runs past its budget has its worker killed, which no in-process timeout can do
to native code such as libsvm or BLAS. Pebble's ProcessPool runs the worker, starts each
task's clock when the worker picks it up, and replaces a killed worker on its own.

Workers are spawned, not forked: on macOS, numpy's BLAS (Accelerate) crashes in a forked
child once the parent has used it. A spawned worker can't share the parent's memory, so
the train embeddings go through a memory-mapped .npy file that each worker opens once, in
the pool initializer, before any budget starts. Workers never load the embedding model.

    with BudgetedFitter(embedder, train_texts) as fitter:
        result = fitter.fit(make_classifier, train_texts, train_labels, budget=60)
        if result is not None:
            clf, train_seconds = result  # fitted, embedder reattached; predict in this process
"""

import multiprocessing as mp
import tempfile
import time
from collections.abc import Callable, Hashable
from concurrent.futures import TimeoutError
from pathlib import Path
from typing import Any, Self

import numpy as np
from pebble import ProcessPool

from llsvm.text_classifier import TextClassifier
from llsvm.text_embedder import TextEmbedder

ClassifierFactory = Callable[[TextEmbedder], TextClassifier]  # must be picklable: no lambdas


class PrecomputedEmbedder(TextEmbedder):
    """Looks up embeddings another embedder already computed, and stands in for it.

    `config`, `size` and `model_hash` are the original embedder's, so a classifier built on
    this one has the same config_hash. Embedding a text it wasn't given raises KeyError.
    """

    def __init__(self, config: dict[str, Any], size: int, model_hash: str, texts: list[str], vecs: np.ndarray):
        self._config, self._size, self._model_hash = config, size, model_hash
        self._index = {t: i for i, t in enumerate(texts)}
        self._vecs = vecs

    def config(self) -> dict[str, Any]:
        return self._config

    @property
    def size(self) -> int:
        return self._size

    @property
    def model_hash(self) -> str:
        return self._model_hash

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._vecs[[self._index[t] for t in texts]]


# --- Worker side ----------------------------------------------------------------

_worker_embedder: PrecomputedEmbedder | None = None  # set in each worker by _init_worker


def _init_worker(config: dict[str, Any], size: int, model_hash: str, texts: list[str], path: str) -> None:
    global _worker_embedder
    _worker_embedder = PrecomputedEmbedder(config, size, model_hash, texts, np.load(path, mmap_mode="r"))


def _fit(make: ClassifierFactory, texts: list[str], labels: list[Hashable]) -> tuple[TextClassifier, float]:
    clf = make(_worker_embedder)
    start = time.perf_counter()
    clf.fit(texts, labels)
    seconds = time.perf_counter() - start
    clf.embedder = None  # don't send the lookup table back; the parent reattaches its own embedder
    return clf, seconds


# --- Parent side ----------------------------------------------------------------


class BudgetedFitter:
    """Fits classifiers on one embedder's embeddings of `texts`, each under a time budget.

    Embeds `texts` once and writes them to a temporary file for the worker. Use as a
    context manager, or call close(), to stop the worker and delete the file.
    """

    def __init__(self, embedder: TextEmbedder, texts: list[str]):
        self.embedder = embedder
        texts = list(dict.fromkeys(texts))
        self._dir = tempfile.TemporaryDirectory(prefix="llsvm-embeddings-")
        path = Path(self._dir.name) / "embeddings.npy"
        np.save(path, embedder.embed(texts))
        self._pool = ProcessPool(
            max_workers=1,  # one fit at a time, so fits don't compete for cores and skew train times
            initializer=_init_worker,
            initargs=(embedder.config(), embedder.size, embedder.model_hash, texts, str(path)),
            context=mp.get_context("spawn"),
        )

    def fit(self, make: ClassifierFactory, texts: list[str], labels: list[Hashable],
            budget: float | None) -> tuple[TextClassifier, float] | None:
        """(classifier fitted on texts and labels, fit seconds), or None if the fit ran past `budget`.

        `make` builds the unfitted classifier from an embedder, in the worker. The returned
        classifier uses this fitter's embedder. Errors raised by the fit propagate.
        """
        future = self._pool.schedule(_fit, args=(make, texts, labels), timeout=budget)
        try:
            clf, seconds = future.result()
        except TimeoutError:
            return None
        clf.embedder = self.embedder
        return clf, seconds

    def close(self) -> None:
        self._pool.stop()
        self._pool.join()
        self._dir.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
