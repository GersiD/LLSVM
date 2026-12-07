"""Compare classifiers on text classification datasets.

Settings come from config.toml: the datasets, embedders and classifiers to run (with
their hyperparameters), the training budget, class weighting and the latency sample size.
For every dataset and embedder, trains every classifier on the dataset's train split (all
sharing one embedding pass) and scores it on the test split. Writes scores, train time, batch predict time and single-text latency
(mean, p90, p95, p99) for each classifier and for the embedder to
<results_dir>/<dataset>_<embedder>.csv, and the run's metadata (dataset, embedder, split
sizes, budget, class weighting) to <results_dir>/<dataset>_<embedder>.json.
Plotting is separate: see results/plot_summary.py.

Each classifier trains in a worker process under a wall-clock training budget
(--train-budget; see llsvm.budgeted_fit). One still fitting when the budget runs out is
killed and written as a timed_out row with no scores. Predicting and latency are timed
in this process, without a budget.

    uv run experiment.py                          # everything as config.toml says
    uv run experiment.py --datasets emotion       # flags override config.toml for this run
    uv run experiment.py --embedders tfidf --train-budget 120
    uv run experiment.py --class-weight balanced --results-dir results/balanced

Each dataset lives in datasets/<name>/, whose download.py writes data/train.parquet
and data/test.parquet with `text` and `label` columns. To add a dataset, add that
folder and a [datasets.<name>] table to config.toml. To add a classifier with a new
kind, add its class to CLASSIFIER_KINDS and a [classifiers.<name>] table to config.toml.
"""

import argparse
import gc
import inspect
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from llsvm.budgeted_fit import BudgetedFitter
from llsvm.config import load_config, options
from llsvm.embedding_cache import EmbeddingCache
from llsvm.huggingface_text_embedder import HuggingFaceTextEmbedder
from llsvm.kmeans import KMeansClassifier
from llsvm.logistic_regression import LogisticRegressionClassifier
from llsvm.qda import QDAClassifier
from llsvm.svm import KernelSVM, LinearSVM
from llsvm.text_classifier import TextClassifier
from llsvm.text_embedder import TextEmbedder
from llsvm.tfidf_text_embedder import TfidfTextEmbedder
from llsvm.xgboost_classifier import XGBoostClassifier

ROOT = Path(__file__).resolve().parent
CONFIG = load_config()

# --- Datasets -----------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    texts: list[str]
    labels: list[Hashable]


def load_split(dataset: str, split: str) -> Split:
    path = ROOT / "datasets" / dataset / "data" / f"{split}.parquet"
    if not path.exists():
        sys.exit(f"{path} not found; run: uv run datasets/{dataset}/download.py")
    df = pd.read_parquet(path)
    return Split(df["text"].tolist(), df["label"].tolist())


# --- Embedders and classifiers ------------------------------------------------

# config.toml kind -> (train texts, the table's other keys) -> embedder. One fitted on text (TF-IDF)
# learns from the train split only.
EMBEDDER_KINDS: dict[str, Callable[..., TextEmbedder]] = {
    "huggingface": lambda _texts, **kw: HuggingFaceTextEmbedder(progress=True, **kw),
    "tfidf": lambda texts, ngram_range=(1, 1), **kw: TfidfTextEmbedder(texts, ngram_range=tuple(ngram_range), **kw),
}
CLASSIFIER_KINDS: dict[str, type[TextClassifier]] = {  # config.toml kind -> class
    "kmeans": KMeansClassifier,
    "logistic_regression": LogisticRegressionClassifier,
    "qda": QDAClassifier,
    "linear_svm": LinearSVM,
    "kernel_svm": KernelSVM,
    "xgboost": XGBoostClassifier,
}
CLASSIFIER_DISPLAY_KEYS = ("full_name", "short_name")  # config keys for figures, not the constructor


def build_embedder(spec: dict, train_texts: list[str]) -> TextEmbedder:
    """The embedder a [embedders.<name>] table describes."""
    return EMBEDDER_KINDS[spec["kind"]](train_texts, **options(spec, "name", "cache"))


def build_classifier(spec: dict, class_weight: str | None, embedder: TextEmbedder) -> TextClassifier:
    """The classifier a [classifiers.<name>] table describes, with class_weight if its kind takes one.

    Module-level, so BudgetedFitter's worker can unpickle it.
    """
    cls = CLASSIFIER_KINDS[spec["kind"]]
    kwargs = options(spec, *CLASSIFIER_DISPLAY_KEYS)
    if spec["kind"] == "qda":  # tol scales with the embedding size; see config.toml
        kwargs["tol"] = min(kwargs.pop("tol_max"), kwargs.pop("tol_per_size") / embedder.size)
    if "class_weight" in inspect.signature(cls).parameters:
        kwargs["class_weight"] = class_weight
    return cls(embedder, **kwargs)


FAMILIES = {
    KMeansClassifier: "k-means",
    LogisticRegressionClassifier: "logistic regression",
    QDAClassifier: "discriminant analysis",
    LinearSVM: "SVM",
    KernelSVM: "SVM",
    XGBoostClassifier: "gradient boosting",
}


def family(clf: TextClassifier) -> str:
    return FAMILIES[type(clf)]


class CachedEmbedder(TextEmbedder):
    """Memoizes another embedder in memory, so all classifiers share one embedding pass."""

    def __init__(self, inner: TextEmbedder):
        self.inner = inner
        self._cache: dict[str, np.ndarray] = {}

    def config(self) -> dict:
        return self.inner.config()

    @property
    def model_hash(self) -> str:
        return self.inner.model_hash

    @property
    def size(self) -> int:
        return self.inner.size

    def add(self, texts: list[str], vecs: np.ndarray) -> None:
        """Store embeddings already computed by the inner embedder."""
        self._cache.update(zip(texts, vecs))

    def _embed(self, texts: list[str]) -> np.ndarray:
        missing =list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            self._cache.update(zip(missing, self.inner.embed(missing)))
        return np.stack([self._cache[t] for t in texts])


# --- Experiment ---------------------------------------------------------------

COLUMNS = [
    "family", "macro_f1", "accuracy", "train_seconds", "predict_seconds",
    "latency_ms_mean", "latency_ms_p90", "latency_ms_p95", "latency_ms_p99", "timed_out", "config_hash",
]


def timed(fn: Callable, *args):
    """(fn(*args), seconds taken)."""
    start = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - start


def latency_ms(predict_one: Callable[[str], object], texts: list[str]) -> dict:
    """Single-text latency stats in milliseconds, after one warm-up call."""
    predict_one(texts[0])
    ms = np.array([timed(predict_one, t)[1] * 1000 for t in texts])
    return {
        "latency_ms_mean": ms.mean(),
        **{f"latency_ms_p{q}": np.percentile(ms, q) for q in (90, 95, 99)},
    }


def run(train: Split, test: Split, embedder: TextEmbedder, classifiers: dict[str, dict], latency_samples: int,
        batch_timing_samples: int, seed: int, train_budget: float, class_weight: str | None,
        cache: EmbeddingCache | None) -> pd.DataFrame:
    """One row per classifier in `classifiers` (name -> config table), plus a majority-class baseline
    and an embedding row, indexed by name.

    train_seconds and the predict/latency columns cover the classifier only (embeddings are
    cached); the embedding row holds the embedder's own batch and single-text costs, both
    measured live: predict_seconds is the time to embed `batch_timing_samples` random test
    texts in one batch, scaled to the whole test split. Batch embeddings themselves come from
    `cache` when given, which may throttle them, so they are never what gets timed. A
    classifier whose fit takes longer than `train_budget` seconds gets timed_out=True and no scores.
    """
    rng = np.random.default_rng(seed)

    def pick(n: int) -> list[str]:
        return [test.texts[i] for i in rng.choice(len(test.texts), min(n, len(test.texts)), replace=False)]

    sample, batch_sample = pick(latency_samples), pick(batch_timing_samples)

    if cache is None:
        test_vecs, train_vecs = embedder.embed(test.texts), embedder.embed(train.texts)
    else:
        test_vecs, test_hit = cache.embed(embedder, test.texts)
        train_vecs, train_hit = cache.embed(embedder, train.texts)
        print(f"embeddings in {cache.root}: test {'read' if test_hit else 'computed'}, "
              f"train {'read' if train_hit else 'computed'}")
    latency = latency_ms(lambda t: embedder.embed([t]), sample)  # also warms the embedder up
    _, batch_seconds = timed(embedder.embed, batch_sample)
    rows = [{
        "classifier": "embedding", "family": "embedder",
        "predict_seconds": batch_seconds * len(test.texts) / len(batch_sample),
        **latency, "config_hash": embedder.model_hash,
    }]
    embedder = CachedEmbedder(embedder)
    embedder.add(test.texts, test_vecs)
    embedder.add(train.texts, train_vecs)

    majority = Counter(train.labels).most_common(1)[0][0]
    baseline = [majority] * len(test.labels)
    rows.append({
        "classifier": "majority class", "family": "baseline",
        "macro_f1": f1_score(test.labels, baseline, average="macro"),
        "accuracy": accuracy_score(test.labels, baseline),
    })

    with BudgetedFitter(embedder, train.texts) as fitter:
        bar = tqdm(classifiers.items(), desc="classifiers", unit="clf")
        for name, spec in bar:
            make = partial(build_classifier, spec, class_weight)
            clf = make(embedder)
            row = {"classifier": name, "family": family(clf), "config_hash": clf.config_hash}
            bar.set_postfix_str(f"{name}: train")
            fitted = fitter.fit(make, train.texts, train.labels, train_budget)
            if fitted is None:
                tqdm.write(f"{name}: still training after the {train_budget:g}s budget, killed")
                rows.append({**row, "timed_out": True})
                continue
            clf, train_seconds = fitted
            bar.set_postfix_str(f"{name}: predict")
            pred, predict_seconds = timed(clf.predict, test.texts)
            bar.set_postfix_str(f"{name}: latency")
            rows.append({
                **row,
                "macro_f1": f1_score(test.labels, pred, average="macro"),
                "accuracy": accuracy_score(test.labels, pred),
                "train_seconds": train_seconds, "predict_seconds": predict_seconds,
                **latency_ms(lambda t: clf.predict([t]), sample),
                "timed_out": False,
            })
    return pd.DataFrame(rows).set_index("classifier").reindex(columns=COLUMNS)


# --- Main ---------------------------------------------------------------------


def make_cache() -> EmbeddingCache:
    """The embedding cache config.toml's [embedding_cache] table describes."""
    c = CONFIG["embedding_cache"]
    return EmbeddingCache(ROOT / c["dir"], chunk_size=c["chunk_size"] or None, pause_seconds=c["pause_seconds"])


def main() -> None:
    settings = CONFIG["experiment"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=CONFIG["datasets"], default=settings["datasets"],
                        help="datasets to run (default: %(default)s)")
    parser.add_argument("--embedders", nargs="+", choices=CONFIG["embedders"], default=settings["embedders"],
                        help="embedders to run (default: %(default)s)")
    parser.add_argument("--train-budget", type=float, default=settings["train_budget_seconds"], metavar="SECONDS",
                        help="wall-clock limit on each classifier's fit (default: %(default)s)")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default=settings["class_weight"],
                        help="reweight classes inversely to their frequency (default: %(default)s)")
    parser.add_argument("--results-dir", type=Path, default=Path(settings["results_dir"]),
                        help="where to write results, relative to the repo (default: %(default)s)")
    args = parser.parse_args()
    class_weight = None if args.class_weight == "none" else args.class_weight
    latency_samples = settings["latency_samples"]
    out = ROOT / args.results_dir
    out.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        train, test = load_split(dataset, "train"), load_split(dataset, "test")
        print(f"\n##### {dataset}: {len(train.texts):,} train / {len(test.texts):,} test, "
              f"train classes {dict(Counter(train.labels))}")

        for embedder_name in args.embedders:
            print(f"\n=== {embedder_name} ===")
            embedder = build_embedder(CONFIG["embedders"][embedder_name], train.texts)
            spec = CONFIG["embedders"][embedder_name]
            cache = make_cache() if spec.get("cache", True) else None
            results = run(train, test, embedder, CONFIG["classifiers"], latency_samples,
                          settings["batch_timing_samples"], settings["seed"], args.train_budget, class_weight, cache)
            print(results.drop(columns="config_hash").round(4).to_string())

            stem = f"{dataset}_{embedder_name}"
            results.to_csv(out / f"{stem}.csv", lineterminator="\n")
            metadata = {
                "dataset": dataset,
                "dataset_title": CONFIG["datasets"][dataset]["title"],
                "embedder": embedder_name,
                "embedder_config": embedder.config(),
                "n_train": len(train.texts),
                "n_test": len(test.texts),
                "latency_samples": min(latency_samples, len(test.texts)),
                "batch_timing_samples": min(settings["batch_timing_samples"], len(test.texts)),
                "train_budget_seconds": args.train_budget,
                "class_weight": class_weight,
            }
            (out / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"wrote {out / stem}.csv and .json")

            del embedder, results
            gc.collect()  # free the previous model before loading the next


if __name__ == "__main__":
    main()
