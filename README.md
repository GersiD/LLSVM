# LLSVM - Large Language SVM

Embed text with a small language model or bag of words model, then classify it with a classical model such as an SVM. On both of our benchmarks this matches or beats zero-shot popular LLMs, at 47–8,000× lower latency per text and with no per-call cost.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/plots/pareto-dark.png">
  <img alt="Accuracy against time per text on Emotion and SMS Spam for each embedder's three most accurate classifiers, every Pareto-frontier model and Claude; Claude is off the frontier on both" src="results/plots/pareto.png">
</picture>

Up and to the left is better. Each embedder shows its three most accurate classifiers, plus any model on the frontier; every model is in the [full table](#all-models).

- **Claude is never on the frontier.** On both datasets the frontier is made up only of embedding + classifier pipelines. On Emotion, 18 of the 21 trained models beat Claude's 60.3%; only the two k-means models on MiniLM and k-means (k=5) on TF-IDF fall below it. SMS Spam is practically solved, and there Claude sits mid-pack at 98.8%.
- **The embedder mostly sets the speed, not the classifier.** Points form columns: about 0.2 ms per text with TF-IDF, 5 ms with MiniLM and 30 ms with EmbeddingGemma 2, against 1.5–1.8 s on average per Claude request at low effort.
- **A bag of words is often enough.** On Emotion, TF-IDF with a linear SVM scores 89.1% at 0.2 ms.

Every model's accuracy, macro F1, latency and training time is in the [full table](#all-models) at the bottom.

| | SMS Spam (2 classes) | Emotion (6 classes) |
|---|---|---|
| TF-IDF + best classifier | 98.6% (linear SVM) · **0.22 ms** / text | **89.1%** (linear SVM) · **0.22 ms** / text |
| MiniLM + best classifier | 98.8% (linear SVM) · 5.0 ms / text | 74.6% (RBF SVM) · 6.6 ms / text |
| EmbeddingGemma 2 + best classifier | **99.5%** (RBF SVM) · 30.2 ms / text | 74.7% (RBF SVM) · 32.5 ms / text |
| Claude Sonnet 5.5, zero-shot | 98.8% · 1,788 ms / text | 60.3% · 1,533 ms / text |
| Always guess the most common label | 87.3% | 35.0% |

<sub>How these were measured: see [Notes](#notes) at the bottom.</sub>

Through the API at list prices, the same zero-shot Claude Sonnet 5.5 call would cost at about $200 per 1M texts (about $10 with Claude Haiku 5.5). The local pipeline has no per-call cost.

## Why this repo exists

**The idea.** Large language models (LLMs) have completely changed the world, and my personal
field of machine learning. They are the most powerful tool yet, but that does not mean that they are the only tool for
every task. LLMs are slow, expensive, and often overkill for simple classification tasks, yet many teams in production
write wrappers around their core business logic to call an LLM. What if you could get more out of less? Is there more to
ML than just calling LLMs? These are the questions that led me to create this repo.

**What we found.** On SMS Spam, the MiniLM linear SVM ties Claude at 98.8% accuracy at 360x less latency, and
EmbeddingGemma 2 with an RBF SVM edges past it at 99.5%. Emotion is the harder task, and there the classical pipeline
wins more readily: 74.6% for MiniLM against 60.3% for Claude, whose macro-F1 is 0.55. Even plain logistic regression on MiniLM embeddings (69.0%) beats it. On the language-model embeddings the classifier adds at most 2.5 ms (the RBF SVM on Emotion), while taking about 30s to train on 16,000 texts.

The biggest surprise was the simplest baseline. TF-IDF word counts with a linear SVM reach 89.1% on Emotion, beating every language-model pipeline by 14 points, and train in under a second. The catch is that TF-IDF only knows the words it saw in training: it can't tell that "glad" means "happy", so tasks that hinge on paraphrase should favor the encoders.

**Limitations.** The LLM baseline is one model with a short zero-shot prompt and low effort. Few-shot examples or more effort might close the Emotion gap. Claude's latency includes the network round trip and Claude Code's overhead. We never tested on an edge device like a phone. TF-IDF's settings (single words and word pairs, a 5,000-term vocabulary) were not tuned.

## Running it

    uv run experiment.py                            # what config.toml says (SMS Spam, every embedder)
    uv run experiment.py --datasets emotion         # flags override config.toml for one run
    uv run experiment.py --embedders tfidf          # only some embedders
    uv run experiment_claude.py --dataset emotion   # Claude baseline (asks before sending requests)

Settings live in `config.toml`: which datasets and embedders to run, each classifier's hyperparameters, the training budget per classifier, class weighting, and the Claude baseline's model, effort, prompt and cost cap. Each `experiment.py` run goes through every dataset and embedder it is given and writes `results/<dataset>_<embedder>.csv` and `results/<dataset>_<embedder>.json` for each. `experiment_claude.py` writes to `results/claude/`. Then:

    uv run results/plot_summary.py   # results/plots/pareto.png (the chart above), accuracy.png and results/all_models.md

### macOS

XGBoost and PyTorch each ship an OpenMP runtime (`libomp`), and loading both in one
process segfaults. `.env-macos` points XGBoost at PyTorch's copy. From the repo root, either
pass it per command or set it once for your shell:

    uv run --env-file .env-macos experiment.py
    export UV_ENV_FILE=.env-macos

## Notes

- **Trained vs. zero-shot.** Every classifier is trained on its dataset's labeled train split. Claude Sonnet 5.5 gets only the label names, at low effort, one request per text.
- **Accuracy** is measured on the test split: 4,000 texts for Emotion and 1,035 for SMS Spam. The table's "best classifier" rows are the most accurate of seven, picked on the test split. The Pareto chart shows each embedder's top three plus any frontier model; the [full table](#all-models) shows all seven.
- **TF-IDF** is fitted on each dataset's train split only: single words and word pairs that appear in at least 2 training texts, keeping the 5,000 most frequent.
- **Local time** is embedding + classifier for one text at a time, the mean over 100 test texts on an Apple M2 Pro laptop. The embedder picks its own device. Training time is not included.
- **Claude time** is the mean model time per request reported by headless Claude Code (the same statistic as local time). It leaves out about 1.1 s per request of CLI startup and overhead, but includes the network round trip and Claude Code's own prompt.
- **Pareto chart.** Latencies within 10% of each other count as tied, so a model is on the frontier only if nothing at least as accurate is within 10% of its speed. Some frontier points still differ by only a few test texts, so treat the exact frontier membership as noisy.

## All models

Every model on both datasets, most accurate first. Generated by `uv run results/plot_summary.py` as [results/all_models.md](results/all_models.md).

<details>
<summary>Show the full table</summary>

### Emotion (4,000 test texts)

| Embedder | Classifier | Accuracy | Macro F1 | ms / text | Train (s) |
|---|---|--:|--:|--:|--:|
| TF-IDF | SVM, linear | 89.1% | 0.850 | 0.22 | 0.4 |
| TF-IDF | XGBoost | 88.1% | 0.850 | 0.59 | 36.2 |
| TF-IDF | Logistic Regression | 85.2% | 0.789 | 0.22 | 2.7 |
| TF-IDF | SVM, RBF | 84.1% | 0.777 | 23.3 | 525.3 |
| TF-IDF | Quadratic Discriminant Analysis | 77.6% | 0.694 | 135 | 99.8 |
| EmbeddingGemma 2 | SVM, RBF | 74.7% | 0.664 | 32.5 | 48.4 |
| MiniLM | SVM, RBF | 74.6% | 0.670 | 6.59 | 28.6 |
| EmbeddingGemma 2 | SVM, linear | 74.4% | 0.679 | 30.0 | 6.8 |
| EmbeddingGemma 2 | Quadratic Discriminant Analysis | 74.0% | 0.688 | 32.3 | 0.4 |
| EmbeddingGemma 2 | XGBoost | 72.8% | 0.637 | 30.3 | 48.8 |
| EmbeddingGemma 2 | Logistic Regression | 72.6% | 0.635 | 30.0 | 0.7 |
| TF-IDF | K-Means, k=1 | 69.7% | 0.689 | 0.18 | 1.2 |
| MiniLM | Quadratic Discriminant Analysis | 69.2% | 0.642 | 5.30 | 0.1 |
| MiniLM | SVM, linear | 69.1% | 0.601 | 4.92 | 4.6 |
| MiniLM | Logistic Regression | 69.0% | 0.601 | 4.92 | 0.4 |
| MiniLM | XGBoost | 68.6% | 0.568 | 5.21 | 25.0 |
| EmbeddingGemma 2 | K-Means, k=1 | 62.3% | 0.571 | 30.0 | 0.3 |
| EmbeddingGemma 2 | K-Means, k=5 | 61.7% | 0.573 | 30.0 | 1.6 |
| — | Claude Sonnet 5.5 (zero-shot) | 60.3% | 0.554 | 1,533 | — |
| TF-IDF | K-Means, k=5 | 56.5% | 0.550 | 0.21 | 8.0 |
| MiniLM | K-Means, k=5 | 54.5% | 0.500 | 4.87 | 0.8 |
| MiniLM | K-Means, k=1 | 50.9% | 0.469 | 4.87 | 0.1 |
| — | majority class | 35.0% | 0.086 | — | — |

### SMS Spam (1,035 test texts)

| Embedder | Classifier | Accuracy | Macro F1 | ms / text | Train (s) |
|---|---|--:|--:|--:|--:|
| EmbeddingGemma 2 | SVM, RBF | 99.5% | 0.989 | 30.2 | 0.2 |
| EmbeddingGemma 2 | SVM, linear | 99.3% | 0.985 | 30.1 | 0.1 |
| EmbeddingGemma 2 | Quadratic Discriminant Analysis | 99.1% | 0.980 | 30.8 | 0.1 |
| EmbeddingGemma 2 | K-Means, k=1 | 99.0% | 0.978 | 30.0 | 0.1 |
| EmbeddingGemma 2 | K-Means, k=5 | 98.8% | 0.973 | 30.0 | 0.4 |
| MiniLM | SVM, linear | 98.8% | 0.973 | 4.96 | 0.1 |
| EmbeddingGemma 2 | XGBoost | 98.8% | 0.973 | 30.2 | 1.9 |
| — | Claude Sonnet 5.5 (zero-shot) | 98.8% | 0.973 | 1,788 | — |
| MiniLM | XGBoost | 98.7% | 0.970 | 5.09 | 1.2 |
| MiniLM | Quadratic Discriminant Analysis | 98.6% | 0.968 | 5.08 | <0.1 |
| TF-IDF | SVM, linear | 98.6% | 0.966 | 0.22 | <0.1 |
| MiniLM | SVM, RBF | 98.6% | 0.966 | 5.04 | 0.2 |
| TF-IDF | SVM, RBF | 98.5% | 0.963 | 3.34 | 6.8 |
| EmbeddingGemma 2 | Logistic Regression | 98.4% | 0.961 | 30.1 | <0.1 |
| MiniLM | Logistic Regression | 98.1% | 0.954 | 4.96 | <0.1 |
| TF-IDF | Quadratic Discriminant Analysis | 97.8% | 0.948 | 45.3 | 30.3 |
| TF-IDF | K-Means, k=1 | 97.7% | 0.949 | 0.17 | 0.4 |
| TF-IDF | XGBoost | 97.7% | 0.945 | 0.34 | 2.0 |
| TF-IDF | K-Means, k=5 | 97.5% | 0.940 | 0.18 | 2.3 |
| TF-IDF | Logistic Regression | 97.0% | 0.924 | 0.22 | 0.2 |
| MiniLM | K-Means, k=5 | 96.6% | 0.927 | 4.91 | 0.2 |
| MiniLM | K-Means, k=1 | 93.8% | 0.876 | 4.91 | <0.1 |
| — | majority class | 87.3% | 0.466 | — | — |

</details>

## Author
Hi! I'm Gersi Doko, a PhD student at the University of New Hampshire studying reinforcement learning. After my internship at
Amazon NYC where I optimized LLM inference I wanted to explore how LLMs compare to classical ML models. Then this repo
was born! Feel free to dig around, and if you have any questions or suggestions, please reach out to me at the email
located in [my resume](https://gersid.github.io/assets/pdf/resume.pdf).
