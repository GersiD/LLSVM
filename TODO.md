# TODO

- [x] Move experiment settings (datasets, embedders, classifiers and their hyperparameters, latency sample size) out of `experiment.py` into a config file (`config.toml`).
- [ ] Add a local LLM classifier (prompting a local model for the label) as a baseline, to measure the speedup of embedding + SVM over LLM inference.
- [ ] Add CI (e.g. a GitHub Actions workflow) that runs `uv run pytest` on every push and PR, and a badge in the README.
- [ ] Explore other models like fine-tuned RoBERTa for these kinds of tasks.
- [ ] Try this on more datasets.
