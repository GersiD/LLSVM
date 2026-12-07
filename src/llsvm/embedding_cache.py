"""Embeddings saved on disk, so a rerun skips the embedding pass.

Each entry is <root>/<key>.npy with a <key>.json beside it describing it. The key is a
SHA-256 of the embedder's model_hash and the texts in order, so another model, model
revision, embedder setting, TF-IDF vocabulary or text list gets its own entry.

The cache stores no timings: callers that report embedding time measure it themselves.
That frees embedding to be throttled: with `chunk_size` and `pause_seconds`, texts are
embedded a chunk at a time with a pause after each, to keep the GPU or CPU from running
flat out.

    cache = EmbeddingCache(Path(".cache/embeddings"), chunk_size=512, pause_seconds=10)
    vecs, hit = cache.embed(embedder, texts)
"""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from llsvm.text_embedder import TextEmbedder


class EmbeddingCache:
    def __init__(self, root: Path, chunk_size: int | None = None, pause_seconds: float = 0.0):
        self.root = Path(root)
        self.chunk_size = chunk_size
        self.pause_seconds = pause_seconds

    def key(self, embedder: TextEmbedder, texts: list[str]) -> str:
        h = hashlib.sha256(embedder.model_hash.encode())
        for t in texts:
            h.update(t.encode("utf-8"))
            h.update(b"\0")  # so ["ab", "c"] and ["a", "bc"] differ
        return h.hexdigest()

    def embed(self, embedder: TextEmbedder, texts: list[str]) -> tuple[np.ndarray, bool]:
        """(embeddings of texts, whether they came from disk)."""
        key = self.key(embedder, texts)
        vecs_path, meta_path = self.root / f"{key}.npy", self.root / f"{key}.json"
        if vecs_path.exists() and meta_path.exists():
            return np.load(vecs_path), True

        vecs = self._compute(embedder, texts)
        self.root.mkdir(parents=True, exist_ok=True)
        # Write under temporary names, then rename, so an interrupted run never leaves half a file.
        tmp_vecs, tmp_meta = vecs_path.with_suffix(".npy.tmp"), meta_path.with_suffix(".json.tmp")
        with open(tmp_vecs, "wb") as f:
            np.save(f, vecs)
        tmp_meta.write_text(json.dumps({"n_texts": len(texts), "size": embedder.size,
                                        "embedder_config": embedder.config()}, indent=2) + "\n")
        os.replace(tmp_vecs, vecs_path)
        os.replace(tmp_meta, meta_path)  # the json last: an entry counts only once both exist
        return vecs, False

    def _compute(self, embedder: TextEmbedder, texts: list[str]) -> np.ndarray:
        if not self.chunk_size or len(texts) <= self.chunk_size:
            return embedder.embed(texts)
        chunks = []
        for start in range(0, len(texts), self.chunk_size):
            chunks.append(embedder.embed(texts[start:start + self.chunk_size]))
            if self.pause_seconds and start + self.chunk_size < len(texts):
                time.sleep(self.pause_seconds)
        return np.concatenate(chunks)
