"""Embeddings saved on disk, so a rerun skips the embedding pass.

Each entry is <root>/<key>.npy with a <key>.json beside it. The key is a SHA-256 of the
embedder's model_hash and the texts in order, so another model, model revision, embedder
setting, TF-IDF vocabulary or text list gets its own entry. The json records how long the
embedding took when it was computed, so a run that hits the cache can still report it.

    cache = EmbeddingCache(Path(".cache/embeddings"))
    vecs, seconds, hit = cache.embed(embedder, texts)
"""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from llsvm.text_embedder import TextEmbedder


class EmbeddingCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def key(self, embedder: TextEmbedder, texts: list[str]) -> str:
        h = hashlib.sha256(embedder.model_hash.encode())
        for t in texts:
            h.update(t.encode("utf-8"))
            h.update(b"\0")  # so ["ab", "c"] and ["a", "bc"] differ
        return h.hexdigest()

    def embed(self, embedder: TextEmbedder, texts: list[str]) -> tuple[np.ndarray, float, bool]:
        """(embeddings of texts, seconds embedding them took when computed, whether they came from disk)."""
        key = self.key(embedder, texts)
        vecs_path, meta_path = self.root / f"{key}.npy", self.root / f"{key}.json"
        if vecs_path.exists() and meta_path.exists():
            return np.load(vecs_path), json.loads(meta_path.read_text())["seconds"], True

        start = time.perf_counter()
        vecs = embedder.embed(texts)
        seconds = time.perf_counter() - start

        self.root.mkdir(parents=True, exist_ok=True)
        # Write under temporary names, then rename, so an interrupted run never leaves half a file.
        tmp_vecs, tmp_meta = vecs_path.with_suffix(".npy.tmp"), meta_path.with_suffix(".json.tmp")
        with open(tmp_vecs, "wb") as f:
            np.save(f, vecs)
        tmp_meta.write_text(json.dumps({"seconds": seconds, "n_texts": len(texts), "size": embedder.size,
                                        "embedder_config": embedder.config()}, indent=2) + "\n")
        os.replace(tmp_vecs, vecs_path)
        os.replace(tmp_meta, meta_path)  # the json last: an entry counts only once both exist
        return vecs, seconds, False
