import numpy as np

from fakes import FakeEmbedder
from llsvm.embedding_cache import EmbeddingCache


def test_second_call_reads_from_disk(tmp_path):
    cache, emb, texts = EmbeddingCache(tmp_path), FakeEmbedder(8), ["a", "b", "c"]
    vecs, hit = cache.embed(emb, texts)
    assert not hit
    again, hit_again = cache.embed(emb, texts)
    assert hit_again
    np.testing.assert_array_equal(again, vecs)


def test_chunked_embedding_matches_one_batch(tmp_path):
    emb, texts = FakeEmbedder(8), [f"text {i}" for i in range(10)]
    vecs, _ = EmbeddingCache(tmp_path / "a", chunk_size=3, pause_seconds=0.01).embed(emb, texts)
    np.testing.assert_array_equal(vecs, emb.embed(texts))


def test_key_depends_on_embedder_and_texts(tmp_path):
    cache = EmbeddingCache(tmp_path)
    keys = {
        cache.key(FakeEmbedder(8), ["ab", "c"]),
        cache.key(FakeEmbedder(8), ["a", "bc"]),
        cache.key(FakeEmbedder(8), ["c", "ab"]),
        cache.key(FakeEmbedder(16), ["ab", "c"]),
    }
    assert len(keys) == 4


def test_incomplete_entry_is_recomputed(tmp_path):
    cache, emb, texts = EmbeddingCache(tmp_path), FakeEmbedder(8), ["a"]
    cache.embed(emb, texts)
    (tmp_path / f"{cache.key(emb, texts)}.json").unlink()
    assert not cache.embed(emb, texts)[1]
