"""What HuggingFaceTextEmbedder hands to its model, checked with a stand-in model (fast, no download)."""

import numpy as np
import pytest

from llsvm.huggingface_text_embedder import HuggingFaceTextEmbedder


class FakeModel:
    def __init__(self, modalities):
        self.modalities = modalities
        self.inputs = None

    def encode(self, inputs, **_):
        self.inputs = inputs
        return np.zeros((len(inputs), 2), dtype=np.float32)


def embedder_with(model) -> HuggingFaceTextEmbedder:
    emb = object.__new__(HuggingFaceTextEmbedder)  # skip __init__'s download
    emb._model, emb._batch_size, emb._normalize, emb._progress = model, 32, True, False
    return emb


TEXTS = ["hello", "https://youtu.be/abc123", "photo.jpg"]


def test_text_only_model_gets_plain_strings():
    model = FakeModel(["text"])
    embedder_with(model)._embed(TEXTS)
    assert model.inputs == TEXTS


@pytest.mark.parametrize("modalities", [["text", "image"], ["text", "image", "audio", "video", "message"]])
def test_multimodal_model_gets_every_input_marked_as_text(modalities):
    # Otherwise a URL- or path-like string is fetched and decoded as an image, audio or video.
    model = FakeModel(modalities)
    embedder_with(model)._embed(TEXTS)
    assert model.inputs == [{"text": t} for t in TEXTS]
