"""Unit tests for the NER tagger."""

import pytest
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from model import NERModel
from dataset import (
    NERDataset,
    read_conll_file,
    TAG2ID,
    ID2TAG,
    NUM_TAGS,
    IGNORE_INDEX,
)
from evaluate import decode_predictions, compute_metrics
from utils import set_seed
from transformers import AutoTokenizer


MODEL_NAME = "prajjwal1/bert-tiny"


class TestConLLReader:
    """Tests for CoNLL format file reading."""

    def test_read_sample_file(self):
        """Test reading the sample training file."""
        data_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_train.txt")
        if os.path.exists(data_path):
            sentences = read_conll_file(data_path)
            assert len(sentences) > 0
            tokens, tags = sentences[0]
            assert len(tokens) == len(tags)
            assert all(t in TAG2ID for t in tags)

    def test_empty_lines_split_sentences(self):
        """Test that blank lines correctly split sentences."""
        import tempfile
        content = "Hello B-PER\nWorld O\n\nFoo O\nBar B-LOC\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            sentences = read_conll_file(f.name)
        os.unlink(f.name)

        assert len(sentences) == 2
        assert sentences[0] == (["Hello", "World"], ["B-PER", "O"])
        assert sentences[1] == (["Foo", "Bar"], ["O", "B-LOC"])


class TestTagMapping:
    """Tests for BIO tag encoding."""

    def test_all_tags_present(self):
        """Test completeness of tag set."""
        assert "O" in TAG2ID
        for prefix in ["B-", "I-"]:
            for entity in ["PER", "ORG", "LOC", "MISC"]:
                assert f"{prefix}{entity}" in TAG2ID

    def test_roundtrip(self):
        """Test ID ↔ tag roundtrip."""
        for tag, idx in TAG2ID.items():
            assert ID2TAG[idx] == tag

    def test_num_tags(self):
        assert NUM_TAGS == 9  # O + 4 entity types × 2 (B/I)


class TestNERDataset:
    """Tests for the NER dataset."""

    @pytest.fixture
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(MODEL_NAME)

    def test_dataset_length(self, tokenizer):
        sentences = [
            (["Hello", "world"], ["B-PER", "O"]),
            (["Foo", "bar"], ["O", "B-LOC"]),
        ]
        dataset = NERDataset(sentences, tokenizer, max_length=32)
        assert len(dataset) == 2

    def test_item_shapes(self, tokenizer):
        sentences = [(["Apple", "is", "great"], ["B-ORG", "O", "O"])]
        dataset = NERDataset(sentences, tokenizer, max_length=32)
        item = dataset[0]

        assert item["input_ids"].shape == (32,)
        assert item["attention_mask"].shape == (32,)
        assert item["labels"].shape == (32,)

    def test_special_tokens_ignored(self, tokenizer):
        """[CLS] and [SEP] should have IGNORE_INDEX labels."""
        sentences = [(["Hello"], ["O"])]
        dataset = NERDataset(sentences, tokenizer, max_length=16)
        item = dataset[0]

        # First token is [CLS]
        assert item["labels"][0].item() == IGNORE_INDEX


class TestNERModel:
    """Tests for the NER model."""

    @pytest.fixture
    def model(self):
        return NERModel(MODEL_NAME, num_labels=NUM_TAGS)

    @pytest.fixture
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(MODEL_NAME)

    def test_output_shape(self, model, tokenizer):
        """Test logits have correct shape [batch, seq_len, num_tags]."""
        encoding = tokenizer("Hello world", return_tensors="pt", padding="max_length", max_length=16)
        with torch.no_grad():
            outputs = model(encoding["input_ids"], encoding["attention_mask"])

        assert outputs["logits"].shape == (1, 16, NUM_TAGS)

    def test_loss_computation(self, model, tokenizer):
        """Test loss is computed when labels provided."""
        encoding = tokenizer("Hello world", return_tensors="pt", padding="max_length", max_length=16)
        labels = torch.full((1, 16), IGNORE_INDEX, dtype=torch.long)
        labels[0, 1] = TAG2ID["O"]  # set one real label

        with torch.no_grad():
            outputs = model(encoding["input_ids"], encoding["attention_mask"], labels=labels)

        assert "loss" in outputs
        assert outputs["loss"].dim() == 0

    def test_freeze_transformer(self, model):
        model.freeze_transformer(True)
        for p in model.transformer.parameters():
            assert not p.requires_grad
        for p in model.classifier.parameters():
            assert p.requires_grad


class TestDecoding:
    """Tests for prediction decoding."""

    def test_perfect_decode(self):
        """Test decoding with matching predictions."""
        # Simulate batch_size=1, seq_len=5
        logits = torch.zeros(1, 5, NUM_TAGS)
        labels = torch.tensor([[IGNORE_INDEX, TAG2ID["B-PER"], TAG2ID["O"], IGNORE_INDEX, IGNORE_INDEX]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 0]])

        # Set logits to predict correctly
        logits[0, 1, TAG2ID["B-PER"]] = 10.0
        logits[0, 2, TAG2ID["O"]] = 10.0

        pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)
        assert len(pred_tags) == 1
        assert len(true_tags) == 1


class TestUtils:
    """Tests for utility functions."""

    def test_seed_reproducibility(self):
        set_seed(42)
        a = torch.randn(5)
        set_seed(42)
        b = torch.randn(5)
        assert torch.equal(a, b)
