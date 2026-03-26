"""Tests for model.py bug fixes."""

import pytest
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from model import NERModel
from dataset import NUM_TAGS
from transformers import AutoTokenizer


MODEL_NAME = "prajjwal1/bert-tiny"


class TestModelBugFix:
    """Tests for bug #1: hidden_size dimension mismatch."""

    @pytest.fixture
    def model(self):
        return NERModel(MODEL_NAME, num_labels=NUM_TAGS)

    @pytest.fixture
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(MODEL_NAME)

    def test_classifier_input_dimension(self, model):
        """Test that classifier input dimension matches hidden_size (not hidden_size * 2)."""
        # BUG: Original code used hidden_size * 2 which caused shape mismatch
        assert model.classifier.in_features == model.config.hidden_size
        assert model.classifier.in_features != model.config.hidden_size * 2

    def test_forward_pass_no_shape_error(self, model, tokenizer):
        """Test that forward pass works without RuntimeError due to shape mismatch."""
        # This would fail with "mat1 and mat2 shapes cannot be multiplied" before the fix
        encoding = tokenizer(
            "Hello world",
            return_tensors="pt",
            padding="max_length",
            max_length=16
        )

        # This should not raise RuntimeError
        with torch.no_grad():
            outputs = model(encoding["input_ids"], encoding["attention_mask"])

        assert outputs["logits"].shape == (1, 16, NUM_TAGS)

    def test_forward_pass_with_labels(self, model, tokenizer):
        """Test forward pass with labels works correctly."""
        encoding = tokenizer(
            "Hello world",
            return_tensors="pt",
            padding="max_length",
            max_length=16
        )
        labels = torch.randint(0, NUM_TAGS, (1, 16))

        with torch.no_grad():
            outputs = model(
                encoding["input_ids"],
                encoding["attention_mask"],
                labels=labels
            )

        assert "loss" in outputs
        assert outputs["loss"].dim() == 0  # scalar loss
