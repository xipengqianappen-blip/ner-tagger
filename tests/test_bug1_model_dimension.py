"""
Test for Bug 1: Model classifier input dimension mismatch.

Bug: The classifier layer was defined with hidden_size * 2 instead of hidden_size,
causing RuntimeError: mat1 and mat2 shapes cannot be multiplied.

Fix: Changed to use hidden_size directly.
"""

import pytest
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from model import NERModel
from dataset import NUM_TAGS


MODEL_NAME = "prajjwal1/bert-tiny"


class TestModelDimension:
    """Tests for model classifier dimension correctness."""

    def test_classifier_input_dimension(self):
        """Verify classifier input dimension matches transformer hidden size."""
        model = NERModel(MODEL_NAME, num_labels=NUM_TAGS)
        
        expected_hidden_size = model.config.hidden_size
        actual_input_dim = model.classifier.in_features
        
        assert actual_input_dim == expected_hidden_size, (
            f"Classifier input dim {actual_input_dim} does not match "
            f"transformer hidden size {expected_hidden_size}"
        )

    def test_forward_pass_no_crash(self):
        """Test that forward pass completes without dimension error."""
        model = NERModel(MODEL_NAME, num_labels=NUM_TAGS)
        model.eval()
        
        batch_size = 2
        seq_len = 16
        
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        assert "logits" in outputs
        assert outputs["logits"].shape == (batch_size, seq_len, NUM_TAGS)

    def test_forward_with_labels(self):
        """Test forward pass with labels computes loss correctly."""
        model = NERModel(MODEL_NAME, num_labels=NUM_TAGS)
        model.eval()
        
        batch_size = 2
        seq_len = 16
        
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        labels = torch.randint(0, NUM_TAGS, (batch_size, seq_len))
        
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
        
        assert "loss" in outputs
        assert outputs["loss"].item() >= 0

    def test_hidden_state_dimension_matches_classifier(self):
        """Verify transformer output dimension matches classifier expectation."""
        from transformers import AutoModel, AutoConfig
        
        config = AutoConfig.from_pretrained(MODEL_NAME)
        transformer = AutoModel.from_pretrained(MODEL_NAME)
        
        input_ids = torch.randint(0, 1000, (1, 10))
        attention_mask = torch.ones(1, 10, dtype=torch.long)
        
        with torch.no_grad():
            outputs = transformer(input_ids=input_ids, attention_mask=attention_mask)
        
        hidden_size = outputs.last_hidden_state.shape[-1]
        
        model = NERModel(MODEL_NAME, num_labels=NUM_TAGS)
        classifier_input_dim = model.classifier.in_features
        
        assert hidden_size == classifier_input_dim == config.hidden_size, (
            f"Dimension mismatch: transformer outputs {hidden_size}, "
            f"classifier expects {classifier_input_dim}, config says {config.hidden_size}"
        )
