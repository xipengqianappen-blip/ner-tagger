"""
Test for Bug 3: Evaluation decode predictions KeyError.

Bug: decode_predictions used attention_mask to filter tokens, but [CLS] and [SEP]
have attention_mask=1 and label=IGNORE_INDEX. When trying to lookup ID2TAG[-100],
it raises KeyError.

Fix: Changed filter condition from attention_mask[i][j] == 1 to
labels[i][j].item() != IGNORE_INDEX.
"""

import pytest
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluate import decode_predictions
from dataset import TAG2ID, ID2TAG, NUM_TAGS, IGNORE_INDEX


class TestDecodePredictions:
    """Tests for decode_predictions function."""

    def test_no_keyerror_with_special_tokens(self):
        """Ensure no KeyError when decoding sequences with special tokens."""
        batch_size = 1
        seq_len = 8
        
        logits = torch.zeros(batch_size, seq_len, NUM_TAGS)
        labels = torch.tensor([[
            IGNORE_INDEX,
            TAG2ID["B-PER"],
            TAG2ID["I-PER"],
            TAG2ID["O"],
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
        ]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
        
        logits[0, 1, TAG2ID["B-PER"]] = 10.0
        logits[0, 2, TAG2ID["I-PER"]] = 10.0
        logits[0, 3, TAG2ID["O"]] = 10.0
        
        try:
            pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)
        except KeyError as e:
            pytest.fail(f"KeyError raised: {e}")
        
        assert len(pred_tags) == 1
        assert len(true_tags) == 1

    def test_correct_filtering_of_special_tokens(self):
        """Verify special tokens are excluded from output."""
        logits = torch.zeros(1, 6, NUM_TAGS)
        labels = torch.tensor([[
            IGNORE_INDEX,
            TAG2ID["B-PER"],
            TAG2ID["O"],
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
        ]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
        
        logits[0, 1, TAG2ID["B-PER"]] = 10.0
        logits[0, 2, TAG2ID["O"]] = 10.0
        
        pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)
        
        assert len(pred_tags[0]) == 2, "Should have 2 predictions (excluding special tokens)"
        assert len(true_tags[0]) == 2, "Should have 2 true labels (excluding special tokens)"
        
        assert true_tags[0] == ["B-PER", "O"]

    def test_predictions_match_expected(self):
        """Test that predictions are correctly decoded."""
        logits = torch.zeros(1, 5, NUM_TAGS)
        labels = torch.tensor([[
            IGNORE_INDEX,
            TAG2ID["B-ORG"],
            TAG2ID["I-ORG"],
            TAG2ID["O"],
            IGNORE_INDEX,
        ]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 1]])
        
        logits[0, 1, TAG2ID["B-ORG"]] = 10.0
        logits[0, 2, TAG2ID["I-ORG"]] = 10.0
        logits[0, 3, TAG2ID["O"]] = 10.0
        
        pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)
        
        assert pred_tags[0] == ["B-ORG", "I-ORG", "O"]
        assert true_tags[0] == ["B-ORG", "I-ORG", "O"]

    def test_batch_processing(self):
        """Test decoding with multiple batch items."""
        batch_size = 2
        seq_len = 6
        
        logits = torch.zeros(batch_size, seq_len, NUM_TAGS)
        labels = torch.tensor([[
            IGNORE_INDEX,
            TAG2ID["B-PER"],
            TAG2ID["O"],
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
        ], [
            IGNORE_INDEX,
            TAG2ID["B-LOC"],
            TAG2ID["I-LOC"],
            TAG2ID["O"],
            IGNORE_INDEX,
            IGNORE_INDEX,
        ]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]])
        
        logits[0, 1, TAG2ID["B-PER"]] = 10.0
        logits[0, 2, TAG2ID["O"]] = 10.0
        logits[1, 1, TAG2ID["B-LOC"]] = 10.0
        logits[1, 2, TAG2ID["I-LOC"]] = 10.0
        logits[1, 3, TAG2ID["O"]] = 10.0
        
        pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)
        
        assert len(pred_tags) == 2
        assert len(true_tags) == 2
        assert pred_tags[0] == ["B-PER", "O"]
        assert pred_tags[1] == ["B-LOC", "I-LOC", "O"]

    def test_empty_sequence_handling(self):
        """Test handling of sequences with all IGNORE_INDEX labels."""
        logits = torch.zeros(1, 4, NUM_TAGS)
        labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]])
        attention_mask = torch.tensor([[1, 1, 0, 0]])
        
        pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)
        
        assert pred_tags[0] == []
        assert true_tags[0] == []

    def test_ignore_index_not_in_id2tag(self):
        """Verify that IGNORE_INDEX is not a valid key in ID2TAG."""
        assert IGNORE_INDEX not in ID2TAG, (
            f"IGNORE_INDEX ({IGNORE_INDEX}) should not be in ID2TAG"
        )
        assert -100 not in ID2TAG, "-100 should not be in ID2TAG"
