"""Tests for evaluate.py bug fixes."""

import pytest
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluate import decode_predictions
from dataset import TAG2ID, ID2TAG, NUM_TAGS, IGNORE_INDEX


class TestEvaluateBugFix:
    """Tests for bug #3: decode_predictions using wrong filter condition."""

    def test_decode_uses_labels_not_attention_mask(self):
        """Test that decode_predictions filters by labels != IGNORE_INDEX, not attention_mask.

        BUG: Original code used attention_mask[i][j] == 1 as the condition,
        which included special tokens ([CLS], [SEP]) that have attention_mask=1
        but label=IGNORE_INDEX. This caused KeyError because IGNORE_INDEX (-100)
        is not in ID2TAG mapping.
        """
        # Simulate a batch where:
        # - Position 0: [CLS] (attention_mask=1, label=IGNORE_INDEX)
        # - Position 1: Word1 (attention_mask=1, label=B-PER)
        # - Position 2: Word2 (attention_mask=1, label=O)
        # - Position 3: [SEP] (attention_mask=1, label=IGNORE_INDEX)
        # - Position 4: [PAD] (attention_mask=0, label=IGNORE_INDEX)
        batch_size = 1
        seq_len = 5

        logits = torch.zeros(batch_size, seq_len, NUM_TAGS)
        labels = torch.full((batch_size, seq_len), IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, seq_len, dtype=torch.long)

        # Set up the scenario
        labels[0, 0] = IGNORE_INDEX  # [CLS]
        labels[0, 1] = TAG2ID["B-PER"]  # First real token
        labels[0, 2] = TAG2ID["O"]      # Second real token
        labels[0, 3] = IGNORE_INDEX  # [SEP]
        labels[0, 4] = IGNORE_INDEX  # [PAD]

        attention_mask[0, 0] = 1  # [CLS] has attention_mask=1
        attention_mask[0, 1] = 1
        attention_mask[0, 2] = 1
        attention_mask[0, 3] = 1  # [SEP] has attention_mask=1
        attention_mask[0, 4] = 0  # [PAD] has attention_mask=0

        # Set logits to match labels
        logits[0, 1, TAG2ID["B-PER"]] = 10.0  # High value for B-PER
        logits[0, 2, TAG2ID["O"]] = 10.0      # High value for O

        # This should NOT raise KeyError (the bug would cause KeyError on IGNORE_INDEX)
        pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)

        # After the fix, only positions with labels != IGNORE_INDEX should be included
        # We should only have 2 tags (positions 1 and 2)
        assert len(true_tags) == 1  # One batch
        assert len(true_tags[0]) == 2  # Two valid tokens
        assert len(pred_tags[0]) == 2

        # Verify the content
        assert true_tags[0] == ["B-PER", "O"]
        assert pred_tags[0] == ["B-PER", "O"]

    def test_decode_skips_special_tokens(self):
        """Test that special tokens with IGNORE_INDEX are properly skipped."""
        batch_size = 2
        seq_len = 6

        logits = torch.zeros(batch_size, seq_len, NUM_TAGS)
        labels = torch.full((batch_size, seq_len), IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

        # Batch 0: [CLS], B-PER, O, O, [SEP], [PAD]
        labels[0, 1] = TAG2ID["B-PER"]
        labels[0, 2] = TAG2ID["O"]
        labels[0, 3] = TAG2ID["O"]
        logits[0, 1, TAG2ID["B-PER"]] = 10.0
        logits[0, 2, TAG2ID["O"]] = 10.0
        logits[0, 3, TAG2ID["O"]] = 10.0

        # Batch 1: [CLS], B-ORG, I-ORG, O, [SEP], [PAD]
        labels[1, 1] = TAG2ID["B-ORG"]
        labels[1, 2] = TAG2ID["I-ORG"]
        labels[1, 3] = TAG2ID["O"]
        logits[1, 1, TAG2ID["B-ORG"]] = 10.0
        logits[1, 2, TAG2ID["I-ORG"]] = 10.0
        logits[1, 3, TAG2ID["O"]] = 10.0

        # Should work without KeyError
        pred_tags_list, true_tags_list = decode_predictions(logits, labels, attention_mask)

        assert len(true_tags_list) == 2
        assert len(true_tags_list[0]) == 3  # B-PER, O, O
        assert len(true_tags_list[1]) == 3  # B-ORG, I-ORG, O

        # Verify no IGNORE_INDEX made it into the tags
        for tags in true_tags_list:
            for tag in tags:
                assert tag in ID2TAG.values(), f"Invalid tag found: {tag}"

    def test_decode_with_all_ignore_labels(self):
        """Test edge case where all labels are IGNORE_INDEX."""
        batch_size = 1
        seq_len = 5

        logits = torch.zeros(batch_size, seq_len, NUM_TAGS)
        labels = torch.full((batch_size, seq_len), IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

        # Should return empty lists without error
        pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)

        assert len(true_tags) == 1
        assert len(true_tags[0]) == 0
        assert len(pred_tags[0]) == 0
