"""
Test for Bug 2: Subword label alignment logic error.

Bug: When tokenizer splits a word into multiple subwords, subsequent subword
tokens were incorrectly assigned the original label instead of IGNORE_INDEX (-100).
This pollutes training signal and inflates token counts.

Fix: Changed to assign IGNORE_INDEX to subsequent subword tokens.
"""

import pytest
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dataset import NERDataset, TAG2ID, ID2TAG, IGNORE_INDEX
from transformers import AutoTokenizer


MODEL_NAME = "prajjwal1/bert-tiny"


class TestSubwordAlignment:
    """Tests for correct subword label alignment."""

    @pytest.fixture
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(MODEL_NAME)

    def test_special_tokens_have_ignore_index(self, tokenizer):
        """[CLS] and [SEP] should have IGNORE_INDEX labels."""
        sentences = [(["Hello"], ["O"])]
        dataset = NERDataset(sentences, tokenizer, max_length=16)
        item = dataset[0]
        
        assert item["labels"][0].item() == IGNORE_INDEX, "[CLS] should have IGNORE_INDEX"
        
        sep_pos = None
        for i, label in enumerate(item["labels"]):
            if label.item() == IGNORE_INDEX and i > 0:
                if item["attention_mask"][i].item() == 1:
                    sep_pos = i
                    break
        
        if sep_pos:
            assert item["labels"][sep_pos].item() == IGNORE_INDEX, "[SEP] should have IGNORE_INDEX"

    def test_subword_tokens_have_ignore_index(self, tokenizer):
        """Subsequent subword tokens should have IGNORE_INDEX labels."""
        sentences = [(["unbelievable"], ["B-MISC"])]
        dataset = NERDataset(sentences, tokenizer, max_length=16)
        item = dataset[0]
        
        word_ids = tokenizer(
            ["unbelievable"],
            is_split_into_words=True,
            return_tensors="pt"
        ).word_ids(batch_index=0)
        
        first_subword_idx = None
        subsequent_indices = []
        
        for idx, word_id in enumerate(word_ids):
            if word_id == 0:
                if first_subword_idx is None:
                    first_subword_idx = idx
                else:
                    subsequent_indices.append(idx)
        
        if subsequent_indices:
            for idx in subsequent_indices:
                assert item["labels"][idx].item() == IGNORE_INDEX, (
                    f"Subword at position {idx} should have IGNORE_INDEX, "
                    f"got {item['labels'][idx].item()}"
                )

    def test_first_subword_preserves_label(self, tokenizer):
        """First subword token should have the original word's label."""
        sentences = [(["John"], ["B-PER"])]
        dataset = NERDataset(sentences, tokenizer, max_length=16)
        item = dataset[0]
        
        word_ids = tokenizer(
            ["John"],
            is_split_into_words=True,
            return_tensors="pt"
        ).word_ids(batch_index=0)
        
        for idx, word_id in enumerate(word_ids):
            if word_id == 0:
                assert item["labels"][idx].item() == TAG2ID["B-PER"], (
                    f"First subword should have B-PER label, "
                    f"got {ID2TAG.get(item['labels'][idx].item(), 'UNKNOWN')}"
                )
                break

    def test_multi_word_sentence_alignment(self, tokenizer):
        """Test alignment for a sentence with multiple words."""
        sentences = [(
            ["John", "Smith", "works", "at", "Google"],
            ["B-PER", "I-PER", "O", "O", "B-ORG"]
        )]
        dataset = NERDataset(sentences, tokenizer, max_length=32)
        item = dataset[0]
        
        encoding = tokenizer(
            ["John", "Smith", "works", "at", "Google"],
            is_split_into_words=True,
            return_tensors="pt"
        )
        word_ids = encoding.word_ids(batch_index=0)
        
        word_label_map = {
            0: TAG2ID["B-PER"],
            1: TAG2ID["I-PER"],
            2: TAG2ID["O"],
            3: TAG2ID["O"],
            4: TAG2ID["B-ORG"],
        }
        
        prev_word_id = None
        for idx, word_id in enumerate(word_ids):
            if word_id is None:
                assert item["labels"][idx].item() == IGNORE_INDEX
            elif word_id != prev_word_id:
                expected_label = word_label_map[word_id]
                assert item["labels"][idx].item() == expected_label, (
                    f"First subword of word {word_id} should have label "
                    f"{ID2TAG[expected_label]}, got {ID2TAG.get(item['labels'][idx].item(), 'UNKNOWN')}"
                )
            else:
                assert item["labels"][idx].item() == IGNORE_INDEX, (
                    f"Subsequent subword of word {word_id} should have IGNORE_INDEX"
                )
            prev_word_id = word_id

    def test_no_duplicate_labels_for_subwords(self, tokenizer):
        """Ensure subwords don't duplicate the original label."""
        test_words = ["unbelievable", "preprocessing", "internationalization"]
        
        for word in test_words:
            sentences = [([word], ["B-PER"])]
            dataset = NERDataset(sentences, tokenizer, max_length=16)
            item = dataset[0]
            
            b_per_count = sum(1 for l in item["labels"] if l.item() == TAG2ID["B-PER"])
            
            assert b_per_count <= 1, (
                f"Word '{word}' has {b_per_count} B-PER labels, should be at most 1"
            )
