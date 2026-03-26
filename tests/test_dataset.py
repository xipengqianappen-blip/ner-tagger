"""Tests for dataset.py bug fixes."""

import pytest
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dataset import (
    NERDataset,
    TAG2ID,
    ID2TAG,
    IGNORE_INDEX,
)
from transformers import AutoTokenizer


MODEL_NAME = "prajjwal1/bert-tiny"


class TestDatasetBugFix:
    """Tests for bug #2: subword label alignment."""

    @pytest.fixture
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(MODEL_NAME)

    def test_subword_labels_are_ignored(self, tokenizer):
        """Test that subsequent subwords of a word get IGNORE_INDEX.

        BUG: Original code assigned the same label to all subword pieces,
        which caused the model to learn on non-initial subword positions,
        polluting the training signal.
        """
        # Use a word that will be split into subwords
        # e.g., "unhappiness" -> ["un", "happiness"] or similar depending on tokenizer
        sentences = [
            (["unhappiness"], ["B-MISC"]),  # Single word with one label
        ]
        dataset = NERDataset(sentences, tokenizer, max_length=16)
        item = dataset[0]

        # Get word_ids to understand tokenization
        encoding = tokenizer(
            ["unhappiness"],
            is_split_into_words=True,
            max_length=16,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        word_ids = encoding.word_ids(batch_index=0)

        # Find positions of the actual word (exclude <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>, [SEP], [PAD])
        # The first subword should have the label, subsequent subwords should be IGNORE_INDEX
        labels = item["labels"].tolist()

        # Find first non-None word_id position (skip [CLS])
        first_word_pos = None
        for i, wid in enumerate(word_ids):
            if wid is not None:
                first_word_pos = i
                break

        assert first_word_pos is not None, "Word was not tokenized properly"

        # First subword should have the actual label (B-MISC)
        assert labels[first_word_pos] == TAG2ID["B-MISC"]

        # Check if there are subsequent subwords for the same word
        same_word_subsequent = []
        first_word_id = word_ids[first_word_pos]
        for i in range(first_word_pos + 1, len(word_ids)):
            if word_ids[i] == first_word_id:
                same_word_subsequent.append(i)
            elif word_ids[i] is not None:
                break  # Next word starts

        if same_word_subsequent:
            # All subsequent subwords should have IGNORE_INDEX
            for pos in same_word_subsequent:
                assert labels[pos] == IGNORE_INDEX, \
                    f"Subsequent subword at position {pos} should have IGNORE_INDEX, got {labels[pos]}"

    def test_only_first_subword_has_label(self, tokenizer):
        """Test that only the first subword of each word has a label."""
        sentences = [
            (["Hello", "worldwide"], ["B-PER", "B-LOC"]),
        ]
        dataset = NERDataset(sentences, tokenizer, max_length=32)
        item = dataset[0]
        labels = item["labels"].tolist()

        encoding = tokenizer(
            ["Hello", "worldwide"],
            is_split_into_words=True,
            max_length=32,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        word_ids = encoding.word_ids(batch_index=0)

        # Count how many non-IGNORE_INDEX labels we have (should be equal to number of words + special tokens)
        # Actually, each word should have exactly one non-IGNORE_INDEX label (on its first token)
        # Special tokens (<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>, [SEP]) should have IGNORE_INDEX
        label_counts = {}
        current_word_id = None

        for wid, label in zip(word_ids, labels):
            if wid is None:
                assert label == IGNORE_INDEX, f"Special token position should have IGNORE_INDEX, got {label}"
            else:
                if wid != current_word_id:
                    # First token of a new word - should have a valid label
                    current_word_id = wid
                    assert label != IGNORE_INDEX, f"First token of word {wid} should not be IGNORE_INDEX"
                else:
                    # Subsequent token of same word - should be IGNORE_INDEX
                    assert label == IGNORE_INDEX, f"Subsequent token of word {wid} should be IGNORE_INDEX"

    def test_special_tokens_have_ignore_index(self, tokenizer):
        """Test that [CLS] and [SEP] tokens have IGNORE_INDEX."""
        sentences = [(["Hello"], ["O"])]
        dataset = NERDataset(sentences, tokenizer, max_length=16)
        item = dataset[0]
        labels = item["labels"].tolist()

        # First token is [CLS]
        assert labels[0] == IGNORE_INDEX

        # Find [SEP] position (where label becomes IGNORE_INDEX after the word)
        # This is already covered in the word_ids None check above
