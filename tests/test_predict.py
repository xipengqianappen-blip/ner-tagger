"""Tests for predict.py bug fixes."""

import pytest
import torch
import os
import sys
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import NERPredictor
from dataset import TAG2ID, ID2TAG, NUM_TAGS
from model import NERModel


MODEL_NAME = "prajjwal1/bert-tiny"


class TestPredictBugFix:
    """Tests for bug #4: entity span off-by-one error."""

    def test_entity_span_end_correctness(self):
        """Test that entity end positions do not have off-by-one error.

        BUG: Original code used end_char + 1, but offset_mapping from HuggingFace
        tokenizer already returns the correct exclusive end index in the form
        [start, end), so adding +1 would result in one extra character being
        included in the entity text.
        """
        text = "Hello John Doe"
        # Character positions:
        # 0:H,1:e,2:l,3:l,4:o,5: ,6:J,7:o,8:h,9:n,10: ,11:D,12:o,13:e

        # Create a mock predictor
        with patch('predict.NERModel') as mock_model_cls, \
             patch('predict.AutoTokenizer') as mock_tokenizer_cls, \
             patch('predict.load_config') as mock_load_config:

            # Setup mock config
            mock_load_config.return_value = {
                "model": {"name": MODEL_NAME, "dropout": 0.1},
                "training": {"max_seq_length": 32}
            }

            # Setup mock tokenizer
            mock_tokenizer = Mock()
            mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

            # Simulate tokenization and offset mapping
            # Let's say the tokenizer produces:
            # [CLS], Hello, John, Doe, [SEP], [PAD], ...
            # with offset mapping: [(0,0), (0,5), (6,10), (11,14), (0,0), ...]
            mock_encoding = {
                "input_ids": torch.tensor([[1, 2, 3, 4, 5, 0, 0]]),
                "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0]]),
                "offset_mapping": torch.tensor([[
                    [0, 0],   # [CLS]
                    [0, 5],   # "Hello" (chars 0-4 exclusive at 5)
                    [6, 10],  # "John" (chars 6-9)
                    [11, 14], # "Doe" (chars 11-13)
                    [0, 0],   # [SEP]
                    [0, 0],   # [PAD]
                    [0, 0],   # [PAD]
                ]])
            }

            def mock_tokenize(*args, **kwargs):
                return mock_encoding

            mock_tokenizer.side_effect = mock_tokenize

            # Setup mock model
            mock_model = Mock(spec=NERModel)
            mock_model_cls.return_value = mock_model

            # Create predictions: "Hello" -> O, "John" -> B-PER, "Doe" -> I-PER
            logits = torch.zeros(1, 7, NUM_TAGS)
            logits[0, 1, TAG2ID["O"]] = 10.0          # Hello -> O
            logits[0, 2, TAG2ID["B-PER"]] = 10.0      # John -> B-PER
            logits[0, 3, TAG2ID["I-PER"]] = 10.0      # Doe -> I-PER

            mock_output = {"logits": logits}
            mock_model.return_value = mock_output

            # Create predictor (using mocks)
            with patch('predict.torch.load') as mock_torch_load:
                mock_torch_load.return_value = {}  # Empty state dict

                predictor = NERPredictor("dummy/path")
                predictor.model = mock_model
                predictor.tokenizer = mock_tokenizer
                predictor.device = torch.device("cpu")

                # Run prediction
                entities = predictor.predict(text)

                # Verify the results
                assert len(entities) == 1, f"Expected 1 entity, got {len(entities)}: {entities}"

                entity = entities[0]

                # The entity should be "John Doe"
                # Start is 6 (first character of "John")
                # End is 14 (first character after "Doe")
                # So slice text[6:14] should be "John Doe"

                # BUG: With the bug, end would be 14 + 1 = 15, giving text[6:15] = "John Doe " (with extra space)

                assert entity["label"] == "PER"
                assert entity["start"] == 6
                assert entity["end"] == 14, f"Expected end=14, got end={entity['end']}. Bug would give 15."
                assert entity["text"] == "John Doe", \
                    f"Expected 'John Doe', got '{entity['text']}'. " \
                    f"Bug would include extra character: '{text[6:15]}'"

                # Verify the span is correct
                extracted_text = text[entity["start"]:entity["end"]]
                assert extracted_text == entity["text"], \
                    f"Entity text '{entity['text']}' does not match span text '{extracted_text}'"

    def test_single_entity_span(self):
        """Test span extraction for single word entities."""
        text = "New York is great"

        with patch('predict.NERModel') as mock_model_cls, \
             patch('predict.AutoTokenizer') as mock_tokenizer_cls, \
             patch('predict.load_config') as mock_load_config:

            mock_load_config.return_value = {
                "model": {"name": MODEL_NAME, "dropout": 0.1},
                "training": {"max_seq_length": 32}
            }

            mock_tokenizer = Mock()
            mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

            # Simulate tokenization
            mock_encoding = {
                "input_ids": torch.tensor([[1, 2, 3, 4, 5, 0, 0]]),
                "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0]]),
                "offset_mapping": torch.tensor([[
                    [0, 0],     # [CLS]
                    [0, 3],     # "New" (chars 0-2)
                    [4, 8],     # "York" (chars 4-7)
                    [9, 11],    # "is"
                    [12, 17],   # "great"
                    [0, 0],     # [SEP]
                    [0, 0],
                ]])
            }

            mock_tokenizer.side_effect = lambda *args, **kwargs: mock_encoding

            # Setup mock model
            mock_model = Mock(spec=NERModel)
            mock_model_cls.return_value = mock_model

            # New -> B-LOC, York -> I-LOC, is -> O, great -> O
            logits = torch.zeros(1, 7, NUM_TAGS)
            logits[0, 1, TAG2ID["B-LOC"]] = 10.0
            logits[0, 2, TAG2ID["I-LOC"]] = 10.0
            logits[0, 3, TAG2ID["O"]] = 10.0
            logits[0, 4, TAG2ID["O"]] = 10.0

            mock_model.return_value = {"logits": logits}

            # Create predictor
            with patch('predict.torch.load'):
                predictor = NERPredictor("dummy/path")
                predictor.model = mock_model
                predictor.tokenizer = mock_tokenizer
                predictor.device = torch.device("cpu")

                entities = predictor.predict(text)

                assert len(entities) == 1
                entity = entities[0]
                assert entity["label"] == "LOC"
                assert entity["start"] == 0
                assert entity["end"] == 8  # Should be 8, bug would make it 9
                assert entity["text"] == "New York"
                assert text[entity["start"]:entity["end"]] == "New York"
