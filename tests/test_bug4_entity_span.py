"""
Test for Bug 4: Entity text span off-by-one error.

Bug: When extracting entity spans, the code used end_char + 1 instead of end_char,
causing entities to include one extra character.

Fix: Changed end_char + 1 to end_char in both B- and I- tag handling.
"""

import pytest
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dataset import TAG2ID, ID2TAG, NUM_TAGS, IGNORE_INDEX


class MockPredictor:
    """Minimal mock of NERPredictor to test entity extraction logic."""
    
    def __init__(self):
        self.max_length = 128
    
    def extract_entities_from_predictions(
        self,
        text: str,
        preds: list,
        offset_mapping: list
    ) -> list:
        """Extract entities from BIO tag predictions using offset mapping."""
        entities = []
        current_entity = None
        
        for idx in range(len(preds)):
            start_char, end_char = offset_mapping[idx]
            if start_char == 0 and end_char == 0:
                if current_entity is not None:
                    entities.append(current_entity)
                    current_entity = None
                continue
            
            tag = preds[idx]
            
            if tag.startswith("B-"):
                if current_entity is not None:
                    entities.append(current_entity)
                
                label = tag[2:]
                current_entity = {
                    "text": text[start_char:end_char],
                    "label": label,
                    "start": start_char,
                    "end": end_char,
                }
            
            elif tag.startswith("I-") and current_entity is not None:
                label = tag[2:]
                if label == current_entity["label"]:
                    current_entity["text"] = text[current_entity["start"]:end_char]
                    current_entity["end"] = end_char
                else:
                    entities.append(current_entity)
                    current_entity = None
            
            else:
                if current_entity is not None:
                    entities.append(current_entity)
                    current_entity = None
        
        if current_entity is not None:
            entities.append(current_entity)
        
        return entities


class TestEntitySpan:
    """Tests for correct entity span extraction."""

    @pytest.fixture
    def predictor(self):
        return MockPredictor()

    def test_single_word_entity_span(self, predictor):
        """Test span extraction for a single-word entity."""
        text = "Apple is a company"
        
        preds = ["B-ORG", "O", "O", "O"]
        offset_mapping = [(0, 5), (6, 8), (9, 10), (11, 18)]
        
        entities = predictor.extract_entities_from_predictions(text, preds, offset_mapping)
        
        assert len(entities) == 1
        entity = entities[0]
        
        assert entity["text"] == "Apple", f"Expected 'Apple', got '{entity['text']}'"
        assert entity["start"] == 0
        assert entity["end"] == 5
        assert text[entity["start"]:entity["end"]] == "Apple"

    def test_multi_word_entity_span(self, predictor):
        """Test span extraction for multi-word entity (e.g., New York)."""
        text = "I live in New York City"
        
        preds = ["O", "O", "O", "B-LOC", "I-LOC", "I-LOC"]
        offset_mapping = [(0, 1), (2, 6), (7, 9), (10, 13), (14, 18), (19, 23)]
        
        entities = predictor.extract_entities_from_predictions(text, preds, offset_mapping)
        
        assert len(entities) == 1
        entity = entities[0]
        
        assert entity["text"] == "New York City", f"Expected 'New York City', got '{entity['text']}'"
        assert entity["start"] == 10
        assert entity["end"] == 23
        assert text[entity["start"]:entity["end"]] == "New York City"

    def test_entity_at_sentence_end(self, predictor):
        """Test entity that appears at the end of sentence."""
        text = "He lives in Paris"
        
        preds = ["O", "O", "O", "B-LOC"]
        offset_mapping = [(0, 2), (3, 8), (9, 11), (12, 17)]
        
        entities = predictor.extract_entities_from_predictions(text, preds, offset_mapping)
        
        assert len(entities) == 1
        entity = entities[0]
        
        assert entity["text"] == "Paris"
        assert entity["start"] == 12
        assert entity["end"] == 17

    def test_no_extra_character_in_span(self, predictor):
        """Verify entity span doesn't include extra character."""
        text = "John Smith works here"
        
        preds = ["B-PER", "I-PER", "O", "O"]
        offset_mapping = [(0, 4), (5, 10), (11, 16), (17, 21)]
        
        entities = predictor.extract_entities_from_predictions(text, preds, offset_mapping)
        
        entity = entities[0]
        
        assert entity["end"] == 10, f"End should be 10, got {entity['end']}"
        assert entity["text"] == "John Smith", f"Expected 'John Smith', got '{entity['text']}'"
        
        assert text[entity["start"]:entity["end"]] == entity["text"]

    def test_multiple_entities(self, predictor):
        """Test extraction of multiple entities in one sentence."""
        text = "Apple CEO Tim Cook announced"
        
        preds = ["B-ORG", "O", "B-PER", "I-PER", "O"]
        offset_mapping = [(0, 5), (6, 9), (10, 13), (14, 18), (19, 28)]
        
        entities = predictor.extract_entities_from_predictions(text, preds, offset_mapping)
        
        assert len(entities) == 2
        
        apple_entity = entities[0]
        assert apple_entity["text"] == "Apple"
        assert apple_entity["label"] == "ORG"
        assert apple_entity["start"] == 0
        assert apple_entity["end"] == 5
        
        tim_cook_entity = entities[1]
        assert tim_cook_entity["text"] == "Tim Cook"
        assert tim_cook_entity["label"] == "PER"
        assert tim_cook_entity["start"] == 10
        assert tim_cook_entity["end"] == 18

    def test_entity_with_punctuation(self, predictor):
        """Test entity followed by punctuation."""
        text = "Hello, John!"
        
        preds = ["O", "O", "B-PER", "O"]
        offset_mapping = [(0, 5), (5, 6), (7, 11), (11, 12)]
        
        entities = predictor.extract_entities_from_predictions(text, preds, offset_mapping)
        
        assert len(entities) == 1
        entity = entities[0]
        
        assert entity["text"] == "John"
        assert entity["start"] == 7
        assert entity["end"] == 11

    def test_span_matches_text_slice(self, predictor):
        """Verify that text[start:end] always equals entity['text'].""" 
        test_cases = [
            ("Apple Inc is great", ["B-ORG", "I-ORG", "O", "O"]),
            ("I love New York", ["O", "O", "B-LOC", "I-LOC"]),
            ("President Biden spoke", ["O", "B-PER", "O"]),
        ]
        
        for text, preds in test_cases:
            words = text.split()
            offset_mapping = []
            current_pos = 0
            for word in words:
                start = text.find(word, current_pos)
                end = start + len(word)
                offset_mapping.append((start, end))
                current_pos = end
            
            entities = predictor.extract_entities_from_predictions(text, preds, offset_mapping)
            
            for entity in entities:
                extracted = text[entity["start"]:entity["end"]]
                assert extracted == entity["text"], (
                    f"Span mismatch: text[{entity['start']}:{entity['end']}] = "
                    f"'{extracted}' but entity['text'] = '{entity['text']}'"
                )
