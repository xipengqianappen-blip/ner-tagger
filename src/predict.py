"""Inference pipeline for NER prediction with entity extraction."""

import torch
from transformers import AutoTokenizer

from model import NERModel
from dataset import TAG2ID, ID2TAG, NUM_TAGS
from utils import load_config, get_device


class NERPredictor:
    """NER prediction and entity extraction pipeline."""

    def __init__(self, model_path: str):
        self.device = get_device()

        # Load config
        self.config = load_config(f"{model_path}/config.yaml")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Load model
        self.model = NERModel(
            model_name=self.config["model"]["name"],
            num_labels=NUM_TAGS,
            dropout=self.config["model"]["dropout"],
        )
        self.model.load_state_dict(
            torch.load(f"{model_path}/model.pt", map_location=self.device)
        )
        self.model.to(self.device)
        self.model.eval()

        self.max_length = self.config["training"]["max_seq_length"]

    def predict(self, text: str) -> list:
        """
        Predict named entities in a text string.

        Args:
            text: Raw input text

        Returns:
            List of entity dicts: [{'text': ..., 'label': ..., 'start': ..., 'end': ...}]
        """
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )

        offset_mapping = encoding.pop("offset_mapping")[0]  # [seq_len, 2]

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]  # [1, seq_len, num_tags]
            preds = torch.argmax(logits, dim=-1)[0]  # [seq_len]

        # Extract entities from BIO tags
        entities = []
        current_entity = None

        for idx in range(len(preds)):
            # Skip special tokens (offset is (0, 0) for [CLS], [SEP], [PAD])
            start_char, end_char = offset_mapping[idx].tolist()
            if start_char == 0 and end_char == 0:
                # If we were building an entity, close it
                if current_entity is not None:
                    entities.append(current_entity)
                    current_entity = None
                continue

            tag = ID2TAG[preds[idx].item()]

            if tag.startswith("B-"):
                # Start of a new entity — save previous if exists
                if current_entity is not None:
                    entities.append(current_entity)

                label = tag[2:]
                current_entity = {
                    "text": text[start_char:end_char],
                    "label": label,
                    "start": start_char,
                    # BUG #4: should be `end_char` not `end_char + 1`
                    # offset_mapping already gives the correct exclusive end index
                    # adding +1 causes entity spans to include one extra character
                    "end": end_char + 1,
                }

            elif tag.startswith("I-") and current_entity is not None:
                label = tag[2:]
                if label == current_entity["label"]:
                    # Extend current entity
                    current_entity["text"] = text[current_entity["start"]:end_char]
                    current_entity["end"] = end_char + 1  # same bug propagated
                else:
                    # Label mismatch — close current, skip this token
                    entities.append(current_entity)
                    current_entity = None

            else:
                # O tag or I- without matching B-
                if current_entity is not None:
                    entities.append(current_entity)
                    current_entity = None

        # Don't forget the last entity
        if current_entity is not None:
            entities.append(current_entity)

        return entities

    def predict_batch(self, texts: list) -> list:
        """Predict entities for a batch of texts."""
        return [self.predict(text) for text in texts]


def main():
    """Demo inference."""
    import sys

    model_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/best_model"
    predictor = NERPredictor(model_path)

    demo_texts = [
        "Apple CEO Tim Cook announced new products in San Francisco.",
        "The European Union held meetings in Brussels with Angela Merkel.",
        "Google and Microsoft are competing in the AI market.",
        "Lionel Messi scored a hat-trick for Inter Miami in the MLS Cup.",
    ]

    print("\nNER Prediction Results")
    print("=" * 70)

    for text in demo_texts:
        entities = predictor.predict(text)
        print(f"\nText: {text}")
        if entities:
            for ent in entities:
                print(f"  → [{ent['label']}] \"{ent['text']}\" (chars {ent['start']}:{ent['end']})")
        else:
            print("  → No entities found")


if __name__ == "__main__":
    main()
