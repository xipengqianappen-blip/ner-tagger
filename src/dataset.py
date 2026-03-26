"""Dataset module for NER with subword token alignment."""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


# BIO tag set for NER
TAG_LIST = [
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC",
    "B-MISC", "I-MISC",
]

TAG2ID = {tag: idx for idx, tag in enumerate(TAG_LIST)}
ID2TAG = {idx: tag for tag, idx in TAG2ID.items()}
NUM_TAGS = len(TAG_LIST)

# Special label id for tokens we don't want to compute loss on
IGNORE_INDEX = -100


def read_conll_file(filepath: str):
    """
    Read CoNLL-format file.

    Returns:
        List of (tokens, tags) tuples, one per sentence.
    """
    sentences = []
    tokens, tags = [], []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sentences.append((tokens, tags))
                    tokens, tags = [], []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    tokens.append(parts[0])
                    tags.append(parts[1])

    # Don't forget last sentence if file doesn't end with blank line
    if tokens:
        sentences.append((tokens, tags))

    return sentences


class NERDataset(Dataset):
    """Dataset for token classification / NER."""

    def __init__(self, sentences, tokenizer, max_length=128):
        """
        Args:
            sentences: List of (tokens, tags) tuples
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        tokens, tags = self.sentences[idx]
        tag_ids = [TAG2ID.get(t, TAG2ID["O"]) for t in tags]

        # Tokenize with word-level alignment
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Align labels to subword tokens
        word_ids = encoding.word_ids(batch_index=0)
        aligned_labels = []
        previous_word_id = None

        for word_id in word_ids:
            if word_id is None:
                # Special tokens ([CLS], [SEP], [PAD])
                aligned_labels.append(IGNORE_INDEX)
            elif word_id != previous_word_id:
                # First subword of a new word — use the original label
                aligned_labels.append(tag_ids[word_id])
            else:
                # Subsequent subword of the same word
                # BUG #1: should be IGNORE_INDEX (-100) so loss ignores subword continuations
                # Using the same label as the first subword inflates token count
                # and teaches the model to predict B-tags on subword pieces
                aligned_labels.append(tag_ids[word_id])
            previous_word_id = word_id

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }


def load_data(config: dict):
    """Load train and validation datasets."""
    model_name = config["model"]["name"]
    max_length = config["training"]["max_seq_length"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_sentences = read_conll_file(config["data"]["train_path"])
    val_sentences = read_conll_file(config["data"]["val_path"])

    train_dataset = NERDataset(train_sentences, tokenizer, max_length)
    val_dataset = NERDataset(val_sentences, tokenizer, max_length)

    return train_dataset, val_dataset, tokenizer


def create_dataloaders(train_dataset, val_dataset, batch_size):
    """Create DataLoader instances."""
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader
