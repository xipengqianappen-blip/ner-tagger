"""Evaluation using seqeval for entity-level metrics."""

import argparse
import torch
import numpy as np
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from dataset import NERDataset, read_conll_file, TAG2ID, ID2TAG, IGNORE_INDEX
from model import NERModel
from utils import load_config, get_device
from transformers import AutoTokenizer


def decode_predictions(logits, labels, attention_mask):
    """
    Convert model logits and aligned labels back to tag sequences.
    Only keeps positions where label != IGNORE_INDEX.

    Args:
        logits: [batch, seq_len, num_tags]
        labels: [batch, seq_len]
        attention_mask: [batch, seq_len]

    Returns:
        (list of pred tag lists, list of true tag lists)
    """
    preds = torch.argmax(logits, dim=-1)  # [batch, seq_len]

    all_pred_tags = []
    all_true_tags = []

    for i in range(labels.shape[0]):
        pred_tags = []
        true_tags = []

        for j in range(labels.shape[1]):
            # BUG #3: condition is wrong — should be `labels[i][j] != IGNORE_INDEX`
            # Using `attention_mask` instead means we include [CLS]/[SEP] tokens
            # (which have attention_mask=1 but label=IGNORE_INDEX),
            # introducing garbage predictions and inflating O-tag counts
            if attention_mask[i][j] == 1:
                true_tags.append(ID2TAG[labels[i][j].item()])
                pred_tags.append(ID2TAG[preds[i][j].item()])

        all_pred_tags.append(pred_tags)
        all_true_tags.append(true_tags)

    return all_pred_tags, all_true_tags


def compute_metrics(true_tags, pred_tags):
    """Compute entity-level NER metrics using seqeval."""
    return {
        "precision": precision_score(true_tags, pred_tags),
        "recall": recall_score(true_tags, pred_tags),
        "f1": f1_score(true_tags, pred_tags),
    }


@torch.no_grad()
def evaluate_model(model_path: str, data_path: str):
    """Full evaluation pipeline."""
    device = get_device()

    # Load config & tokenizer
    config = load_config(f"{model_path}/config.yaml")
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Load model
    from dataset import NUM_TAGS
    model = NERModel(
        model_name=config["model"]["name"],
        num_labels=NUM_TAGS,
        dropout=config["model"]["dropout"],
    )
    model.load_state_dict(torch.load(f"{model_path}/model.pt", map_location=device))
    model.to(device)
    model.eval()

    # Load data
    sentences = read_conll_file(data_path)
    dataset = NERDataset(sentences, tokenizer, config["training"]["max_seq_length"])

    all_true_tags = []
    all_pred_tags = []

    for i in range(len(dataset)):
        sample = dataset[i]
        input_ids = sample["input_ids"].unsqueeze(0).to(device)
        attention_mask = sample["attention_mask"].unsqueeze(0).to(device)
        labels = sample["labels"].unsqueeze(0).to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs["logits"]

        pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)
        all_pred_tags.extend(pred_tags)
        all_true_tags.extend(true_tags)

    # Print results
    metrics = compute_metrics(all_true_tags, all_pred_tags)
    print("\n" + "=" * 50)
    print("NER Evaluation Results")
    print("=" * 50)
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(all_true_tags, all_pred_tags))

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NER model")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    args = parser.parse_args()
    evaluate_model(args.model_path, args.data_path)
