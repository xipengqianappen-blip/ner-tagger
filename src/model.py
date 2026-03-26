"""NER Token Classification model."""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class NERModel(nn.Module):
    """Token-level classifier for Named Entity Recognition."""

    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.1):
        super().__init__()

        self.num_labels = num_labels
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name)

        self.dropout = nn.Dropout(dropout)

        # BUG #2: hidden_size * 2 is wrong — should be self.config.hidden_size
        # This will cause a RuntimeError: mat1 and mat2 shapes cannot be multiplied
        self.classifier = nn.Linear(self.config.hidden_size * 2, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        """
        Forward pass for token classification.

        Args:
            input_ids: [batch_size, seq_length]
            attention_mask: [batch_size, seq_length]
            labels: [batch_size, seq_length], optional

        Returns:
            dict with 'logits' and optionally 'loss'
        """
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Use all token representations (not just [CLS])
        sequence_output = outputs.last_hidden_state  # [batch, seq_len, hidden]
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)  # [batch, seq_len, num_labels]

        result = {"logits": logits}

        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            # Reshape for CrossEntropyLoss: (batch*seq_len, num_labels) vs (batch*seq_len,)
            loss = loss_fn(
                logits.view(-1, self.num_labels),
                labels.view(-1),
            )
            result["loss"] = loss

        return result

    def freeze_transformer(self, freeze: bool = True):
        """Freeze or unfreeze the transformer backbone."""
        for param in self.transformer.parameters():
            param.requires_grad = not freeze


def build_model(config: dict) -> NERModel:
    """Build NER model from config."""
    from dataset import NUM_TAGS
    model = NERModel(
        model_name=config["model"]["name"],
        num_labels=NUM_TAGS,
        dropout=config["model"]["dropout"],
    )
    return model
