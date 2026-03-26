"""Training script for NER model."""

import argparse
import os
import time
from tqdm import tqdm

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from model import build_model
from dataset import load_data, create_dataloaders
from evaluate import decode_predictions, compute_metrics
from utils import load_config, set_seed, get_device, ensure_dir, format_metrics


def train_one_epoch(model, dataloader, optimizer, scheduler, device, accumulation_steps):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0

    optimizer.zero_grad()
    progress_bar = tqdm(dataloader, desc="Training")

    for step, batch in enumerate(progress_bar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs["loss"] / accumulation_steps
        loss.backward()

        if (step + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += outputs["loss"].item()
        num_batches += 1
        progress_bar.set_postfix({"loss": f"{total_loss / num_batches:.4f}"})

    return total_loss / num_batches


@torch.no_grad()
def validate(model, dataloader, device):
    """Run validation and compute entity-level metrics."""
    model.eval()
    total_loss = 0
    num_batches = 0
    all_true_tags = []
    all_pred_tags = []

    for batch in tqdm(dataloader, desc="Validation"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        total_loss += outputs["loss"].item()
        num_batches += 1

        pred_tags, true_tags = decode_predictions(
            outputs["logits"], labels, attention_mask
        )
        all_pred_tags.extend(pred_tags)
        all_true_tags.extend(true_tags)

    avg_loss = total_loss / num_batches
    metrics = compute_metrics(all_true_tags, all_pred_tags)
    metrics["val_loss"] = avg_loss

    return metrics


def train(config_path: str):
    """Main training function."""
    config = load_config(config_path)
    training_config = config["training"]

    set_seed(42)
    device = get_device()

    # Load data
    print("Loading data...")
    train_dataset, val_dataset, tokenizer = load_data(config)
    print(f"Train sentences: {len(train_dataset)}, Val sentences: {len(val_dataset)}")

    train_loader, val_loader = create_dataloaders(
        train_dataset, val_dataset, training_config["batch_size"]
    )

    # Build model
    print("Building model...")
    model = build_model(config)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )

    total_steps = len(train_loader) * training_config["epochs"]
    warmup_steps = int(total_steps * training_config["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # Training loop
    best_f1 = 0.0
    checkpoint_dir = config["output"]["checkpoint_dir"]
    ensure_dir(checkpoint_dir)

    print("\nStarting training...")
    for epoch in range(training_config["epochs"]):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{training_config['epochs']}")
        print(f"{'='*50}")

        start_time = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device,
            training_config["gradient_accumulation_steps"],
        )

        val_metrics = validate(model, val_loader, device)

        epoch_time = time.time() - start_time
        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"Val Metrics: {format_metrics(val_metrics)}")
        print(f"Epoch Time: {epoch_time:.1f}s")

        # Save best model by F1
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            save_path = os.path.join(checkpoint_dir, "best_model")
            ensure_dir(save_path)

            torch.save(model.state_dict(), os.path.join(save_path, "model.pt"))
            tokenizer.save_pretrained(save_path)

            import yaml
            with open(os.path.join(save_path, "config.yaml"), "w") as f:
                yaml.dump(config, f)

            print(f"Saved best model (F1: {best_f1:.4f})")

    print("\nTraining complete!")
    print(f"Best F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NER model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)
