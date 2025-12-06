#!/usr/bin/env python3
"""
IELTS Writing Band Score Prediction - Training Script
======================================================
Model: RoBERTa-base fine-tuned for 12-class classification
Dataset: chillies/IELTS-writing-task-2-evaluation (9,833 samples)

Performance:
    - Exact Match: 37.5%
    - Within 0.5 Band: 80.8%
    - Within 1.0 Band: 93.3%

Usage:
    python train_writing_model.py
"""

import os
import re
import warnings
from collections import Counter

import numpy as np
import torch
from datasets import load_dataset, Dataset
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

warnings.filterwarnings("ignore")


class Config:
    """Training configuration"""
    BASE_MODEL = "roberta-base"
    BAND_CLASSES = [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0]
    NUM_CLASSES = 12
    MAX_LENGTH = 512
    BATCH_SIZE = 4
    GRADIENT_ACCUMULATION = 4
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 10
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01
    OUTPUT_DIR = "./ielts-writing-model"
    FINAL_DIR = "./ielts-writing-v3-classification"
    EVAL_STEPS = 200
    EARLY_STOPPING_PATIENCE = 3


BAND_TO_IDX = {b: i for i, b in enumerate(Config.BAND_CLASSES)}
IDX_TO_BAND = {i: b for i, b in enumerate(Config.BAND_CLASSES)}


def setup_device():
    """Setup compute device"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Device: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("Device: CPU")
    return device


def clean_band_label(band_str):
    """Extract numeric band from string"""
    if not band_str:
        return None
    clean = band_str.strip()
    match = re.match(r"(\d+\.?\d*)", clean)
    if match:
        try:
            band = float(match.group(1))
            if band in Config.BAND_CLASSES:
                return band
            closest = min(Config.BAND_CLASSES, key=lambda x: abs(x - band))
            if abs(closest - band) <= 0.25:
                return closest
        except ValueError:
            pass
    if "<4" in clean.lower():
        return 3.5
    return None


def load_and_prepare_data():
    """Load and preprocess IELTS dataset"""
    print("Loading dataset...")
    dataset = load_dataset("chillies/IELTS-writing-task-2-evaluation")["train"]
    print(f"Total samples: {len(dataset)}")

    valid_data = []
    for item in dataset:
        band = clean_band_label(item["band"])
        if band is not None:
            valid_data.append({"essay": item["essay"], "label": BAND_TO_IDX[band]})

    print(f"Valid samples: {len(valid_data)}")

    labels = [d["label"] for d in valid_data]
    dist = Counter(labels)
    print("\nBand distribution:")
    for idx in sorted(dist.keys()):
        band = IDX_TO_BAND[idx]
        count = dist[idx]
        print(f"  Band {band}: {count} ({count/len(labels)*100:.1f}%)")

    return valid_data, labels


def compute_metrics(eval_pred):
    """Compute evaluation metrics"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    exact = np.mean(predictions == labels)
    pred_bands = np.array([IDX_TO_BAND[p] for p in predictions])
    true_bands = np.array([IDX_TO_BAND[l] for l in labels])
    diffs = np.abs(pred_bands - true_bands)

    return {
        "accuracy": exact,
        "within_0.5": np.mean(diffs <= 0.5),
        "within_1.0": np.mean(diffs <= 1.0),
    }


def main():
    print("=" * 60)
    print("IELTS Writing Model Training")
    print("=" * 60)

    device = setup_device()
    valid_data, labels = load_and_prepare_data()

    # Compute class weights for imbalanced data
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(Config.NUM_CLASSES), y=labels
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    # Train/val split
    np.random.seed(42)
    indices = np.random.permutation(len(valid_data))
    split = int(0.9 * len(indices))
    train_data = [valid_data[i] for i in indices[:split]]
    val_data = [valid_data[i] for i in indices[split:]]
    print(f"\nTrain: {len(train_data)}, Val: {len(val_data)}")

    # Load model
    print(f"Loading {Config.BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(Config.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        Config.BASE_MODEL, num_labels=Config.NUM_CLASSES
    )

    # Tokenize
    def tokenize(examples):
        return tokenizer(
            examples["essay"],
            truncation=True,
            max_length=Config.MAX_LENGTH,
            padding="max_length",
        )

    train_dataset = Dataset.from_list(train_data).map(tokenize, batched=True)
    val_dataset = Dataset.from_list(val_data).map(tokenize, batched=True)
    train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    # Trainer with class weights
    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.CrossEntropyLoss(weight=class_weights)(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    training_args = TrainingArguments(
        output_dir=Config.OUTPUT_DIR,
        num_train_epochs=Config.NUM_EPOCHS,
        per_device_train_batch_size=Config.BATCH_SIZE,
        per_device_eval_batch_size=Config.BATCH_SIZE * 2,
        gradient_accumulation_steps=Config.GRADIENT_ACCUMULATION,
        learning_rate=Config.LEARNING_RATE,
        warmup_ratio=Config.WARMUP_RATIO,
        weight_decay=Config.WEIGHT_DECAY,
        eval_strategy="steps",
        eval_steps=Config.EVAL_STEPS,
        save_strategy="steps",
        save_steps=Config.EVAL_STEPS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="within_1.0",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=Config.EARLY_STOPPING_PATIENCE)],
    )

    print("\nTraining...")
    trainer.train()

    print("\nEvaluation:")
    results = trainer.evaluate()
    print(f"  Accuracy: {results['eval_accuracy']:.1%}")
    print(f"  Within 0.5: {results['eval_within_0.5']:.1%}")
    print(f"  Within 1.0: {results['eval_within_1.0']:.1%}")

    print(f"\nSaving to {Config.FINAL_DIR}...")
    trainer.save_model(Config.FINAL_DIR)
    tokenizer.save_pretrained(Config.FINAL_DIR)

    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
