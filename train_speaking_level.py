#!/usr/bin/env python3
"""
CEFR English Level Prediction - Training Script
================================================
Model: RoBERTa-base fine-tuned for 6-class classification
Dataset: Combined ICNALE + CEFR-Explorer (3,200+ samples)

    - ICNALE: 800 real L2 learner essays with CEFR labels
    - CEFR-Explorer: 2,433 reading passages by CEFR level

Usage:
    python train_speaking_level.py
"""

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
    CEFR_LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
    NUM_CLASSES = 6
    MAX_LENGTH = 512
    BATCH_SIZE = 8
    GRADIENT_ACCUMULATION = 2
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 10
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01
    OUTPUT_DIR = "./speaking-cefr-model"
    FINAL_DIR = "./speaking-cefr-roberta"
    EVAL_STEPS = 50
    EARLY_STOPPING_PATIENCE = 3


LEVEL_TO_IDX = {level: i for i, level in enumerate(Config.CEFR_LEVELS)}
IDX_TO_LEVEL = {i: level for i, level in enumerate(Config.CEFR_LEVELS)}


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


def map_icnale_level(level_str):
    """Map ICNALE L2 Proficiency to standard CEFR"""
    mapping = {
        "A2_0": "A2",
        "B1_1": "B1",
        "B1_2": "B1",
        "B2_0": "B2",
        "ENS": "C2",  # Native speakers -> C2
    }
    return mapping.get(level_str)


def load_and_prepare_data():
    """Load and combine ICNALE + CEFR-Explorer datasets"""
    valid_data = []

    # 1. Load ICNALE dataset (real L2 learner essays)
    print("Loading ICNALE dataset...")
    icnale = load_dataset("srky/ICNALE_writing_score")["train"]
    icnale_count = 0
    for item in icnale:
        text = item.get("OriginalText", "") or item.get("EditedText", "")
        level = map_icnale_level(item.get("L2 Proficiency", ""))
        if text and level:
            valid_data.append({"text": text, "label": LEVEL_TO_IDX[level]})
            icnale_count += 1
    print(f"  ICNALE: {icnale_count} samples")

    # 2. Load CEFR-Explorer dataset (reading passages by level)
    print("Loading CEFR-Explorer dataset...")
    cefr_exp = load_dataset("yasincicek/English-CEFR-Explorer")["train"]
    cefr_count = 0
    for item in cefr_exp:
        metadata = item.get("scientific_metadata", {})
        level = metadata.get("target_level", "")
        if level not in Config.CEFR_LEVELS:
            continue
        # Extract assistant response (the actual text)
        messages = item.get("messages", [])
        text = ""
        for msg in messages:
            if msg.get("role") == "assistant":
                text = msg.get("content", "")
                # Clean markdown formatting
                text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
                text = re.sub(r"^Here is.*?:\n+", "", text, flags=re.MULTILINE)
                break
        if text and len(text) > 50:
            valid_data.append({"text": text, "label": LEVEL_TO_IDX[level]})
            cefr_count += 1
    print(f"  CEFR-Explorer: {cefr_count} samples")

    print(f"\nTotal combined: {len(valid_data)} samples")

    labels = [d["label"] for d in valid_data]
    dist = Counter(labels)
    print("\nCEFR distribution:")
    for idx in sorted(dist.keys()):
        level = IDX_TO_LEVEL[idx]
        count = dist[idx]
        print(f"  {level}: {count} ({count/len(labels)*100:.1f}%)")

    return valid_data, labels


def compute_metrics(eval_pred):
    """Compute evaluation metrics"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    accuracy = np.mean(predictions == labels)
    diffs = np.abs(predictions - labels)

    return {
        "accuracy": accuracy,
        "within_1_level": np.mean(diffs <= 1),
        "within_2_levels": np.mean(diffs <= 2),
    }


def main():
    print("=" * 60)
    print("CEFR English Level Model Training")
    print("Combined Dataset: ICNALE + CEFR-Explorer")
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
            examples["text"],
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
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=25,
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
    print(f"  Within 1 Level: {results['eval_within_1_level']:.1%}")
    print(f"  Within 2 Levels: {results['eval_within_2_levels']:.1%}")

    print(f"\nSaving to {Config.FINAL_DIR}...")
    trainer.save_model(Config.FINAL_DIR)
    tokenizer.save_pretrained(Config.FINAL_DIR)

    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
