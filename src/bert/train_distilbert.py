
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RANDOM_STATE = 42

DATA_PATH = Path("data/processed/electronics_reviews_cleaned.csv")
MODEL_DIR = Path("models/bert/distilbert_sentiment")
REPORT_DIR = Path("reports/bert")

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 160
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5

# Maximum number of training reviews.
# Set to None to use the complete training set.
MAX_TRAIN_SAMPLES = 12000

LABEL_MAP = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}

ID_TO_LABEL = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


# --------------------------------------------------
# REPRODUCIBILITY AND DEVICE
# --------------------------------------------------

def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# --------------------------------------------------
# LOAD AND SPLIT DATA
# --------------------------------------------------

def load_data():
    print("\nLoading processed review dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {"cleaned_text", "sentiment"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.dropna(
        subset=["cleaned_text", "sentiment"]
    ).copy()

    df["cleaned_text"] = (
        df["cleaned_text"].astype(str).str.strip()
    )

    df = df[df["cleaned_text"] != ""].copy()

    df["sentiment"] = (
        df["sentiment"].astype(str).str.lower().str.strip()
    )

    df = df[df["sentiment"].isin(LABEL_MAP)].copy()
    df = df.reset_index(drop=True)

    df["label"] = df["sentiment"].map(LABEL_MAP)

    print(f"Total reviews: {len(df):,}")
    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    return df


def create_splits(df):
    print("\nCreating stratified train, validation and test sets...")

    # Reproduce the 80/20 split from the TF-IDF pipeline.
    train_indices, test_indices = train_test_split(
        np.arange(len(df)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["sentiment"],
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    # Reserve 10% of the original training portion for validation.
    train_df, val_df = train_test_split(
        train_df,
        test_size=0.10,
        random_state=RANDOM_STATE,
        stratify=train_df["sentiment"],
    )

    # Limit training data if configured.
    if MAX_TRAIN_SAMPLES is not None:
        if len(train_df) > MAX_TRAIN_SAMPLES:
            train_df, _ = train_test_split(
                train_df,
                train_size=MAX_TRAIN_SAMPLES,
                random_state=RANDOM_STATE,
                stratify=train_df["sentiment"],
            )

    print(f"\nTraining reviews:   {len(train_df):,}")
    print(f"Validation reviews: {len(val_df):,}")
    print(f"Test reviews:       {len(test_df):,}")

    return train_df, val_df, test_df


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def tokenize_data(tokenizer, dataframe):
    texts = dataframe["cleaned_text"].tolist()
    labels = dataframe["label"].tolist()

    encoded = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    dataset = TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        torch.tensor(labels, dtype=torch.long),
    )

    return dataset


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(model, loader, device, loss_function):
    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            loss = loss_function(outputs.logits, labels)
            total_loss += loss.item()

            predictions = torch.argmax(
                outputs.logits, dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )
            all_labels.extend(labels.cpu().numpy())

    metrics = {
        "loss": total_loss / max(len(loader), 1),
        "accuracy": accuracy_score(
            all_labels, all_predictions
        ),
        "precision_macro": precision_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        ),
        "f1_weighted": f1_score(
            all_labels,
            all_predictions,
            average="weighted",
            zero_division=0,
        ),
    }

    return metrics, all_labels, all_predictions


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

def save_evaluation_reports(
    metrics,
    labels,
    predictions,
):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        labels,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            ID_TO_LABEL[0],
            ID_TO_LABEL[1],
            ID_TO_LABEL[2],
        ],
        output_dict=True,
        zero_division=0,
    )

    with open(
        REPORT_DIR / "classification_report.json",
        "w",
    ) as file:
        json.dump(report, file, indent=4)

    with open(
        REPORT_DIR / "test_metrics.json",
        "w",
    ) as file:
        json.dump(metrics, file, indent=4)

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1, 2],
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Negative", "Actual Neutral", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Neutral", "Predicted Positive"],
    )

    matrix_df.to_csv(
        REPORT_DIR / "confusion_matrix.csv"
    )

    plt.figure(figsize=(7, 5))
    plt.imshow(matrix, cmap="Blues")
    plt.title("DistilBERT Confusion Matrix")
    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")

    plt.xticks(
        [0, 1, 2],
        ["Negative", "Neutral", "Positive"],
    )
    plt.yticks(
        [0, 1, 2],
        ["Negative", "Neutral", "Positive"],
    )

    for row in range(3):
        for col in range(3):
            plt.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
            )

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=300,
    )
    plt.close()

    print("\nEvaluation reports saved.")


# --------------------------------------------------
# MAIN TRAINING PIPELINE
# --------------------------------------------------

def main():
    set_seed()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()

    print("\n" + "=" * 55)
    print("DISTILBERT CUSTOMER SENTIMENT CLASSIFICATION")
    print("=" * 55)
    print(f"Selected device: {device}")

    df = load_data()

    train_df, val_df, test_df = create_splits(df)

    print("\nLoading pretrained tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Tokenizing datasets...")

    train_dataset = tokenize_data(tokenizer, train_df)
    val_dataset = tokenize_data(tokenizer, val_df)
    test_dataset = tokenize_data(tokenizer, test_df)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print("\nLoading pretrained DistilBERT model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID_TO_LABEL,
        label2id=LABEL_MAP,
    )

    model.to(device)

    # Calculate class weights from training labels only.
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2]),
        y=train_df["label"].values,
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    loss_function = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_f1 = -1.0
    patience = 2
    epochs_without_improvement = 0

    history = []

    print("\nStarting training...")

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0

        for batch_number, batch in enumerate(
            train_loader, start=1
        ):
            input_ids, attention_mask, labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            loss = loss_function(
                outputs.logits,
                labels,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_train_loss += loss.item()

            if batch_number % 50 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_number}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        average_train_loss = (
            total_train_loss / max(len(train_loader), 1)
        )

        val_metrics, _, _ = evaluate_model(
            model,
            val_loader,
            device,
            loss_function,
        )

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": average_train_loss,
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["f1_macro"],
        }

        history.append(epoch_result)

        print(f"\nEpoch {epoch + 1} results")
        print(f"Training loss: {average_train_loss:.4f}")
        print(f"Validation loss: {val_metrics['loss']:.4f}")
        print(f"Validation accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Validation macro F1: {val_metrics['f1_macro']:.4f}")

        # Save the model with the best validation macro F1.
        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            epochs_without_improvement = 0

            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

            print("Best model checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("\nEarly stopping triggered.")
            break

    pd.DataFrame(history).to_csv(
        REPORT_DIR / "training_history.csv",
        index=False,
    )

    # --------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------

    print("\nLoading best saved model for final evaluation...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )
    model.to(device)

    test_metrics, test_labels, test_predictions = evaluate_model(
        model,
        test_loader,
        device,
        loss_function,
    )

    print("\n" + "=" * 55)
    print("FINAL DISTILBERT TEST RESULTS")
    print("=" * 55)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    save_evaluation_reports(
        test_metrics,
        test_labels,
        test_predictions,
    )

    print("\nTraining completed successfully.")
    print(f"Saved model: {MODEL_DIR}")
    print(f"Saved reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()
