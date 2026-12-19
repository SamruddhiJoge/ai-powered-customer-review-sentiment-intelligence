
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_DIR = "models/ml_models"
TFIDF_DIR = "models/tfidf"
REPORT_DIR = "reports/ml"
FIGURE_DIR = "reports/figures"

TRAIN_FILE = os.path.join(TFIDF_DIR, "X_train.npz")
TEST_FILE = os.path.join(TFIDF_DIR, "X_test.npz")
SPLIT_FILE = os.path.join(
    TFIDF_DIR, "train_test_split.csv"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD FEATURES AND LABELS
# --------------------------------------------------

def load_training_data():

    required_files = [
        TRAIN_FILE,
        TEST_FILE,
        SPLIT_FILE
    ]

    for file in required_files:
        if not os.path.exists(file):
            raise FileNotFoundError(
                f"Required file not found: {file}. "
                "Run src/tfidf_pipeline.py first."
            )

    X_train = load_npz(TRAIN_FILE)
    X_test = load_npz(TEST_FILE)

    split_df = pd.read_csv(SPLIT_FILE)

    train_df = split_df[
        split_df["split"] == "train"
    ]

    test_df = split_df[
        split_df["split"] == "test"
    ]

    y_train = train_df["sentiment"].to_numpy()
    y_test = test_df["sentiment"].to_numpy()

    # Verify feature and label alignment
    if X_train.shape[0] != len(y_train):
        raise ValueError(
            "Training features and labels have different lengths."
        )

    if X_test.shape[0] != len(y_test):
        raise ValueError(
            "Testing features and labels have different lengths."
        )

    print("Training matrix:", X_train.shape)
    print("Testing matrix:", X_test.shape)

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# DEFINE MODELS
# --------------------------------------------------

def create_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=42
        ),

        "Multinomial Naive Bayes": MultinomialNB(
            alpha=0.5
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=42,
            max_iter=3000
        )

    }

    return models


# --------------------------------------------------
# ROC AUC CALCULATION
# --------------------------------------------------


def calculate_roc_auc(model, X_test, y_test):

    try:
        classes = model.classes_

        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)

        else:
            scores = model.decision_function(X_test)

        scores = np.asarray(scores)
        y_test = np.asarray(y_test)

        if scores.ndim == 1:
            binary_y = (y_test == classes[1]).astype(int)
            return float(roc_auc_score(binary_y, scores))

        auc_scores = []

        for index, class_name in enumerate(classes):

            binary_y = (
                y_test == class_name
            ).astype(int)

            if len(np.unique(binary_y)) < 2:
                continue

            auc = roc_auc_score(
                binary_y,
                scores[:, index]
            )

            auc_scores.append(auc)

        if not auc_scores:
            return None

        return float(np.mean(auc_scores))

    except (ValueError, TypeError):
        return None


        if len(classes) == 2:

            if scores.ndim == 2:
                scores = scores[:, 1]

            return float(
                roc_auc_score(
                    y_test,
                    scores,
                    pos_label=None
                )
            )

        return float(
            roc_auc_score(
                y_test,
                scores,
                labels=classes,
                multi_class="ovr",
                average="macro"
            )
        )

    except (ValueError, TypeError):
        return None


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

def save_confusion_matrix(
    model_name,
    y_test,
    predictions,
    labels
):

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    plt.figure(figsize=(7, 5))

    plt.imshow(matrix, interpolation="nearest")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.colorbar()

    positions = np.arange(len(labels))

    plt.xticks(
        positions,
        labels,
        rotation=30
    )

    plt.yticks(positions, labels)

    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")

    threshold = matrix.max() / 2 if matrix.size else 0

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):

            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > threshold
                    else "black"
                )
            )

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

def train_and_evaluate(
    models,
    X_train,
    X_test,
    y_train,
    y_test
):

    results = []
    detailed_reports = {}

    labels = sorted(np.unique(y_train).tolist())

    for model_name, model in models.items():

        print("\n" + "=" * 55)
        print(f"Training: {model_name}")
        print("=" * 55)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        roc_auc = calculate_roc_auc(
            model,
            X_test,
            y_test
        )

        report = classification_report(
            y_test,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0
        )

        detailed_reports[model_name] = report

        save_confusion_matrix(
            model_name,
            y_test,
            predictions,
            labels
        )

        # Save trained model
        model_filename = (
            model_name.lower()
            .replace(" ", "_")
            + ".joblib"
        )

        joblib.dump(
            model,
            os.path.join(MODEL_DIR, model_filename)
        )

        results.append({

            "model": model_name,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
            "f1_weighted": weighted_f1,
            "roc_auc_ovr_macro": roc_auc

        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro Precision: {precision:.4f}")
        print(f"Macro Recall: {recall:.4f}")
        print(f"Macro F1: {f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print(f"ROC AUC: {roc_auc}")

    return results, detailed_reports


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(results, detailed_reports):

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="f1_macro",
        ascending=False
    )

    results_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "model_comparison.csv"
        ),
        index=False
    )

    with open(
        os.path.join(
            REPORT_DIR,
            "classification_reports.json"
        ),
        "w"
    ) as file:

        json.dump(
            detailed_reports,
            file,
            indent=4
        )

    print("\n========== MODEL COMPARISON ==========")

    print(
        results_df.to_string(index=False)
    )

    best_model = results_df.iloc[0]["model"]

    print("\nBest model by macro F1:", best_model)

    return best_model


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n========== ML TRAINING STARTED ==========")

    X_train, X_test, y_train, y_test = (
        load_training_data()
    )

    models = create_models()

    results, detailed_reports = train_and_evaluate(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    best_model = save_results(
        results,
        detailed_reports
    )

    print("\nBest baseline model:", best_model)

    print("\nGenerated reports:", REPORT_DIR)
    print("Generated confusion matrices:", FIGURE_DIR)
    print("Saved models:", MODEL_DIR)

    print("\n========== ML TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
