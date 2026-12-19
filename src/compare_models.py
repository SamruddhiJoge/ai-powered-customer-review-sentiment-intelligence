
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ML_RESULTS_PATH = Path("reports/ml/model_comparison.csv")
BERT_RESULTS_PATH = Path("reports/bert/test_metrics.json")

OUTPUT_DIR = Path("reports/model_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_ml_results():
    if not ML_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing ML results: {ML_RESULTS_PATH}"
        )

    df = pd.read_csv(ML_RESULTS_PATH)

    required = {
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing ML result columns: {missing}"
        )

    return df


def load_bert_results():
    if not BERT_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing DistilBERT results: {BERT_RESULTS_PATH}"
        )

    with open(BERT_RESULTS_PATH, "r") as file:
        metrics = json.load(file)

    return pd.DataFrame([{
        "model": "DistilBERT",
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "f1_weighted": metrics["f1_weighted"],
    }])


def create_comparison():
    print("Loading traditional ML results...")
    ml_df = load_ml_results()

    print("Loading DistilBERT results...")
    bert_df = load_bert_results()

    # Keep only common evaluation metrics.
    columns = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
    ]

    combined = pd.concat(
        [
            ml_df[columns],
            bert_df[columns],
        ],
        ignore_index=True,
    )

    combined = combined.sort_values(
        by="f1_macro",
        ascending=False,
    ).reset_index(drop=True)

    combined.insert(
        0,
        "rank",
        range(1, len(combined) + 1),
    )

    output_file = (
        OUTPUT_DIR / "model_comparison_all.csv"
    )

    combined.to_csv(output_file, index=False)

    # Save a readable Markdown report.
    markdown = combined.to_markdown(
        index=False,
        floatfmt=".4f",
    )

    report_file = (
        OUTPUT_DIR / "model_comparison_summary.md"
    )

    with open(report_file, "w") as file:
        file.write("# ML and Deep Learning Model Comparison\n\n")
        file.write(
            "Models are ranked by macro F1 score. "
            "Macro F1 gives equal importance to each sentiment class.\n\n"
        )
        file.write(markdown)
        file.write("\n")

    # Plot macro F1 comparison.
    plt.figure(figsize=(9, 5))

    sorted_df = combined.sort_values(
        "f1_macro",
        ascending=True,
    )

    plt.barh(
        sorted_df["model"],
        sorted_df["f1_macro"],
    )

    plt.xlabel("Macro F1 Score")
    plt.ylabel("Model")
    plt.title("Traditional ML vs DistilBERT")
    plt.xlim(0, 1)

    for index, value in enumerate(
        sorted_df["f1_macro"]
    ):
        plt.text(
            value + 0.01,
            index,
            f"{value:.3f}",
            va="center",
        )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "macro_f1_comparison.png",
        dpi=300,
    )

    plt.close()

    print("\nMODEL COMPARISON")
    print("=" * 65)
    print(combined.to_string(index=False))

    print("\nSaved files:")
    print(output_file)
    print(report_file)
    print(
        OUTPUT_DIR / "macro_f1_comparison.png"
    )


if __name__ == "__main__":
    create_comparison()
