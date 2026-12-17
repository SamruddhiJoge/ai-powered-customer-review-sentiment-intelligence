
import os
import re
import json
import html
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "data/raw/electronics_reviews_sample.csv"
OUTPUT_FILE = "data/processed/electronics_reviews_cleaned.csv"
SUMMARY_FILE = "reports/data_quality_summary.json"

REQUIRED_COLUMNS = [
    "rating",
    "title",
    "text",
    "asin",
    "parent_asin",
    "user_id",
    "timestamp",
    "helpful_vote",
    "verified_purchase",
]


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(value):
    """Clean HTML, URLs and unnecessary whitespace."""

    if pd.isna(value):
        return ""

    text = str(value)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# SENTIMENT LABELING
# --------------------------------------------------

def assign_sentiment(rating):
    """Convert numerical ratings into sentiment classes."""

    if rating in [1, 2]:
        return "negative"
    elif rating == 3:
        return "neutral"
    elif rating in [4, 5]:
        return "positive"
    else:
        return None


# --------------------------------------------------
# MAIN PREPROCESSING PIPELINE
# --------------------------------------------------

def preprocess_data():

    print("\n========== DATA PREPROCESSING STARTED ==========")

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_FILE), exist_ok=True)

    # Load dataset
    df = pd.read_csv(INPUT_FILE)

    initial_rows = len(df)

    print(f"\nOriginal dataset shape: {df.shape}")

    # Validate schema
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep only expected columns
    df = df[REQUIRED_COLUMNS].copy()

    # Convert rating to numeric
    df["rating"] = pd.to_numeric(
        df["rating"], errors="coerce"
    )

    # Remove rows with invalid ratings
    df = df[df["rating"].isin([1, 2, 3, 4, 5])].copy()

    # Clean title and review text
    df["title"] = df["title"].apply(clean_text)
    df["text"] = df["text"].apply(clean_text)

    # Remove empty reviews
    df = df[
        df["text"].str.strip().ne("")
    ].copy()

    # Remove duplicate reviews
    duplicate_count = int(
        df.duplicated(
            subset=[
                "asin",
                "user_id",
                "rating",
                "title",
                "text",
            ]
        ).sum()
    )

    df = df.drop_duplicates(
        subset=[
            "asin",
            "user_id",
            "rating",
            "title",
            "text",
        ]
    ).copy()

    # Convert timestamp from milliseconds to UTC datetime
    df["review_date"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        errors="coerce",
        utc=True,
    )

    # Create date features
    df["review_year"] = df["review_date"].dt.year
    df["review_month"] = df["review_date"].dt.month
    df["review_year_month"] = (
        df["review_date"].dt.strftime("%Y-%m")
    )

    # Create sentiment labels
    df["sentiment"] = df["rating"].apply(
        assign_sentiment
    )

    # Create combined text for NLP
    df["cleaned_text"] = (
        df["title"].fillna("").str.strip()
        + " "
        + df["text"].fillna("").str.strip()
    ).str.strip()

    # Create review length features
    df["review_char_count"] = (
        df["cleaned_text"].str.len()
    )

    df["review_word_count"] = (
        df["cleaned_text"].str.split().str.len()
    )

    # Helpful votes: ensure numeric values
    df["helpful_vote"] = pd.to_numeric(
        df["helpful_vote"], errors="coerce"
    ).fillna(0).clip(lower=0).astype(int)

    # Normalize verified purchase values
    df["verified_purchase"] = (
        df["verified_purchase"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "1": True,
            "yes": True,
            "false": False,
            "0": False,
            "no": False,
        })
        .fillna(False)
        .astype(bool)
    )

    # Remove individual reviewer identifier
    df = df.drop(columns=["user_id"])

    # Save processed dataset
    df.to_csv(OUTPUT_FILE, index=False)

    # Build data quality report
    final_rows = len(df)

    sentiment_distribution = (
        df["sentiment"]
        .value_counts()
        .to_dict()
    )

    rating_distribution = (
        df["rating"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    missing_values = (
        df.isnull()
        .sum()
        .to_dict()
    )

    summary = {
        "input_file": INPUT_FILE,
        "output_file": OUTPUT_FILE,
        "initial_rows": int(initial_rows),
        "final_rows": int(final_rows),
        "rows_removed": int(initial_rows - final_rows),
        "duplicate_reviews_removed": duplicate_count,
        "columns_in_output": df.columns.tolist(),
        "missing_values": {
            key: int(value)
            for key, value in missing_values.items()
        },
        "rating_distribution": {
            str(key): int(value)
            for key, value in rating_distribution.items()
        },
        "sentiment_distribution": {
            key: int(value)
            for key, value in sentiment_distribution.items()
        },
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Display results
    print("\n========== PREPROCESSING RESULTS ==========")

    print(f"Initial rows: {initial_rows}")
    print(f"Final rows: {final_rows}")
    print(f"Rows removed: {initial_rows - final_rows}")
    print(f"Duplicates removed: {duplicate_count}")

    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    print("\nRating distribution:")
    print(df["rating"].value_counts().sort_index())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nProcessed dataset shape:")
    print(df.shape)

    print(f"\nSaved dataset: {OUTPUT_FILE}")
    print(f"Saved quality report: {SUMMARY_FILE}")

    print("\n========== PREPROCESSING COMPLETED ==========")


if __name__ == "__main__":
    preprocess_data()
