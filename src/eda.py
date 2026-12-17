
import os
import json
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "data/processed/electronics_reviews_cleaned.csv"
FIGURE_DIR = "reports/figures"
SUMMARY_FILE = "reports/eda_summary.json"

os.makedirs(FIGURE_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            "Processed dataset not found. "
            "Run src/preprocess.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    df["review_date"] = pd.to_datetime(
        df["review_date"], errors="coerce", utc=True
    )

    return df


# --------------------------------------------------
# SAVE CHART
# --------------------------------------------------

def save_chart(filename):

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# SENTIMENT DISTRIBUTION
# --------------------------------------------------

def plot_sentiment_distribution(df):

    counts = (
        df["sentiment"]
        .value_counts()
        .reindex(["negative", "neutral", "positive"])
    )

    plt.figure(figsize=(8, 5))

    counts.plot(kind="bar")

    plt.title("Customer Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=0)

    save_chart("sentiment_distribution.png")


# --------------------------------------------------
# RATING DISTRIBUTION
# --------------------------------------------------

def plot_rating_distribution(df):

    counts = df["rating"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))

    counts.plot(kind="bar")

    plt.title("Customer Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=0)

    save_chart("rating_distribution.png")


# --------------------------------------------------
# REVIEW ACTIVITY OVER TIME
# --------------------------------------------------

def plot_review_trends(df):

    monthly_reviews = (
        df.dropna(subset=["review_date"])
        .set_index("review_date")
        .resample("ME")
        .size()
    )

    plt.figure(figsize=(12, 5))

    monthly_reviews.plot()

    plt.title("Monthly Customer Review Trends")
    plt.xlabel("Month")
    plt.ylabel("Number of Reviews")

    save_chart("monthly_review_trends.png")


# --------------------------------------------------
# VERIFIED PURCHASE ANALYSIS
# --------------------------------------------------

def plot_verified_purchase(df):

    counts = (
        df["verified_purchase"]
        .astype(str)
        .value_counts()
    )

    plt.figure(figsize=(7, 5))

    counts.plot(kind="bar")

    plt.title("Verified vs Non-Verified Purchases")
    plt.xlabel("Verified Purchase")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=0)

    save_chart("verified_purchase_distribution.png")


# --------------------------------------------------
# REVIEW LENGTH ANALYSIS
# --------------------------------------------------

def plot_review_length(df):

    plt.figure(figsize=(9, 5))

    df["review_word_count"].clip(upper=500).plot(
        kind="hist",
        bins=40
    )

    plt.title("Distribution of Review Word Counts")
    plt.xlabel("Review Word Count (capped at 500)")
    plt.ylabel("Frequency")

    save_chart("review_length_distribution.png")


# --------------------------------------------------
# HELPFUL VOTE ANALYSIS
# --------------------------------------------------

def plot_helpful_votes(df):

    helpful_data = (
        df.groupby("rating")["helpful_vote"]
        .mean()
    )

    plt.figure(figsize=(8, 5))

    helpful_data.plot(kind="bar")

    plt.title("Average Helpful Votes by Rating")
    plt.xlabel("Rating")
    plt.ylabel("Average Helpful Votes")
    plt.xticks(rotation=0)

    save_chart("helpful_votes_by_rating.png")


# --------------------------------------------------
# SENTIMENT AND REVIEW LENGTH
# --------------------------------------------------

def plot_sentiment_review_length(df):

    sentiment_order = [
        "negative",
        "neutral",
        "positive"
    ]

    data = [
        df.loc[
            df["sentiment"] == sentiment,
            "review_word_count"
        ].dropna().clip(upper=500).values
        for sentiment in sentiment_order
    ]

    plt.figure(figsize=(9, 5))

    plt.boxplot(data, tick_labels=sentiment_order)

    plt.title("Review Length by Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Word Count (capped at 500)")

    save_chart("review_length_by_sentiment.png")


# --------------------------------------------------
# GENERATE SUMMARY
# --------------------------------------------------

def generate_summary(df):

    summary = {
        "total_reviews": int(len(df)),
        "unique_products": int(df["asin"].nunique()),
        "average_rating": round(
            float(df["rating"].mean()), 2
        ),
        "average_review_words": round(
            float(df["review_word_count"].mean()), 2
        ),
        "verified_purchase_percentage": round(
            float(df["verified_purchase"].mean() * 100), 2
        ),
        "sentiment_distribution": {
            key: int(value)
            for key, value in
            df["sentiment"].value_counts().items()
        },
        "rating_distribution": {
            str(key): int(value)
            for key, value in
            df["rating"].value_counts().sort_index().items()
        },
        "average_helpful_votes": round(
            float(df["helpful_vote"].mean()), 2
        )
    }

    with open(SUMMARY_FILE, "w") as file:
        json.dump(summary, file, indent=4)

    return summary


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n========== EDA STARTED ==========")

    df = load_data()

    print("\nDataset shape:", df.shape)

    plot_sentiment_distribution(df)
    plot_rating_distribution(df)
    plot_review_trends(df)
    plot_verified_purchase(df)
    plot_review_length(df)
    plot_helpful_votes(df)
    plot_sentiment_review_length(df)

    summary = generate_summary(df)

    print("\n========== EDA SUMMARY ==========")

    for key, value in summary.items():
        print(f"\n{key}: {value}")

    print("\nCharts saved in:", FIGURE_DIR)
    print("Summary saved in:", SUMMARY_FILE)

    print("\n========== EDA COMPLETED ==========")


if __name__ == "__main__":
    main()

