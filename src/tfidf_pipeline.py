
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "data/processed/electronics_reviews_cleaned.csv"

MODEL_DIR = "models/tfidf"
REPORT_DIR = "reports"

VECTORIZER_FILE = os.path.join(
    MODEL_DIR, "tfidf_vectorizer.pkl"
)

FEATURES_FILE = os.path.join(
    MODEL_DIR, "tfidf_feature_names.json"
)

TRAIN_FILE = os.path.join(
    MODEL_DIR, "X_train.npz"
)

TEST_FILE = os.path.join(
    MODEL_DIR, "X_test.npz"
)

SPLIT_FILE = os.path.join(
    MODEL_DIR, "train_test_split.csv"
)

VOCAB_REPORT = os.path.join(
    REPORT_DIR, "tfidf_vocabulary_report.json"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_FEATURES = 15000


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run the preprocessing pipeline first."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "cleaned_text",
        "sentiment"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df.dropna(
        subset=["cleaned_text", "sentiment"]
    ).copy()

    df["cleaned_text"] = (
        df["cleaned_text"].astype(str).str.strip()
    )

    df = df[df["cleaned_text"] != ""]

    return df


# --------------------------------------------------
# TRAIN TEST SPLIT
# --------------------------------------------------

def split_data(df):

    X = df["cleaned_text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# TF-IDF VECTORIZATION
# --------------------------------------------------

def build_vectorizer():

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        stop_words="english",
        dtype="float32"
    )

    return vectorizer


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(vectorizer, X_train, X_test):

    print("\nFitting TF-IDF on training data...")

    X_train_tfidf = vectorizer.fit_transform(
        X_train
    )

    print("Transforming test data...")

    X_test_tfidf = vectorizer.transform(
        X_test
    )

    return X_train_tfidf, X_test_tfidf


# --------------------------------------------------
# FEATURE IMPORTANCE USING CHI-SQUARE
# --------------------------------------------------

def calculate_top_features(
    X_train_tfidf,
    y_train,
    vectorizer
):

    feature_names = vectorizer.get_feature_names_out()

    chi_scores = chi2(
        X_train_tfidf,
        y_train
    )[0]

    top_indices = chi_scores.argsort()[::-1][:30]

    top_features = [
        {
            "feature": str(feature_names[index]),
            "chi_square_score": float(
                chi_scores[index]
            )
        }
        for index in top_indices
    ]

    return top_features


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

def save_outputs(
    vectorizer,
    X_train_tfidf,
    X_test_tfidf,
    X_train,
    X_test,
    y_train,
    y_test,
    top_features
):

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    # Save fitted vectorizer
    joblib.dump(
        vectorizer,
        VECTORIZER_FILE
    )

    # Save sparse matrices
    from scipy.sparse import save_npz

    save_npz(TRAIN_FILE, X_train_tfidf)
    save_npz(TEST_FILE, X_test_tfidf)

    # Save feature names
    feature_names = (
        vectorizer.get_feature_names_out().tolist()
    )

    with open(FEATURES_FILE, "w") as file:
        json.dump(feature_names, file)

    # Save split metadata and labels
    split_df = pd.DataFrame({
        "split": (
            ["train"] * len(X_train)
            + ["test"] * len(X_test)
        ),
        "sentiment": (
            list(y_train)
            + list(y_test)
        )
    })

    split_df.to_csv(
        SPLIT_FILE,
        index=False
    )

    # Save vocabulary report
    report = {
        "training_samples": int(X_train_tfidf.shape[0]),
        "testing_samples": int(X_test_tfidf.shape[0]),
        "vocabulary_size": int(len(feature_names)),
        "training_matrix_shape": list(
            X_train_tfidf.shape
        ),
        "testing_matrix_shape": list(
            X_test_tfidf.shape
        ),
        "training_matrix_density": float(
            X_train_tfidf.nnz /
            (X_train_tfidf.shape[0] *
             X_train_tfidf.shape[1])
        ),
        "top_chi_square_features": top_features
    }

    with open(VOCAB_REPORT, "w") as file:
        json.dump(report, file, indent=4)

    return report


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n========== TF-IDF PIPELINE STARTED ==========")

    df = load_data()

    print("Dataset shape:", df.shape)

    X_train, X_test, y_train, y_test = split_data(df)

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    vectorizer = build_vectorizer()

    X_train_tfidf, X_test_tfidf = extract_features(
        vectorizer,
        X_train,
        X_test
    )

    top_features = calculate_top_features(
        X_train_tfidf,
        y_train,
        vectorizer
    )

    report = save_outputs(
        vectorizer,
        X_train_tfidf,
        X_test_tfidf,
        X_train,
        X_test,
        y_train,
        y_test,
        top_features
    )

    print("\n========== TF-IDF RESULTS ==========")

    print("Training matrix:", report["training_matrix_shape"])
    print("Testing matrix:", report["testing_matrix_shape"])
    print("Vocabulary size:", report["vocabulary_size"])

    print("\nTop TF-IDF features:")

    for item in top_features[:15]:
        print(
            item["feature"],
            "->",
            round(item["chi_square_score"], 3)
        )

    print("\nTF-IDF pipeline completed successfully!")


if __name__ == "__main__":
    main()
