"""
Amazon Product Review Sentiment Analysis
Week 3 Internship Project

Train a TF-IDF + Logistic Regression model to classify reviews as
positive or negative. Uses a small included sample dataset by default.
"""

from pathlib import Path
import argparse
import re
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "sample_reviews.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = MODEL_DIR / "sentiment_model.joblib"


def clean_text(text: str) -> str:
    """Basic text cleanup while preserving useful words and negations."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load a CSV, normalize column names, remove unusable rows and duplicates."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Accept common column names from public Amazon review datasets.
    text_candidates = ["review_text", "review", "text", "content", "verified_review"]
    label_candidates = ["sentiment", "label", "polarity"]
    text_col = next((c for c in text_candidates if c in df.columns), None)
    label_col = next((c for c in label_candidates if c in df.columns), None)

    if text_col is None or label_col is None:
        raise ValueError(
            "CSV must contain a review text column (review_text/review/text) "
            "and a sentiment column (sentiment/label/polarity)."
        )

    data = df[[text_col, label_col]].copy()
    data.columns = ["review_text", "sentiment"]
    data = data.dropna(subset=["review_text", "sentiment"])
    data["review_text"] = data["review_text"].astype(str).map(clean_text)
    data["sentiment"] = data["sentiment"].astype(str).str.strip().str.lower()

    # Normalize common label formats.
    label_map = {
        "1": "positive", "2": "positive", "4": "positive", "5": "positive",
        "0": "negative", "3": "negative", "-1": "negative",
        "pos": "positive", "neg": "negative",
        "positive": "positive", "negative": "negative",
    }
    data["sentiment"] = data["sentiment"].map(label_map)
    data = data.dropna(subset=["sentiment"])
    data = data[data["review_text"].str.len() > 0]
    data = data.drop_duplicates(subset=["review_text"]).reset_index(drop=True)

    if data["sentiment"].nunique() != 2:
        raise ValueError("After cleaning, the dataset must contain both positive and negative labels.")
    if data["sentiment"].value_counts().min() < 2:
        raise ValueError("At least two examples per sentiment class are required.")

    return data


def build_model() -> Pipeline:
    """Create a reproducible text classification pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=12000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=1,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )),
    ])


def train(data_path: Path) -> None:
    """Train, evaluate, save the model, and write evaluation artifacts."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    data = load_and_clean_data(data_path)
    X = data["review_text"]
    y = data["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, pos_label="positive", zero_division=0)

    print("\n" + "=" * 58)
    print("       AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
    print("=" * 58)
    print(f"Total usable reviews : {len(data)}")
    print(f"Training reviews     : {len(X_train)}")
    print(f"Testing reviews      : {len(X_test)}")
    print(f"Accuracy             : {accuracy:.3f} ({accuracy:.1%})")
    print(f"Positive-class F1    : {f1:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    report = classification_report(y_test, predictions, zero_division=0)
    (OUTPUT_DIR / "classification_report.txt").write_text(
        f"Accuracy: {accuracy:.4f}\nPositive-class F1: {f1:.4f}\n\n{report}",
        encoding="utf-8",
    )

    cm = confusion_matrix(y_test, predictions, labels=["negative", "positive"])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Negative", "Positive"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Sentiment Model - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Evaluation files saved in: {OUTPUT_DIR.relative_to(ROOT)}/")
    print("\nNote: the included dataset is a small demonstration dataset. "
          "Use a larger labelled dataset for meaningful real-world performance.")


def predict_review(review: str) -> tuple[str, float]:
    """Load the saved model and predict one new review."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run 'python main.py train' first.")

    model = joblib.load(MODEL_PATH)
    cleaned = clean_text(review)
    if not cleaned:
        raise ValueError("Please enter a review containing text.")

    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    confidence = float(max(probabilities))
    return prediction, confidence


def interactive_predict() -> None:
    print("\nAMAZON REVIEW SENTIMENT PREDICTOR")
    print("Type 'exit' to return to the menu.")
    while True:
        review = input("\nEnter a product review: ").strip()
        if review.lower() in {"exit", "quit"}:
            break
        try:
            sentiment, confidence = predict_review(review)
            print(f"Predicted sentiment: {sentiment.upper()}")
            print(f"Model confidence:    {confidence:.1%}")
        except (ValueError, FileNotFoundError) as error:
            print(f"Error: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Amazon Product Review Sentiment Analysis"
    )
    parser.add_argument(
        "command", nargs="?", choices=["train", "predict", "menu"],
        default="menu", help="train model, predict a review, or open menu"
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA,
        help="CSV dataset path (default: data/sample_reviews.csv)"
    )
    parser.add_argument("--review", type=str, help="Review text to classify")
    args = parser.parse_args()

    try:
        if args.command == "train":
            train(args.data)
        elif args.command == "predict":
            if not args.review:
                parser.error("predict requires --review 'your review text'")
            sentiment, confidence = predict_review(args.review)
            print(f"Sentiment: {sentiment.upper()} | Confidence: {confidence:.1%}")
        else:
            print("\nAMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
            print("1. Train / evaluate model")
            print("2. Predict a new review")
            print("3. Exit")
            choice = input("Choose an option (1-3): ").strip()
            if choice == "1":
                train(args.data)
            elif choice == "2":
                interactive_predict()
            elif choice == "3":
                print("Goodbye.")
            else:
                print("Invalid option.")
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"\nProject error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
