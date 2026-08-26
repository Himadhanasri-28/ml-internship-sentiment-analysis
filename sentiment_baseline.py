"""
Sentiment Analysis on Product Reviews - Baseline Model
Virtual Junior Machine Learning Analyst Internship

This script implements the Logistic Regression + TF-IDF baseline described
in the Week 1 (blueprint) and Week 3 (model development) reports.

To use with the real Amazon Fine Food Reviews dataset:
1. Download from Kaggle: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
2. Replace the sample_data() function below with:
       df = pd.read_csv("Reviews.csv")
3. Run: python sentiment_baseline.py
"""

import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score


def sample_data():
    """Small sample dataset to demonstrate the pipeline end-to-end.
    Replace this with the real Amazon Fine Food Reviews CSV for full training."""
    reviews = [
        "This product is amazing, I love it so much!",
        "Absolutely terrible, waste of money, do not buy.",
        "It's okay, nothing special but does the job.",
        "Best purchase I've made this year, highly recommend!",
        "Broke after two days, very disappointed.",
        "Average quality, works as expected.",
        "Not bad, but not great either. Decent for the price.",
        "Horrible customer service and the product is defective.",
        "Exceeded my expectations, will buy again!",
        "Complete waste, the item arrived damaged and unusable.",
        "Pretty good overall, satisfied with the purchase.",
        "Mediocre at best, wouldn't recommend to others.",
    ]
    labels = [
        "Positive", "Negative", "Neutral", "Positive", "Negative", "Neutral",
        "Neutral", "Negative", "Positive", "Negative", "Positive", "Neutral",
    ]
    return pd.DataFrame({"review_text": reviews, "sentiment": labels})


def clean_text(text):
    """Basic text cleaning: lowercase, strip URLs/HTML/punctuation noise."""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags
    text = re.sub(r"http\S+", " ", text)         # remove URLs
    text = re.sub(r"[^a-z0-9\s']", " ", text)     # keep letters, numbers, apostrophes
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    df = sample_data()
    df["clean_text"] = df["review_text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["sentiment"],
        test_size=0.3, random_state=42, stratify=df["sentiment"]
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Macro F1-score:", round(f1_score(y_test, y_pred, average="macro"), 3))


if __name__ == "__main__":
    main()
