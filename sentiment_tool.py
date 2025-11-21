
import re
import string
import joblib
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\\S+", "", text)
    text = re.sub(r"@\\w+", "", text)
    text = re.sub(r"#\\w+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\\d+", "", text)
    return text.strip()


def load_data_from_csv(csv_path: str):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns")
    df["text"] = df["text"].astype(str).apply(preprocess_text)
    df = df.dropna(subset=["text", "label"])
    return df


def train_and_save(csv_path: str, model_path="sentiment_model.pkl", vectorizer_path="vectorizer.pkl", test_size=0.3, random_state=42):
    df = load_data_from_csv(csv_path)
    X = df["text"]
    y = df["label"]

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=test_size, random_state=random_state, stratify=y if len(y.unique())>1 else None)

    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("\\n=== Evaluation on test set ===")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("F1 Score:", f1_score(y_test, preds, average='weighted'))
    print("\\nClassification Report:")
    print(classification_report(y_test, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"\\nSaved model -> {model_path}")
    print(f"Saved vectorizer -> {vectorizer_path}")


def load_model(model_path="sentiment_model.pkl", vectorizer_path="vectorizer.pkl"):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def sentiment_cli(model_path="sentiment_model.pkl", vectorizer_path="vectorizer.pkl"):
    model, vectorizer = load_model(model_path, vectorizer_path)
    print("\\n--- Sentiment Analysis CLI ---")
    print("Type 'exit' to quit. Type 'help' for commands.\\n")

    while True:
        text = input("Enter text: ").strip()
        if text.lower() == "exit":
            break
        if text.lower() == "help":
            print("Commands:")
            print("  exit - quit")
            print("  help - show this help")
            print("  reload - reload model and vectorizer from disk")
            continue
        if text.lower() == "reload":
            model, vectorizer = load_model(model_path, vectorizer_path)
            print("Reloaded model and vectorizer.")
            continue

        cleaned = preprocess_text(text)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(vec).max()
            print(f"Predicted Sentiment: {pred} (confidence: {prob:.2f})")
        else:
            print(f"Predicted Sentiment: {pred}")
        print("-" * 24)


def main():
    parser = argparse.ArgumentParser(description="Sentiment Analysis Tool")
    parser.add_argument("--train", action="store_true", help="Train model from CSV")
    parser.add_argument("--cli", action="store_true", help="Run sentiment CLI (requires saved model)")
    parser.add_argument("--sample", action="store_true", help="Use included sample dataset (tweet_style_100.csv) when training")
    args = parser.parse_args()

    if args.train:
        if args.sample:
            csv_path = Path(__file__).parent / "tweet_style_100.csv"
            csv_path = str(csv_path)
            print(f"Using sample CSV: {csv_path}")
        else:
            csv_path = input("Enter CSV file path: ").strip()
        try:
            train_and_save(csv_path)
        except Exception as e:
            print("Error during training:", e)
            sys.exit(1)

    elif args.cli:
        try:
            sentiment_cli()
        except Exception as e:
            print("Error running CLI:", e)
            sys.exit(1)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
