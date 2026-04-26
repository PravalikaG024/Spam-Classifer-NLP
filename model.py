
import os
import re
import pickle
import logging

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH  = os.getenv("DATA_PATH", "emails.csv")
MODEL_DIR  = os.getenv("MODEL_DIR", "artifacts")
MODEL_PATH = os.path.join(MODEL_DIR, "pipeline.pkl")


# ── Text cleaning ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Lowercase, strip HTML/URLs/numbers/punctuation."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = re.sub(r"<[^>]+>", " ", text)                 # remove HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)                # keep only letters
    text = re.sub(r"\s+", " ", text).strip()             # collapse whitespace
    return text


# ── Training ───────────────────────────────────────────────────────────────────
def train(data_path: str = DATA_PATH) -> Pipeline:
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_csv(data_path)

    # Validate expected columns
    if "text" not in df.columns or "spam" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'spam' columns.")

    df = df.dropna(subset=["text", "spam"])
    df["clean"] = df["text"].apply(clean_text)

    X = df["clean"].values
    y = df["spam"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info("Train size: %d  |  Test size: %d", len(X_train), len(X_test))

    # Build sklearn Pipeline so vectoriser + model travel together
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20_000,
            ngram_range=(1, 2),       # unigrams + bigrams
            sublinear_tf=True,        # log-scaled TF
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",  # handles class imbalance
            solver="lbfgs",
        )),
    ])

    logger.info("Training pipeline …")
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info("Test accuracy: %.4f", acc)
    logger.info("\n%s", classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    return pipeline


def save_pipeline(pipeline: Pipeline, path: str = MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    logger.info("Pipeline saved to %s", path)


def load_pipeline(path: str = MODEL_PATH) -> Pipeline:
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = train()
    save_pipeline(pipeline)
    logger.info("Done.")
