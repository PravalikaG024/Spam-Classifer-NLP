"""
explain.py
----------
Explainability layer using SHAP (SHapley Additive exPlanations).

For a TF-IDF + Logistic Regression pipeline we use shap.LinearExplainer,
which is exact (not approximate) and very fast.

Public API
----------
    explainer = SpamExplainer(pipeline)
    result    = explainer.explain(text, top_n=10)
    # result is a dict with keys: prediction, probability, top_words
"""

import re
import logging
from typing import List, Dict, Any

import numpy as np
import shap
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


# ── Text cleaning (mirrors model.py) ──────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Explainer ──────────────────────────────────────────────────────────────────
class SpamExplainer:
    """
    Wraps a trained sklearn Pipeline (TfidfVectorizer + LogisticRegression)
    and exposes a single `.explain(text)` method.
    """

    def __init__(self, pipeline: Pipeline):
        self.pipeline  = pipeline
        self.vectorizer = pipeline.named_steps["tfidf"]
        self.clf        = pipeline.named_steps["clf"]

        # Build background dataset for LinearExplainer using the zero vector
        # (equivalent to an empty / mean document)
        background = np.zeros((1, len(self.vectorizer.get_feature_names_out())))
        self.explainer = shap.LinearExplainer(
            self.clf,
            background,
            feature_perturbation="interventional",
        )
        logger.info("SHAP LinearExplainer initialised.")

    # ── Core explain method ────────────────────────────────────────────────────
    def explain(self, text: str, top_n: int = 10) -> Dict[str, Any]:
        """
        Parameters
        ----------
        text  : raw input text (will be cleaned internally)
        top_n : how many top contributing words to return

        Returns
        -------
        dict with keys:
            prediction  – "spam" or "ham"
            probability – float, confidence for predicted class
            label       – 1 (spam) or 0 (ham)
            top_words   – list of {word, shap_value, direction} dicts
                          sorted by |shap_value| descending
        """
        cleaned = clean_text(text)

        # Vectorise
        X_vec = self.vectorizer.transform([cleaned])   # sparse (1, n_features)
        X_dense = X_vec.toarray()

        # Predict
        proba = self.clf.predict_proba(X_dense)[0]     # [p_ham, p_spam]
        label = int(np.argmax(proba))
        prediction = "spam" if label == 1 else "ham"
        probability = float(proba[label])

        # SHAP values → shape (1, n_features)
        shap_values = self.explainer.shap_values(X_dense)

        # shap_values may be list (one array per class) or 2-D array
        if isinstance(shap_values, list):
            # index 1 = spam class
            sv = shap_values[1][0]
        else:
            # 2-D array: rows = samples, cols = features
            sv = shap_values[0]

        feature_names = self.vectorizer.get_feature_names_out()

        # Only keep features present in this document (non-zero TF-IDF weight)
        nonzero_idx = X_dense[0].nonzero()[0]

        if len(nonzero_idx) == 0:
            top_words = []
        else:
            # Sort by absolute SHAP value among present features
            sorted_idx = nonzero_idx[np.argsort(-np.abs(sv[nonzero_idx]))]
            top_idx = sorted_idx[:top_n]

            top_words = [
                {
                    "word":       feature_names[i],
                    "shap_value": round(float(sv[i]), 6),
                    "direction":  "→ spam" if sv[i] > 0 else "→ ham",
                }
                for i in top_idx
            ]

        return {
            "prediction":  prediction,
            "probability": round(probability, 4),
            "label":       label,
            "top_words":   top_words,
        }


# ── Quick smoke-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pickle
    import os

    MODEL_PATH = os.path.join("artifacts", "pipeline.pkl")
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)

    explainer = SpamExplainer(pipeline)

    samples = [
        "Congratulations! You won a FREE iPhone. Click here to claim your prize now!",
        "Hi John, the meeting is scheduled for tomorrow at 10am. Please confirm.",
    ]

    for s in samples:
        result = explainer.explain(s, top_n=5)
        print(f"\nText    : {s[:60]}…")
        print(f"Result  : {result['prediction']} ({result['probability']*100:.1f}%)")
        print("Top words:")
        for w in result["top_words"]:
            print(f"  {w['word']:20s}  shap={w['shap_value']:+.4f}  {w['direction']}")
