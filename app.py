"""
app.py
------
Flask REST API with Swagger UI via flask-restx.
Visit http://localhost:5000 to see the interactive Swagger UI.
"""

import os
import logging

from flask import Flask
from flask_restx import Api, Resource, fields

from model import load_pipeline, MODEL_PATH
from explain import SpamExplainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ── App + Swagger setup ────────────────────────────────────────────────────────
app = Flask(__name__)
api = Api(
    app,
    version="1.0",
    title="NLP Spam Classifier API",
    description="Classifies emails as Spam or Ham with SHAP word-level explanations",
    doc="/",          # Swagger UI served at root
)

ns = api.namespace("predict", description="Spam classification")

# ── Request / Response models (shown in Swagger UI) ───────────────────────────
predict_input = api.model("PredictInput", {
    "text": fields.String(
        required=True,
        description="Email or message text to classify",
        example="Congratulations! You won a FREE iPhone. Click here now!"
    ),
    "top_n": fields.Integer(
        required=False,
        description="Number of top SHAP words to return (default 10)",
        example=5
    ),
})

word_model = api.model("Word", {
    "word":       fields.String(description="Feature word"),
    "shap_value": fields.Float(description="SHAP value (+ = spam, - = ham)"),
    "direction":  fields.String(description="→ spam or → ham"),
})

explanation_model = api.model("Explanation", {
    "method":    fields.String(description="Explainability method used"),
    "note":      fields.String(description="How to read SHAP values"),
    "top_words": fields.List(fields.Nested(word_model)),
})

predict_output = api.model("PredictOutput", {
    "prediction":  fields.String(description="spam or ham"),
    "label":       fields.Integer(description="1=spam, 0=ham"),
    "probability": fields.Float(description="Confidence score"),
    "explanation": fields.Nested(explanation_model),
    "input_text":  fields.String(description="Echoed input (truncated)"),
})

# ── Lazy-load model ────────────────────────────────────────────────────────────
_pipeline  = None
_explainer = None

def get_explainer():
    global _pipeline, _explainer
    if _explainer is None:
        logger.info("Loading model from %s ...", MODEL_PATH)
        _pipeline  = load_pipeline(MODEL_PATH)
        _explainer = SpamExplainer(_pipeline)
        logger.info("Model + explainer ready.")
    return _explainer

# ── Routes ─────────────────────────────────────────────────────────────────────
@ns.route("/")
class Predict(Resource):
    @ns.expect(predict_input, validate=True)
    @ns.marshal_with(predict_output)
    def post(self):
        """Classify text as spam or ham with SHAP explanation"""
        body  = api.payload or {}
        text  = body.get("text", "").strip()
        top_n = int(body.get("top_n", 10))

        if not text:
            api.abort(400, "'text' field is required and must not be empty.")
        if top_n < 1 or top_n > 50:
            api.abort(400, "'top_n' must be between 1 and 50.")

        try:
            explainer = get_explainer()
            result    = explainer.explain(text, top_n=top_n)
        except Exception as exc:
            logger.exception("Prediction failed")
            api.abort(500, f"Prediction failed: {str(exc)}")

        return {
            "prediction":  result["prediction"],
            "label":       result["label"],
            "probability": result["probability"],
            "explanation": {
                "method":    "SHAP LinearExplainer",
                "note":      "positive shap_value pushes toward spam; negative pushes toward ham",
                "top_words": result["top_words"],
            },
            "input_text": text[:500],
        }


@api.route("/health")
class Health(Resource):
    def get(self):
        """Liveness check"""
        return {"status": "ok", "model": MODEL_PATH}


# ── Entrypoint ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    get_explainer()
    app.run(host="0.0.0.0", port=port, debug=False)
