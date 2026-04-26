# NLP Spam Classifier with SHAP Explainability

An end-to-end NLP system that classifies emails as **spam or ham**, exposes predictions via a **Flask REST API**, and provides **SHAP-based word-level explanations** for every prediction. Fully containerised with Docker.

---

## Project Structure

```
nlp-spam-classifier/
├── model.py          # Training logic  (TF-IDF + Logistic Regression)
├── explain.py        # Explainability  (SHAP LinearExplainer)
├── app.py            # Flask API layer (/predict, /health, /docs)
├── train.py          # Standalone training entrypoint
├── emails.csv        # Dataset (spam=1 / ham=0)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
└── README.md
```

---

## Explainability Method

This project uses **SHAP (SHapley Additive exPlanations)** with a `LinearExplainer`.

- **Why SHAP?** It provides theoretically grounded, consistent feature attributions based on game theory.
- **Why LinearExplainer?** Our model (TF-IDF + Logistic Regression) is linear — `LinearExplainer` gives **exact** SHAP values, not approximations, and runs in milliseconds.
- **What you get:** Each prediction is accompanied by the top-N words from the input, their SHAP values, and whether they pushed the model toward *spam* or *ham*.

---

## Setup & Running

### Option A — Docker (Recommended)

> Requires Docker installed. The build step trains the model inside the container.

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/nlp-spam-classifier.git
cd nlp-spam-classifier

# 2. Build the image (trains model during build)
docker build -t nlp-app .

# 3. Run the container
docker run -p 5000:5000 nlp-app
```

The API will be available at `http://localhost:5000`.

---

### Option B — Local Python

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model
python train.py

# 4. Start the API
python app.py
```

---

## API Usage

### `GET /health`

```bash
curl http://localhost:5000/health
```

```json
{"status": "ok", "model": "artifacts/pipeline.pkl"}
```

---

### `POST /predict`

**Request:**

```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{
           "text": "Congratulations! You have won a FREE iPhone. Click here to claim your prize now!",
           "top_n": 5
         }'
```

**Response:**

```json
{
  "prediction": "spam",
  "label": 1,
  "probability": 0.9871,
  "explanation": {
    "method": "SHAP LinearExplainer",
    "note": "positive shap_value → pushes toward spam; negative → pushes toward ham",
    "top_words": [
      {"word": "free",            "shap_value": 0.4231, "direction": "→ spam"},
      {"word": "click",           "shap_value": 0.3109, "direction": "→ spam"},
      {"word": "congratulations", "shap_value": 0.2874, "direction": "→ spam"},
      {"word": "prize",           "shap_value": 0.2541, "direction": "→ spam"},
      {"word": "claim",           "shap_value": 0.1983, "direction": "→ spam"}
    ]
  },
  "input_text": "Congratulations! You have won a FREE iPhone. Click here to claim your prize now!"
}
```

**Ham example:**

```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Hi John, the meeting is rescheduled to 3pm tomorrow. Let me know if that works."}'
```

```json
{
  "prediction": "ham",
  "label": 0,
  "probability": 0.9643,
  "explanation": {
    "method": "SHAP LinearExplainer",
    "top_words": [
      {"word": "meeting",     "shap_value": -0.1823, "direction": "→ ham"},
      {"word": "tomorrow",    "shap_value": -0.1204, "direction": "→ ham"},
      {"word": "rescheduled", "shap_value": -0.0931, "direction": "→ ham"}
    ]
  }
}
```

---

### `GET /docs`

Returns a JSON API reference guide:

```bash
curl http://localhost:5000/docs
```

---

## Model Details

| Component      | Choice                          | Reason                                          |
|----------------|---------------------------------|-------------------------------------------------|
| Vectoriser     | TF-IDF (unigrams + bigrams)     | Captures word importance and simple phrases     |
| Classifier     | Logistic Regression             | Fast, interpretable, works well with TF-IDF     |
| Explainability | SHAP `LinearExplainer`          | Exact values, no approximation, millisecond speed |
| Class weight   | `balanced`                      | Handles the 4360 ham / 1368 spam imbalance      |

---

## Dataset

**Spam Email Dataset** — 5728 emails, `text` + `spam` columns (1 = spam, 0 = ham).  
Source: [Kaggle – jackksoncsie/spam-email-dataset](https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset/data)

---

## License

MIT
