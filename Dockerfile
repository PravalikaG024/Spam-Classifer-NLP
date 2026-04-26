# ── Base image ─────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# Keeps Python from generating .pyc files, enables stdout/stderr flushing
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ── Working directory ──────────────────────────────────────────────────────────
WORKDIR /app

# ── System dependencies ────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Source code & data ─────────────────────────────────────────────────────────
COPY model.py   .
COPY explain.py .
COPY app.py     .
COPY train.py   .
COPY emails.csv .

# ── Train model at build time → artifacts baked into the image ─────────────────
RUN python train.py

# ── Expose port ────────────────────────────────────────────────────────────────
EXPOSE 5000

# ── Start production server ────────────────────────────────────────────────────
# gunicorn with 2 workers; pre-load loads the model once and forks
CMD ["gunicorn", \
     "--bind", "0.0.0.0:5000", \
     "--workers", "2", \
     "--timeout", "120", \
     "--preload", \
     "app:app"]
