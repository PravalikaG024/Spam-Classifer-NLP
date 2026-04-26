"""
train.py
--------
Standalone script to train the model and save artifacts.
Run this before starting the API server, or let the Dockerfile handle it.

Usage:
    python train.py                         # uses emails.csv by default
    DATA_PATH=/data/emails.csv python train.py
"""

from model import train, save_pipeline

if __name__ == "__main__":
    pipeline = train()
    save_pipeline(pipeline)
