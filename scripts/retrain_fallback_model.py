"""
retrain_fallback_model.py
--------------------------
Standalone script to retrain the GradientBoostingClassifier fallback model
using the CURRENT installed scikit-learn version and save new model files.

This script does NOT require the RAG / vectorstore to be running.
It uses lightweight sentiment features derived from keyword/sector columns
and market return data already present in historical_news_dataset.csv.

Usage:
    python -m scripts.retrain_fallback_model
    # OR run from the project root:
    python scripts/retrain_fallback_model.py
"""

import os
import sys
import pickle
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import sklearn

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("retrain_fallback_model")

# Resolve paths relative to this file's location so the script works from any cwd
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
CSV_PATH = os.path.join(DATA_DIR, "historical_news_dataset.csv")

# ---------------------------------------------------------------------------
# Label / sector maps  (must match predictor.py / train_model.py)
# ---------------------------------------------------------------------------
LABEL_MAP = {"UP": 0, "DOWN": 1, "NEUTRAL": 2}
REV_LABEL_MAP = {0: "UP", 1: "DOWN", 2: "NEUTRAL"}

SECTOR_MAP = {
    "Financials": 0,
    "Technology": 1,
    "Energy": 2,
    "Automotive": 3,
    "Consumer Goods": 4,
    "Macroeconomy": 5,
    "General": 6,
}

# Positive / negative keywords for lightweight sentiment scoring
# (Avoids requiring transformers / FinBERT at retrain time)
POS_KEYWORDS = {
    "surge", "surges", "gain", "gains", "rise", "rises", "rally", "rallies",
    "beat", "beats", "record", "profit", "profits", "growth", "grows", "up",
    "strong", "positive", "upgrade", "upgrades", "outperform", "buy",
    "boost", "boosts", "recovery", "recovers", "high", "higher", "better",
    "approve", "approved", "expand", "expands", "increase", "increases",
    "steady", "stable", "optimistic", "confidence", "bullish",
}

NEG_KEYWORDS = {
    "fall", "falls", "drop", "drops", "decline", "declines", "slump", "slumps",
    "loss", "losses", "miss", "misses", "cut", "cuts", "down", "weak", "weaker",
    "negative", "downgrade", "downgrades", "underperform", "sell",
    "risk", "risks", "uncertainty", "uncertain", "recession", "inflation",
    "rate hike", "tariff", "tariffs", "sanction", "sanctions", "ban",
    "crisis", "default", "debt", "pressure", "pressures", "bearish",
    "concern", "concerns", "warning", "warnings", "delay", "delays",
}

def keyword_sentiment(text: str):
    """Very fast keyword-based sentiment scorer returning (pos, neg, neu) floats."""
    if not isinstance(text, str):
        return 0.33, 0.33, 0.34
    words = set(text.lower().split())
    pos = sum(1 for w in POS_KEYWORDS if w in text.lower())
    neg = sum(1 for w in NEG_KEYWORDS if w in text.lower())
    total = pos + neg
    if total == 0:
        return 0.2, 0.2, 0.6
    pos_score = pos / (total + 1e-9)
    neg_score = neg / (total + 1e-9)
    neu_score = max(0.0, 1.0 - pos_score - neg_score)
    return round(pos_score, 4), round(neg_score, 4), round(neu_score, 4)

# Try to use the project's own sentiment analyzer if available
def get_sentiment_analyzer():
    """Tries to import the project's SentimentAnalyzer; falls back to keyword scoring."""
    try:
        # Insert project root so backend imports work
        if PROJECT_ROOT not in sys.path:
            sys.path.insert(0, PROJECT_ROOT)
        from backend.sentiment import sentiment_analyzer
        logger.info("Using project SentimentAnalyzer (TextBlob/FinBERT) for feature extraction.")
        return sentiment_analyzer
    except Exception as e:
        logger.warning(f"Could not import project sentiment analyzer ({e}). Using keyword fallback.")
        return None

def get_sector_code(sector: str) -> int:
    if not isinstance(sector, str):
        return SECTOR_MAP["General"]
    first_sector = sector.split(",")[0].strip()
    return SECTOR_MAP.get(first_sector, SECTOR_MAP["General"])

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame, sentiment_analyzer=None) -> pd.DataFrame:
    """
    Build the 10-feature DataFrame that matches what predictor.py / train_model.py
    expects at inference time.

    Features (in order):
        pos_sentiment, neg_sentiment, neu_sentiment,
        rag_up_ratio, rag_down_ratio, rag_neutral_ratio, rag_avg_similarity,
        prev_return, volatility, sector_code
    """
    records = []
    total = len(df)
    logger.info(f"Engineering features for {total} rows …")

    # Pre-compute global outcome ratios for a lightweight "RAG-like" approximation.
    # We use a rolling 10-row window of past outcomes as a proxy for what the
    # RAG system would retrieve (similar historical events).
    outcomes = df["market_outcome"].tolist()

    for i, row in df.iterrows():
        headline = str(row.get("headline", ""))

        # --- Sentiment ---
        if sentiment_analyzer is not None:
            try:
                s = sentiment_analyzer.analyze(headline)
                pos = float(s.get("positive", 0.2))
                neg = float(s.get("negative", 0.2))
                neu = float(s.get("neutral", 0.6))
            except Exception:
                pos, neg, neu = keyword_sentiment(headline)
        else:
            pos, neg, neu = keyword_sentiment(headline)

        # --- RAG-proxy: use a window of ±15 surrounding rows (excluding self) ---
        window_start = max(0, i - 15)
        window_end = min(total, i + 16)
        window_outcomes = [outcomes[j] for j in range(window_start, window_end) if j != i]

        if window_outcomes:
            up_c = window_outcomes.count("UP")
            dn_c = window_outcomes.count("DOWN")
            nu_c = window_outcomes.count("NEUTRAL")
            wt = len(window_outcomes)
            rag_up_ratio = up_c / wt
            rag_down_ratio = dn_c / wt
            rag_neutral_ratio = nu_c / wt
        else:
            rag_up_ratio = rag_down_ratio = rag_neutral_ratio = 1.0 / 3.0

        # similarity score approximation: constant 50 (matches predictor default)
        rag_avg_similarity = 50.0

        # --- Market features ---
        prev_return = float(row.get("nifty_prev_return", 0.0))
        volatility = float(row.get("nifty_volatility", 0.008))

        # --- Sector ---
        sector_code = get_sector_code(row.get("sector", "General"))

        records.append({
            "pos_sentiment": pos,
            "neg_sentiment": neg,
            "neu_sentiment": neu,
            "rag_up_ratio": rag_up_ratio,
            "rag_down_ratio": rag_down_ratio,
            "rag_neutral_ratio": rag_neutral_ratio,
            "rag_avg_similarity": rag_avg_similarity,
            "prev_return": prev_return,
            "volatility": volatility,
            "sector_code": sector_code,
        })

        if (i + 1) % 150 == 0 or (i + 1) == total:
            logger.info(f"  … processed {i + 1}/{total} rows")

    return pd.DataFrame(records)

# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def retrain():
    logger.info(f"scikit-learn version: {sklearn.__version__}")
    logger.info(f"Dataset path        : {CSV_PATH}")
    logger.info(f"Model output dir    : {MODEL_DIR}")

    if not os.path.exists(CSV_PATH):
        logger.error(
            f"Dataset not found at {CSV_PATH}. "
            "Please run scripts/create_historical_dataset.py first."
        )
        return False

    # Load dataset
    df = pd.read_csv(CSV_PATH)
    logger.info(f"Loaded {len(df)} rows from dataset.")

    # Drop rows with missing essential columns
    required_cols = {"headline", "market_outcome", "nifty_prev_return", "nifty_volatility", "sector"}
    missing = required_cols - set(df.columns)
    if missing:
        logger.error(f"Dataset is missing columns: {missing}")
        return False

    df = df.dropna(subset=["market_outcome"]).reset_index(drop=True)
    logger.info(f"After dropping NaN targets: {len(df)} rows remain.")

    # Check label distribution
    dist = df["market_outcome"].value_counts().to_dict()
    logger.info(f"Label distribution: {dist}")

    if len(dist) < 2:
        logger.error("Need at least 2 distinct labels to train a classifier.")
        return False

    # Build targets
    y = np.array([LABEL_MAP[v] for v in df["market_outcome"]])

    # Get sentiment analyzer (optional)
    sa = get_sentiment_analyzer()

    # Build features
    X = build_features(df, sentiment_analyzer=sa)

    # Train / test split (stratified to handle class imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Train GradientBoostingClassifier
    logger.info("Training GradientBoostingClassifier …")
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        random_state=42,
    )
    model.fit(X_train, y_train)
    logger.info("Training complete.")

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy  = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    logger.info(f"Accuracy  : {accuracy:.4f}")
    logger.info(f"Precision : {precision:.4f}")
    logger.info(f"Recall    : {recall:.4f}")
    logger.info(f"F1-Score  : {f1:.4f}")
    logger.info(f"Confusion Matrix:\n{cm}")

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "fallback_model.pkl")
    with open(model_path, "wb") as fh:
        pickle.dump(model, fh)
    logger.info(f"Saved model → {model_path}")

    # Save metadata (must be compatible with predictor.py expectations)
    metadata = {
        "feature_names": list(X.columns),
        "label_map": LABEL_MAP,
        "rev_label_map": REV_LABEL_MAP,
        "sector_map": SECTOR_MAP,
        "model_type": "sklearn_gbm",
        "model_file": "fallback_model.pkl",
        "sklearn_version": sklearn.__version__,
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "confusion_matrix": cm.tolist(),
        },
    }
    meta_path = os.path.join(MODEL_DIR, "model_metadata.pkl")
    with open(meta_path, "wb") as fh:
        pickle.dump(metadata, fh)
    logger.info(f"Saved metadata → {meta_path}")

    print("\n✅ Retraining complete!")
    print(f"   Model   : {model_path}")
    print(f"   Metadata: {meta_path}")
    print(f"   Accuracy: {accuracy:.4f}  |  F1: {f1:.4f}")
    print(f"   scikit-learn: {sklearn.__version__}")
    return True

if __name__ == "__main__":
    success = retrain()
    sys.exit(0 if success else 1)
