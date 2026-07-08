import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import logging
from backend.config import settings
from backend.sentiment import sentiment_analyzer
from backend.rag_engine import RAGEngine

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_model")

# Try importing XGBoost, prepare fallback flag
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception as e:
    logger.warning(f"XGBoost is not fully functional (likely missing libomp on macOS): {e}. Falling back to scikit-learn.")
    XGBOOST_AVAILABLE = False
    from sklearn.ensemble import GradientBoostingClassifier

# Map target label to integers
LABEL_MAP = {"UP": 0, "DOWN": 1, "NEUTRAL": 2}
REV_LABEL_MAP = {0: "UP", 1: "DOWN", 2: "NEUTRAL"}

# Map sector names to integers for encoding
SECTOR_MAP = {
    "Financials": 0,
    "Technology": 1,
    "Energy": 2,
    "Automotive": 3,
    "Consumer Goods": 4,
    "Macroeconomy": 5,
    "General": 6
}

def get_sector_code(sector: str) -> int:
    """Returns encoding for a sector name."""
    if not isinstance(sector, str):
        return SECTOR_MAP["General"]
    first_sector = sector.split(",")[0].strip()
    return SECTOR_MAP.get(first_sector, SECTOR_MAP["General"])

def train():
    csv_path = os.path.join(settings.DATA_DIR, "historical_news_dataset.csv")
    if not os.path.exists(csv_path):
        logger.error(f"Dataset CSV not found at {csv_path}. Please run create_historical_dataset.py first.")
        return

    # Load RAG engine
    rag_engine = RAGEngine()
    if not rag_engine.is_loaded:
        logger.error("RAG engine could not be loaded. Please run rebuild_vectorstore.py first.")
        return

    logger.info("Loading dataset and performing feature engineering...")
    df = pd.read_csv(csv_path)

    features = []
    targets = []

    total_rows = len(df)
    logger.info(f"Processing {total_rows} rows. Extracting sentiment and RAG features...")

    for i, row in df.iterrows():
        headline = str(row["headline"])
        
        # 1. Analyze Sentiment
        sentiment = sentiment_analyzer.analyze(headline)
        
        # 2. Retrieve Similar Events using RAG (excluding self if possible)
        similar_events = rag_engine.query_similar_events(headline, k=6)
        
        # Filter out self-match
        filtered_events = [
            e for e in similar_events 
            if e["headline"].lower() != headline.lower()
        ][:5]
        
        if not filtered_events:
            filtered_events = similar_events[:5]

        # Calculate counts
        up_count = sum(1 for e in filtered_events if e["market_outcome"] == "UP")
        down_count = sum(1 for e in filtered_events if e["market_outcome"] == "DOWN")
        neutral_count = sum(1 for e in filtered_events if e["market_outcome"] == "NEUTRAL")
        total_retrieved = len(filtered_events) or 1
        
        rag_up_ratio = up_count / total_retrieved
        rag_down_ratio = down_count / total_retrieved
        rag_neutral_ratio = neutral_count / total_retrieved
        
        avg_similarity = np.mean([e["similarity_score"] for e in filtered_events]) if filtered_events else 50.0

        # 3. Market features
        prev_return = float(row["nifty_prev_return"])
        volatility = float(row["nifty_volatility"])
        
        # 4. Sector code
        sector_code = get_sector_code(row["sector"])

        feat_dict = {
            "pos_sentiment": sentiment["positive"],
            "neg_sentiment": sentiment["negative"],
            "neu_sentiment": sentiment["neutral"],
            "rag_up_ratio": rag_up_ratio,
            "rag_down_ratio": rag_down_ratio,
            "rag_neutral_ratio": rag_neutral_ratio,
            "rag_avg_similarity": avg_similarity,
            "prev_return": prev_return,
            "volatility": volatility,
            "sector_code": sector_code
        }
        
        features.append(feat_dict)
        targets.append(LABEL_MAP[row["market_outcome"]])

        if (i + 1) % 150 == 0 or (i + 1) == total_rows:
            logger.info(f"Engineered features for {i + 1}/{total_rows} rows.")

    X = pd.DataFrame(features)
    y = np.array(targets)

    # Train-test split
    logger.info("Splitting dataset into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Ensure model folder exists
    os.makedirs(settings.MODEL_DIR, exist_ok=True)
    
    use_xgboost = XGBOOST_AVAILABLE
    model_type = "xgboost"
    model_file_name = "xgboost_model.json"
    
    if use_xgboost:
        logger.info("Training XGBoost Classifier...")
        try:
            model = XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.08,
                objective="multi:softprob",
                num_class=3,
                random_state=42
            )
            model.fit(X_train, y_train)
            model_path = os.path.join(settings.MODEL_DIR, model_file_name)
            model.save_model(model_path)
            logger.info(f"XGBoost model saved to {model_path}")
        except Exception as e:
            logger.error(f"XGBoost training failed, reverting to scikit-learn: {e}")
            use_xgboost = False

    if not use_xgboost:
        logger.info("Training Scikit-Learn Gradient Boosting Classifier fallback...")
        model_type = "sklearn_gbm"
        model_file_name = "fallback_model.pkl"
        
        # Ensure sklearn GBM is imported (since it might not have been imported if XGBoost succeeded)
        from sklearn.ensemble import GradientBoostingClassifier
        
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.08,
            random_state=42
        )
        model.fit(X_train, y_train)
        model_path = os.path.join(settings.MODEL_DIR, model_file_name)
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        logger.info(f"Scikit-Learn fallback model saved to {model_path}")

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred)

    logger.info(f"Model Accuracy: {accuracy:.4f}")
    logger.info(f"Model Precision: {precision:.4f}")
    logger.info(f"Model Recall: {recall:.4f}")
    logger.info(f"Model F1-Score: {f1:.4f}")
    logger.info(f"Confusion Matrix:\n{cm}")

    # Save metadata
    metadata = {
        "feature_names": list(X.columns),
        "label_map": LABEL_MAP,
        "rev_label_map": REV_LABEL_MAP,
        "sector_map": SECTOR_MAP,
        "model_type": model_type,
        "model_file": model_file_name,
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "confusion_matrix": cm.tolist()
        }
    }
    
    meta_path = os.path.join(settings.MODEL_DIR, "model_metadata.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)

    logger.info(f"Saved metadata to {meta_path}.")
    print("Training process finished successfully!")

if __name__ == "__main__":
    train()
