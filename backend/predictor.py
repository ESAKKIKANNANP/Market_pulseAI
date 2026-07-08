import os
import pickle
import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, List
from backend.config import settings
from backend.sentiment import sentiment_analyzer

logger = logging.getLogger("predictor")

class MarketPredictor:
    def __init__(self):
        self.model_dir = settings.MODEL_DIR
        self.meta_path = os.path.join(self.model_dir, "model_metadata.pkl")
        self.model = None
        self.metadata = None
        self.is_loaded = self._load_model()

    def _load_model(self) -> bool:
        """
        Attempts to load the trained model (either XGBoost or Scikit-Learn fallback) and metadata.
        """
        if not os.path.exists(self.meta_path):
            logger.warning(f"Metadata missing at {self.meta_path}. Predictor will run on rule-based fallback.")
            return False

        try:
            # 1. Load Metadata
            with open(self.meta_path, "rb") as f:
                self.metadata = pickle.load(f)
            
            model_type = self.metadata.get("model_type", "xgboost")
            model_file = self.metadata.get("model_file", "xgboost_model.json")
            model_path = os.path.join(self.model_dir, model_file)

            if not os.path.exists(model_path):
                logger.warning(f"Model file {model_file} not found at {model_path}.")
                return False

            # 2. Load the actual model file based on type
            if model_type == "xgboost":
                try:
                    from xgboost import XGBClassifier
                    self.model = XGBClassifier()
                    self.model.load_model(model_path)
                    logger.info("Successfully loaded XGBoost classifier.")
                    return True
                except Exception as ex:
                    logger.warning(
                        f"XGBoost load failed: {ex}. Checking if Scikit-Learn fallback file exists..."
                    )
                    # Try falling back to sklearn if the model is saved under fallback
                    fallback_path = os.path.join(self.model_dir, "fallback_model.pkl")
                    if os.path.exists(fallback_path):
                        with open(fallback_path, "rb") as f:
                            self.model = pickle.load(f)
                        logger.info("Successfully loaded Scikit-Learn fallback model after XGBoost failure.")
                        return True
                    return False
            else:
                # Scikit-learn model loading
                with open(model_path, "rb") as f:
                    self.model = pickle.load(f)
                logger.info(f"Successfully loaded Scikit-Learn fallback model: {model_file}")
                return True

        except Exception as e:
            logger.error(f"Failed to load trained model: {e}. Falling back to rule-based.")
            return False

    def get_sector_code(self, sector: str) -> int:
        """Encodes sector name based on metadata or default mappings."""
        sector_map = {
            "Financials": 0, "Technology": 1, "Energy": 2, 
            "Automotive": 3, "Consumer Goods": 4, "Macroeconomy": 5, "General": 6
        }
        if self.metadata and "sector_map" in self.metadata:
            sector_map = self.metadata["sector_map"]

        if not isinstance(sector, str):
            return sector_map.get("General", 6)
        
        first_sector = sector.split(",")[0].strip()
        return sector_map.get(first_sector, sector_map.get("General", 6))

    def _rule_based_predict(self, sentiment: Dict[str, float], similar_events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Rule-based fallback predictor when ML model is not loaded.
        """
        logger.info("Running rule-based prediction fallback.")
        pos = sentiment.get("positive", 0.0)
        neg = sentiment.get("negative", 0.0)
        
        up_count = sum(1 for e in similar_events if e.get("market_outcome") == "UP")
        down_count = sum(1 for e in similar_events if e.get("market_outcome") == "DOWN")
        total = len(similar_events) or 1
        
        up_ratio = up_count / total
        down_ratio = down_count / total

        score_up = pos * 0.4 + up_ratio * 0.6
        score_down = neg * 0.4 + down_ratio * 0.6
        
        if score_up > score_down + 0.15:
            pred = "UP"
            conf = int(score_up * 100)
        elif score_down > score_up + 0.15:
            pred = "DOWN"
            conf = int(score_down * 100)
        else:
            pred = "NEUTRAL"
            conf = int((1 - abs(score_up - score_down)) * 100)
            
        conf = max(min(conf, 100), 50)

        probs = {"UP": 0.0, "DOWN": 0.0, "NEUTRAL": 0.0}
        if pred == "UP":
            probs["UP"] = conf / 100.0
            probs["DOWN"] = (1.0 - probs["UP"]) * 0.3
            probs["NEUTRAL"] = (1.0 - probs["UP"]) * 0.7
        elif pred == "DOWN":
            probs["DOWN"] = conf / 100.0
            probs["UP"] = (1.0 - probs["DOWN"]) * 0.3
            probs["NEUTRAL"] = (1.0 - probs["DOWN"]) * 0.7
        else:
            probs["NEUTRAL"] = conf / 100.0
            probs["UP"] = (1.0 - probs["NEUTRAL"]) * 0.5
            probs["DOWN"] = (1.0 - probs["NEUTRAL"]) * 0.5

        return {
            "prediction": pred,
            "confidence": conf,
            "probabilities": probs,
            "is_fallback": True
        }

    def predict(
        self, 
        news_text: str, 
        similar_events: List[Dict[str, Any]], 
        prev_return: float = 0.0, 
        volatility: float = 0.008, 
        sector: str = "General"
    ) -> Dict[str, Any]:
        """
        Predicts next-day market movement based on news details, similar events, and market features.
        """
        if not self.is_loaded:
            self.is_loaded = self._load_model()

        # Compute sentiment
        sentiment = sentiment_analyzer.analyze(news_text)

        # If model is not loaded, run rule-based prediction
        if not self.is_loaded:
            return self._rule_based_predict(sentiment, similar_events)

        logger.info(f"Running ML model ({self.metadata.get('model_type')}) prediction inference.")
        
        # Calculate RAG counts
        up_count = sum(1 for e in similar_events if e.get("market_outcome") == "UP")
        down_count = sum(1 for e in similar_events if e.get("market_outcome") == "DOWN")
        neutral_count = sum(1 for e in similar_events if e.get("market_outcome") == "NEUTRAL")
        total_retrieved = len(similar_events) or 1
        
        rag_up_ratio = up_count / total_retrieved
        rag_down_ratio = down_count / total_retrieved
        rag_neutral_ratio = neutral_count / total_retrieved
        
        avg_similarity = np.mean([e.get("similarity_score", 50.0) for e in similar_events]) if similar_events else 50.0
        
        # Encode sector
        sector_code = self.get_sector_code(sector)

        # Build feature dictionary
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

        # Align with training features ordering
        feature_names = self.metadata["feature_names"]
        feat_row = [feat_dict[col] for col in feature_names]
        X_infer = pd.DataFrame([feat_row], columns=feature_names)

        # Run prediction (works identically for sklearn and xgboost since both have predict_proba)
        probs = self.model.predict_proba(X_infer)[0]
        pred_idx = int(np.argmax(probs))
        
        rev_label_map = self.metadata["rev_label_map"]
        prediction = rev_label_map[pred_idx]
        confidence = int(probs[pred_idx] * 100)

        prob_dict = {
            rev_label_map[i]: float(p) for i, p in enumerate(probs)
        }

        return {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": prob_dict,
            "is_fallback": False
        }

# Singleton instance
market_predictor = MarketPredictor()
