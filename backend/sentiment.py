"""
sentiment.py
------------
FinBERT-based sentiment analyzer with TextBlob lexicon fallback.

Bug fix: pipeline() with return_all_scores=True returns List[List[Dict]],
so results[0] gives the inner list of label dicts — iterate over that.
"""

import logging
from typing import Dict
from backend.config import settings

logger = logging.getLogger("sentiment")


class FinBERTSentiment:
    """
    Wrapper for ProsusAI/finbert sentiment analysis model.
    Falls back to a rule-based lexicon analyzer when FinBERT is unavailable.
    """

    def __init__(self):
        self.pipeline = None
        if settings.USE_FINBERT:
            self._load_model()
        else:
            logger.info("FinBERT disabled in config. Using lexicon fallback analyzer.")

    def _load_model(self):
        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForSequenceClassification,
                pipeline as hf_pipeline,
            )
            logger.info("Loading FinBERT tokenizer and model (ProsusAI/finbert)...")
            tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            # return_all_scores=True → output shape: List[List[Dict]]
            # e.g. [[{"label":"positive","score":0.9}, {"label":"negative",...}, ...]]
            self.pipeline = hf_pipeline(
                "sentiment-analysis",
                model=model,
                tokenizer=tokenizer,
                top_k=None,
            )
            logger.info("FinBERT model loaded successfully.")
        except Exception as e:
            logger.warning(
                f"Failed to load FinBERT model: {e}. "
                "Falling back to lexicon-based sentiment analysis."
            )
            self.pipeline = None

    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyzes text sentiment.
        Returns {"positive": float, "negative": float, "neutral": float},
        values approximately sum to 1.0.
        """
        if self.pipeline:
            try:
                # Truncate to ~512 tokens (≈ 1500 chars is a safe proxy)
                truncated = text[:1500] if text else ""

                # pipeline output with return_all_scores=True:
                #   [ [{"label": "positive", "score": 0.91}, ...] ]
                #   ↑ outer list = batch, inner list = all labels
                raw_output = self.pipeline(truncated)

                # raw_output is List[List[Dict]] for a single input
                label_scores = raw_output[0]  # inner list for the first (only) input

                scores = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
                for item in label_scores:
                    label = item["label"].lower()
                    score = float(item["score"])
                    if label in scores:
                        scores[label] = score

                return scores

            except Exception as e:
                logger.error(f"Error during FinBERT prediction: {e}. Running fallback.")

        return self.fallback_analyze(text)

    def fallback_analyze(self, text: str) -> Dict[str, float]:
        """
        Rule-based lexicon sentiment analyzer tuned for financial headlines.
        Returns positive, negative, and neutral scores summing to ~1.0.
        """
        if not text:
            return {"positive": 0.15, "negative": 0.15, "neutral": 0.70}

        text_lower = text.lower()

        pos_words = [
            "surge", "beat", "growth", "rise", "rally", "upgrade", "profit",
            "record", "acceleration", "expansion", "easing", "gain", "optimistic",
            "cut rates", "lower rates", "deal", "rebound", "boost", "outperform",
            "strong", "recovery", "positive", "high", "approve", "dividend",
            "increase", "stable", "confidence", "bullish", "exceed", "improve",
        ]

        neg_words = [
            "hike", "spike", "drop", "decline", "plunge", "war", "tariff",
            "conflict", "selloff", "miss", "slowdown", "compression", "risk",
            "contraction", "inflation", "deficit", "tensions", "collapse",
            "pressure", "falling", "warning", "unemployment", "loss", "cut",
            "downgrade", "weak", "recession", "sanction", "ban", "crisis",
            "concern", "uncertainty", "bearish", "slump", "default", "debt",
        ]

        pos_count = sum(1 for w in pos_words if w in text_lower)
        neg_count = sum(1 for w in neg_words if w in text_lower)

        total = pos_count + neg_count

        if total == 0:
            return {"positive": 0.15, "negative": 0.15, "neutral": 0.70}

        pos_ratio = pos_count / total
        neg_ratio = neg_count / total

        # Scale confidence by how many keywords triggered (capped at 0.90)
        scale = min(total * 0.20, 0.85)

        pos_score = round(pos_ratio * scale, 3)
        neg_score = round(neg_ratio * scale, 3)
        neu_score = round(max(0.0, 1.0 - pos_score - neg_score), 3)

        return {"positive": pos_score, "negative": neg_score, "neutral": neu_score}


# Singleton instance
sentiment_analyzer = FinBERTSentiment()
