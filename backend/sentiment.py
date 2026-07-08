import logging
from typing import Dict
from backend.config import settings

logger = logging.getLogger("sentiment")

class FinBERTSentiment:
    """
    Wrapper for ProsusAI/finbert sentiment analysis model.
    """
    def __init__(self):
        self.pipeline = None
        if settings.USE_FINBERT:
            self._load_model()
        else:
            logger.info("FinBERT disabled in config. Using fallback analyzer.")

    def _load_model(self):
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
            logger.info("Loading FinBERT tokenizer and model (ProsusAI/finbert)...")
            tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            self.pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, return_all_scores=True)
            logger.info("FinBERT model loaded successfully.")
        except Exception as e:
            logger.warning(
                f"Failed to load FinBERT model: {e}. "
                "Falling back to lexicon-based sentiment analysis."
            )
            self.pipeline = None

    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyzes text sentiment and returns a dictionary of positive, negative, and neutral scores.
        Scores sum up to ~1.0.
        """
        if self.pipeline:
            try:
                # Truncate text to fit max length of BERT (512 tokens)
                truncated_text = text[:1500]
                results = self.pipeline(truncated_text)[0]
                
                scores = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
                for res in results:
                    label = res["label"].lower()
                    score = float(res["score"])
                    if label in scores:
                        scores[label] = score
                return scores
            except Exception as e:
                logger.error(f"Error during FinBERT prediction: {e}. Running fallback.")

        return self.fallback_analyze(text)

    def fallback_analyze(self, text: str) -> Dict[str, float]:
        """
        A rule-based lexicon sentiment analyzer tailored for financial headlines.
        Returns positive, negative, and neutral scores.
        """
        text_lower = text.lower()
        
        # Financial keywords weights
        pos_words = [
            "surge", "beat", "growth", "rise", "rally", "upgrade", "profit", 
            "record", "acceleration", "expansion", "easing", "gain", "optimistic",
            "cut", "lower rates", "deal", "rebound", "boost"
        ]
        
        neg_words = [
            "hike", "spike", "drop", "decline", "plunge", "war", "tariff", 
            "conflict", "selloff", "miss", "slowdown", "compression", "risk", 
            "contraction", "inflation", "deficit", "tensions", "collapse", 
            "pressure", "falling", "warnings", "unemployment"
        ]
        
        pos_count = sum(text_lower.count(word) for word in pos_words)
        neg_count = sum(text_lower.count(word) for word in neg_words)
        
        total = pos_count + neg_count
        
        if total == 0:
            # Neutral baseline
            return {"positive": 0.15, "negative": 0.15, "neutral": 0.70}
            
        pos_ratio = pos_count / total
        neg_ratio = neg_count / total
        
        # Introduce a confidence scale
        scale = min(total * 0.25, 0.90)  # Max confidence from lexical cues
        
        pos_score = round(pos_ratio * scale, 3)
        neg_score = round(neg_ratio * scale, 3)
        neu_score = round(1.0 - (pos_score + neg_score), 3)
        
        return {
            "positive": pos_score,
            "negative": neg_score,
            "neutral": neu_score
        }

# Singleton instance
sentiment_analyzer = FinBERTSentiment()
