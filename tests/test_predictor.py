import pytest
from backend.predictor import MarketPredictor

def test_rule_based_fallback_positive():
    predictor = MarketPredictor()
    
    sentiment = {"positive": 0.8, "negative": 0.1, "neutral": 0.1}
    similar_events = [
        {"market_outcome": "UP"},
        {"market_outcome": "UP"},
        {"market_outcome": "NEUTRAL"}
    ]
    
    res = predictor._rule_based_predict(sentiment, similar_events)
    assert res["prediction"] == "UP"
    assert res["confidence"] >= 50 and res["confidence"] <= 100
    assert "UP" in res["probabilities"]

def test_rule_based_fallback_negative():
    predictor = MarketPredictor()
    
    sentiment = {"positive": 0.1, "negative": 0.8, "neutral": 0.1}
    similar_events = [
        {"market_outcome": "DOWN"},
        {"market_outcome": "DOWN"},
        {"market_outcome": "NEUTRAL"}
    ]
    
    res = predictor._rule_based_predict(sentiment, similar_events)
    assert res["prediction"] == "DOWN"
    assert res["confidence"] >= 50 and res["confidence"] <= 100
    assert "DOWN" in res["probabilities"]

def test_predict_interface():
    predictor = MarketPredictor()
    similar_events = [
        {"headline": "event 1", "market_outcome": "UP", "similarity_score": 90.0, "sector": "General"},
        {"headline": "event 2", "market_outcome": "NEUTRAL", "similarity_score": 80.0, "sector": "General"}
    ]
    
    res = predictor.predict(
        news_text="RBI interest rates cut",
        similar_events=similar_events,
        prev_return=0.002,
        volatility=0.007,
        sector="Financials"
    )
    
    assert "prediction" in res
    assert "confidence" in res
    assert "probabilities" in res
    assert res["prediction"] in ["UP", "DOWN", "NEUTRAL"]
