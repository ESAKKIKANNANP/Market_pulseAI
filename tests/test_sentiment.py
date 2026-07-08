import pytest
from backend.sentiment import sentiment_analyzer

def test_fallback_analyze_positive():
    text = "Blockbuster earnings and rate cuts surge stocks to a record rally!"
    scores = sentiment_analyzer.fallback_analyze(text)
    
    assert "positive" in scores
    assert "negative" in scores
    assert "neutral" in scores
    assert scores["positive"] > scores["negative"]
    assert pytest.approx(scores["positive"] + scores["negative"] + scores["neutral"]) == 1.0

def test_fallback_analyze_negative():
    text = "Plunging oil prices and rising trade tariffs trigger recession warnings."
    scores = sentiment_analyzer.fallback_analyze(text)
    
    assert scores["negative"] > scores["positive"]
    assert pytest.approx(scores["positive"] + scores["negative"] + scores["neutral"]) == 1.0

def test_fallback_analyze_neutral():
    text = "Markets hold steady as investors await next policy decisions."
    scores = sentiment_analyzer.fallback_analyze(text)
    
    assert scores["neutral"] > scores["positive"]
    assert scores["neutral"] > scores["negative"]
    assert pytest.approx(scores["positive"] + scores["negative"] + scores["neutral"]) == 1.0

def test_main_analyze_interface():
    # Will route to fallback if USE_FINBERT=false
    text = "Crude oil spikes on geopolitics."
    scores = sentiment_analyzer.analyze(text)
    
    assert "positive" in scores
    assert "negative" in scores
    assert "neutral" in scores
    assert pytest.approx(scores["positive"] + scores["negative"] + scores["neutral"]) == 1.0
