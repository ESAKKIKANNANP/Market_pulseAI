import pytest
from backend.rag_engine import RAGEngine

def test_rag_engine_structure():
    engine = RAGEngine()
    
    # Even if index is empty, it should return a list (empty or populated)
    results = engine.query_similar_events("RBI monetary policy committee decisions", k=2)
    assert isinstance(results, list)
    
    # If loaded and results exist, verify metadata fields
    if engine.is_loaded and len(results) > 0:
        event = results[0]
        assert "headline" in event
        assert "date" in event
        assert "market_outcome" in event
        assert "similarity_score" in event
        assert "sector" in event
        assert "companies" in event
        assert isinstance(event["similarity_score"], float)
