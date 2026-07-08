import os
import shutil
import numpy as np
import pytest
from backend.vector_storage import VectorStoreManager, FallbackEmbedder

def test_fallback_embedder():
    embedder = FallbackEmbedder(dimension=128)
    texts = ["hello", "world"]
    vectors = embedder.encode(texts)
    
    assert vectors.shape == (2, 128)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0) # Check normalized

def test_vector_store_indexing(tmp_path):
    # Use temporary path for saving
    index_test_path = str(tmp_path / "test_index")
    manager = VectorStoreManager(index_path=index_test_path)
    
    docs = [
        {"headline": "US inflation rate surges higher", "article": "details...", "date": "2026-01-01", "market_outcome": "DOWN", "sector": "Macroeconomy", "companies": "None"},
        {"headline": "RBI cuts repo rate by 50 basis points", "article": "details...", "date": "2026-01-02", "market_outcome": "UP", "sector": "Financials", "companies": "HDFCBANK"}
    ]
    
    manager.add_documents(docs)
    assert len(manager.documents) == 2
    
    # Save & Verify files created
    manager.save()
    assert os.path.exists(f"{index_test_path}.index")
    assert os.path.exists(f"{index_test_path}.pkl")
    
    # Load into a fresh manager
    new_manager = VectorStoreManager(index_path=index_test_path)
    loaded = new_manager.load()
    assert loaded is True
    assert len(new_manager.documents) == 2
    assert new_manager.index is not None

def test_vector_store_search(tmp_path):
    index_test_path = str(tmp_path / "test_index")
    manager = VectorStoreManager(index_path=index_test_path)
    
    docs = [
        {"headline": "Crude oil spikes on supply cuts", "article": "", "date": "2026-01-01", "market_outcome": "DOWN", "sector": "Energy", "companies": "RELIANCE"},
        {"headline": "TCS earnings surge past expectations", "article": "", "date": "2026-01-02", "market_outcome": "UP", "sector": "Technology", "companies": "TCS"}
    ]
    manager.add_documents(docs)
    
    # Search for technology related
    results = manager.search_similar("TCS earnings result Q4", k=1)
    assert len(results) == 1
    doc, score = results[0]
    assert doc["headline"] == "TCS earnings surge past expectations"
    assert score >= 0.0 and score <= 1.0
