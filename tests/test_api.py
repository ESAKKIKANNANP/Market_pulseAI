import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "database" in data
    assert "vectorstore_loaded" in data
    assert "model_loaded" in data

def test_latest_news_endpoint():
    response = client.get("/latest-news?limit=2")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if len(data) > 0:
        assert "headline" in data[0]
        assert "article" in data[0]
        assert "source" in data[0]

def test_similar_events_endpoint():
    payload = {
        "news_text": "Crude oil spikes amid Middle East tensions.",
        "target_index": "NIFTY 50",
        "sector": "Energy",
        "prev_return": -0.003,
        "volatility": 0.009
    }
    response = client.post("/similar-events", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if len(data) > 0:
        assert "headline" in data[0]
        assert "market_outcome" in data[0]
        assert "similarity_score" in data[0]

def test_predict_endpoint():
    payload = {
        "news_text": "RBI interest rates cut by 25 basis points.",
        "target_index": "NIFTY 50",
        "sector": "Financials",
        "prev_return": 0.001,
        "volatility": 0.008
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "confidence_score" in data
    assert "explanation" in data
    assert "similar_events" in data
    assert "affected_sectors" in data
    assert "affected_stocks" in data
    assert data["prediction"] in ["UP", "DOWN", "NEUTRAL"]
    assert "UP" in data["probabilities"]

def test_analyze_endpoint():
    payload = {
        "keyword": "earnings",
        "target_index": "NIFTY 50"
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["keyword"] == "earnings"
    assert data["target_index"] == "NIFTY 50"
    assert data["processed_count"] > 0
    assert isinstance(data["predictions"], list)
    assert "prediction" in data["predictions"][0]

def test_predict_stock_endpoint():
    payload = {
        "news_text": "TCS reports blockbuster earnings and profit surge.",
        "stock_symbol": "TCS",
        "sector": "Technology"
    }
    response = client.post("/predict-stock", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "confidence_score" in data
    assert "explanation" in data
    assert "similar_events" in data
    assert "affected_sectors" in data
    assert "affected_stocks" in data
    assert data["prediction"] in ["UP", "DOWN", "NEUTRAL"]
    assert "UP" in data["probabilities"]
    assert "live_price" in data
    assert "live_change" in data
    assert "live_pct_change" in data

def test_live_stocks_endpoint():
    response = client.get("/live-stocks")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if len(data) > 0:
        assert "symbol" in data[0]
        assert "price" in data[0]
        assert "change" in data[0]
        assert "pct_change" in data[0]


def test_prediction_history_endpoints():
    # 1. Fetch current predictions
    response = client.get("/predictions")
    assert response.status_code == 200
    initial_data = response.json()
    assert isinstance(initial_data, list)

    # 2. Add a prediction to history by calling predict endpoint
    payload = {
        "news_text": "TCS block deal completed successfully by foreign institutional investors.",
        "target_index": "NIFTY 50",
        "sector": "Technology",
        "prev_return": 0.005,
        "volatility": 0.012
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    pred_data = response.json()

    # 3. Retrieve history again, verify it lists the new prediction at the top
    response = client.get("/predictions?limit=5")
    assert response.status_code == 200
    updated_data = response.json()
    assert len(updated_data) > 0
    latest_pred = updated_data[0]
    assert latest_pred["headline"] == payload["news_text"]
    assert latest_pred["target_index"] == payload["target_index"]
    assert latest_pred["predicted_direction"] in ["UP", "DOWN", "NEUTRAL"]
    assert "confidence_score" in latest_pred
    assert "explanation" in latest_pred

    # 4. Delete the prediction
    pred_id = latest_pred["id"]
    response = client.delete(f"/predictions/{pred_id}")
    assert response.status_code == 200
    del_res = response.json()
    assert del_res["status"] == "success"

    # 5. Verify it was deleted
    response = client.get("/predictions")
    assert response.status_code == 200
    post_delete_data = response.json()
    ids = [item["id"] for item in post_delete_data]
    assert pred_id not in ids

