# MarketPulse AI 📈
> Predict tomorrow's market impact using today's financial news.

MarketPulse AI is a complete, production-ready decision support application that utilizes Retrieval-Augmented Generation (RAG) and Machine Learning (Gradient Boosting) to estimate whether major stock market indices (such as NIFTY 50, SENSEX, or BANK NIFTY) will move **UP**, **DOWN**, or remain **NEUTRAL** on the next trading day, based on incoming financial headlines and historical precedents.

---

## 🏗️ System Architecture

The following diagram illustrates the flow of data from ingestion through embeddings, RAG similarity search, sentiment analysis, ML classification, explanation generation, and final UI rendering.

```mermaid
flowchart TD
    A[NewsAPI / Mock News Ingestion] -->|Raw Articles| B[main_api: FastAPI Backend]
    B -->|Ingests News| C[(SQLite Database)]
    
    subgraph RAG & Embedding
        D[(data: Historical News CSV)] -->|Rebuild Store| E[scripts: rebuild_vectorstore.py]
        E -->|all-MiniLM-L6-v2| F[(vectorstore: FAISS Index)]
        F <-->|Retrieves top 5 similar events| G[rag_engine.py]
    end
    
    subgraph Sentiment Analysis
        H[sentiment.py] -->|FinBERT / Lexicon fallback| I[Sentiment Scores: Pos, Neg, Neu]
    end
    
    subgraph Machine Learning Predictor
        J[scripts: train_model.py] -->|Fits| K[XGBoost / Scikit-Learn GBM]
        G & I -->|Feature Engineering| L[predictor.py]
        K -->|Runs Inference| L
    end
    
    subgraph Explainability & UI
        L -->|Predicted Class & Confidence| M[explanation.py]
        N[LLM Provider: OpenAI/Gemini/Claude/Mock] -->|Generates summary| M
        M -->|JSON payload| B
        B -->|REST APIs| O[frontend: Streamlit Dashboard]
    end
```

---

## 🚀 Key Features

1. **News Ingestion**: Ingests financial news targeting topics such as *economy, inflation, RBI, Fed, earnings, crude oil, geopolitics, and tariffs* with HTTP retry logic and metadata extraction (companies & sectors).
2. **Historical Data Sync**: Downloads index prices from `yfinance` and automatically compiles UP/DOWN/NEUTRAL direction labels.
3. **RAG Vector Search**: Indexes historical news using `sentence-transformers` and retrieves similar events from local `FAISS` collections.
4. **Resilient Sentiment**: Uses `FinBERT` with a lightweight financial lexicon-based fallback for rapid CPU startup.
5. **XGBoost Classifier**: Predicts next-day market movements based on text sentiment, prior day returns, index volatility, and historically retrieved RAG outcomes.
6. **Explainability Engine**: Connects to OpenAI, Anthropic, Gemini, or local Llama models to explain predictions, falling back to a structured summary.
7. **FastAPI & Streamlit**: Production-grade REST backend paired with a glassmorphic dashboard featuring real-time index tickers, confidence gauges, and matrices.
8. **Dockerized**: Bundled for instant orchestration using multi-stage Dockerfiles and Docker Compose.

---

## 🛠️ Installation & Local Setup

### Prerequisites
- Python 3.12+ (Python 3.10+ is also supported)
- Git (optional)

### Setup Steps

1. **Clone or navigate to the workspace**:
   ```bash
   cd /Users/esakkikannan/stocks
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip3 install -r requirements.txt
   ```

4. **Set up configurations**:
   Copy the example environment file and configure variables:
   ```bash
   cp .env.example .env
   ```
   *Note: If no API keys are provided, the application runs on mock APIs and rule-based fallbacks, making it 100% functional out-of-the-box.*

---

## 📊 Training Pipeline

To initialize the database, embed the historical data, and fit the machine learning models, run the following commands sequentially:

1. **Generate the Historical Dataset**:
   Downloads daily prices for NIFTY 50, SENSEX, and BANK NIFTY, and aligns them with outcome-targeted news.
   ```bash
   PYTHONPATH=. python3 scripts/create_historical_dataset.py
   ```

2. **Rebuild the FAISS Vector Index**:
   Embeds the generated news stories and builds the RAG retrieval index.
   ```bash
   PYTHONPATH=. python3 scripts/rebuild_vectorstore.py
   ```

3. **Train the Classifier Model**:
   Extracts features and fits the classification model (XGBoost or Scikit-Learn Gradient Boosting fallback if OpenMP is missing).
   ```bash
   PYTHONPATH=. python3 scripts/train_model.py
   ```

---

## 🖥️ Running the Application

### Option A: Local Run
1. **Start the FastAPI backend**:
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```
2. **Start the Streamlit dashboard** (in a separate terminal):
   ```bash
   streamlit run frontend/app.py
   ```
   Open [http://localhost:8501](http://localhost:8501) in your browser.

### Option B: Docker Compose (Recommended)
Orchestrates the backend and frontend services inside isolated containers:
```bash
docker-compose up --build
```
- Backend API Docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Frontend Dashboard: [http://localhost:8501](http://localhost:8501)

---

## 🧪 Running Tests
Verify system integrity and code coverage using pytest:
```bash
PYTHONPATH=. pytest tests/ --cov=backend
```

---

## ☁️ Deployment Instructions

### 1. Render
- **Backend Service**: Create a Web Service pointing to `Dockerfile`, select build target `backend`, set environment variable `USE_FINBERT=false` to avoid memory exhaustion, and configure variables.
- **Frontend Service**: Create a Web Service pointing to `Dockerfile`, select build target `frontend`, and define `BACKEND_URL` pointing to your backend service.

### 2. Railway
- Link your GitHub repository.
- Define custom Dockerfile build targets for backend (`backend`) and frontend (`frontend`) services respectively.
- Add environment variables under the Variables tab.

### 3. AWS EC2 (Docker-based)
1. Launch an EC2 instance (Ubuntu Server t3.medium recommended for loading embeddings).
2. Install Docker & Docker Compose.
3. Clone code, create `.env`, and run:
   ```bash
   docker-compose up -d --build
   ```

---

## 🔮 Future Enhancements
- **Stock-Level Predictions**: Fine-tune custom classifiers for individual equities (e.g., RELIANCE, TCS, HDFCBANK) using company-specific sentiment alerts.
- **Intraday Forecasting**: Integrate real-time WebSockets to predict 15-minute or hourly movements.
- **Options Signals**: Use implied volatility (VIX) and options open interest (OI) ratios as features.
- **Agentic Workflows**: Equip LangChain agents to research company balance sheets dynamically to supplement news predictions.


1.start backend
# 1. Navigate to the project root
cd /Users/esakkikannan/stocks

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Set the PYTHONPATH environment variable
export PYTHONPATH=.

# 4. Start the FastAPI server
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload


2.start frontend
# 1. Navigate to the project root
cd /Users/esakkikannan/stocks

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Set the PYTHONPATH environment variable
export PYTHONPATH=.

# 4. Start the Streamlit dashboard
streamlit run frontend/app.py
# Market_pulseAI
