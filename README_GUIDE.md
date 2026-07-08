# MarketPulse AI - User & Setup Guide 📈

Welcome to **MarketPulse AI**! This guide explains how this application works, how it is structured, and how you can run and use it.

---

## 🏗️ How the Project Works (System Architecture)

MarketPulse AI is a Decision Support System that uses financial news headlines to predict next-day price trends for major stock market indices and individual stocks.

Here is the data flow:
1. **News Ingestion**: News articles are fetched from **NewsAPI** (or generated from high-quality mock templates if offline) based on target financial keywords (e.g., *inflation, interest rates, RBI, Federal Reserve*).
2. **Database Storage**: Raw news articles are ingested and stored in a local **SQLite Database** (`data/marketpulse.db`).
3. **Retrieval-Augmented Generation (RAG)**: When a headline is analyzed, a local **FAISS Vector Index** (`vectorstore/faiss_index`) search retrieves the top 5 historically similar news events and their historical market outcomes.
4. **Sentiment Analysis**: The headline's sentiment is analyzed using **FinBERT** (or a fast lexicon-based fallback).
5. **Machine Learning Predictor**: An **XGBoost Classifier** combines sentiment, prior day stock returns, rolling volatility, and RAG outcomes to classify next-day movements (**UP**, **DOWN**, or **NEUTRAL**).
6. **Explainability Engine**: The system queries a Large Language Model (like **Gemini 2.5 Flash** or **OpenAI**) to generate a human-readable explanation of *why* the model made that prediction.

---

## 🛠️ Step-by-Step Setup and Execution

To run the application locally, follow these steps:

### Step 1: Activate the Virtual Environment
Navigate to the project directory and activate the pre-configured Python virtual environment:
```bash
cd /Users/esakkikannan/stocks
source .venv/bin/activate
```

### Step 2: Configure Environment Variables
Verify or edit `.env` settings:
- `NEWS_API_KEY`: NewsAPI key to fetch live financial news.
- `GEMINI_API_KEY`: Google Gemini API key to generate predictions and summaries.
- `LLM_PROVIDER`: Set to `gemini` to enable AI explanations (or `mock` for rules-based offline fallbacks).

### Step 3: Run the FastAPI Backend
Start the backend server. It handles predictions, database logging, live stock tickers, and similarity searches:
```bash
PYTHONPATH=. .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
- You can access the interactive API docs at [http://localhost:8000/docs](http://localhost:8000/docs).

### Step 4: Run the Streamlit Dashboard
Open a new terminal tab, activate the virtual environment, and start the frontend:
```bash
source .venv/bin/activate
.venv/bin/streamlit run frontend/app.py
```
- The dashboard will open in your browser at [http://localhost:8501](http://localhost:8501).

---

## 📊 How to Use the Dashboard

- **Dashboard Feed**: View today's ingested news headlines. You can check the live price status of companies mentioned in each article and trigger a quick AI impact prediction directly from the news card.
- **Predict Impact**: Type any custom news headline, select a stock, and click **Predict Stock Movement** to run the full RAG-ML pipeline and see predicted direction, probability distribution, and AI rationale.
- **Today's Summary**: Read a daily executive summary of all news articles, with dedicated highlight summaries for key stocks and materials/commodities.
- **Historical Similarities**: View the historical news stories that were most similar to your prediction query and check how the market responded to them in the past.
- **Prediction History**: View and delete past predictions stored in the database.
- **Model Metrics**: Inspect the accuracy, precision, F1-score, and confusion matrix of the trained XGBoost model.
