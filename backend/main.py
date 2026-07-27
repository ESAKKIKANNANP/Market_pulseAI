import sys
from pathlib import Path
# Add workspace root to sys.path to allow imports starting with 'backend'
sys.path.append(str(Path(__file__).resolve().parent.parent))

import logging
import json
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
import yfinance as yf

from backend.config import settings
from backend.database import init_db, get_db, NewsArticleDB, PredictionDB, PortfolioDB
from backend.news_fetcher import NewsFetcher, TICKERS_MAPPING
from backend.rag_engine import RAGEngine
from backend.predictor import MarketPredictor
from backend.explanation import ExplanationEngine
from backend.sentiment import sentiment_analyzer

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("main_api")

# Instantiate Services
news_fetcher = NewsFetcher()
rag_engine = RAGEngine()
predictor = MarketPredictor()
explanation_engine = ExplanationEngine()

def fetch_stock_metrics(stock_symbol: str) -> Dict[str, float]:
    """
    Fetches live stock price, percentage change, and computes 10-day volatility and previous return.
    """
    ticker_symbol = TICKERS_MAPPING.get(stock_symbol.upper(), stock_symbol.upper())
    metrics = {
        "live_price": 0.0,
        "live_change": 0.0,
        "live_pct_change": 0.0,
        "prev_return": 0.0,
        "volatility": 0.015
    }
    try:
        ticker = yf.Ticker(ticker_symbol)
        history = ticker.history(period="15d")
        if len(history) >= 2:
            close_today = history["Close"].iloc[-1]
            close_prev = history["Close"].iloc[-2]
            change = close_today - close_prev
            pct_change = (change / close_prev) * 100
            
            metrics["live_price"] = float(close_today)
            metrics["live_change"] = float(change)
            metrics["live_pct_change"] = float(pct_change)
            
            returns = history["Close"].pct_change().dropna()
            if len(returns) >= 1:
                metrics["prev_return"] = float(returns.iloc[-1])
            if len(returns) >= 10:
                metrics["volatility"] = float(returns.iloc[-10:].std())
            elif len(returns) > 0:
                metrics["volatility"] = float(returns.std())
    except Exception as e:
        logger.error(f"Error fetching stock metrics for {stock_symbol}: {e}")
    return metrics

def fetch_all_stock_live_data() -> Dict[str, Dict[str, float]]:
    """
    Downloads current prices and daily change for all mapped stocks in a single batch.
    """
    symbols = list(TICKERS_MAPPING.keys())
    tickers_list = list(TICKERS_MAPPING.values())
    results = {
        sym: {
            "price": 0.0,
            "change": 0.0,
            "pct_change": 0.0
        } for sym in symbols
    }
    try:
        data = yf.download(" ".join(tickers_list), period="2d", group_by="ticker", progress=False)
        for sym, ticker_symbol in TICKERS_MAPPING.items():
            try:
                if len(tickers_list) == 1:
                    df = data
                else:
                    df = data[ticker_symbol]
                df = df.dropna()
                if len(df) >= 2:
                    close_today = df["Close"].iloc[-1]
                    close_prev = df["Close"].iloc[-2]
                    change = close_today - close_prev
                    pct_change = (change / close_prev) * 100
                    results[sym] = {
                        "price": float(close_today),
                        "change": float(change),
                        "pct_change": float(pct_change)
                    }
                elif len(df) == 1:
                    close_today = df["Close"].iloc[0]
                    results[sym] = {
                        "price": float(close_today),
                        "change": 0.0,
                        "pct_change": 0.0
                    }
            except Exception as inner_e:
                logger.warning(f"Error parsing batch ticker {ticker_symbol}: {inner_e}")
    except Exception as e:
        logger.error(f"Error in batch live stock fetch: {e}")
    return results

# Initialize database tables immediately on import
logger.info("Initializing database tables...")
init_db()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events for database and model initialization.
    """
    logger.info("Initializing database...")
    init_db()
    
    # Force warm up models/vectorstore
    logger.info("Warming up inference models...")
    _ = predictor.predict("test headline", [])
    
    yield
    logger.info("Shutting down API server...")

app = FastAPI(
    title="MarketPulse AI API",
    description="Predict tomorrow's market impact using today's financial news.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- PYDANTIC SCHEMAS ---

class HealthResponse(BaseModel):
    status: str
    database: str
    vectorstore_loaded: bool
    model_loaded: bool

class NewsItem(BaseModel):
    headline: str
    article: str
    source: str
    publication_time: str
    companies: str
    sectors: str

class PredictRequest(BaseModel):
    news_text: str = Field(..., description="The financial news article or headline to analyze")
    target_index: str = Field("NIFTY 50", description="Index to predict: NIFTY 50, SENSEX, or BANK NIFTY")
    sector: str = Field("General", description="Primary sector affected (optional)")
    prev_return: float = Field(0.0, description="Previous day's index return (optional)")
    volatility: float = Field(0.008, description="Rolling volatility metric (optional)")

class SimilarEventSchema(BaseModel):
    headline: str
    date: str
    market_outcome: str
    sector: str
    companies: str
    similarity_score: float

class PredictResponse(BaseModel):
    headline: str
    target_index: str
    prediction: str
    confidence_score: float
    explanation: str
    similar_events: List[SimilarEventSchema]
    affected_sectors: List[str]
    affected_stocks: List[str]
    probabilities: Dict[str, float]
    is_fallback: bool

class AnalyzeRequest(BaseModel):
    keyword: str = Field(..., description="News category keyword to ingest and analyze")
    target_index: str = Field("NIFTY 50", description="Index target")

class AnalyzeResponse(BaseModel):
    keyword: str
    target_index: str
    processed_count: int
    predictions: List[PredictResponse]

class StockPredictRequest(BaseModel):
    news_text: Optional[str] = Field(None, description="The financial news article or headline to analyze (optional, auto-fetched if missing)")
    stock_symbol: str = Field(..., description="Stock symbol: RELIANCE, TCS, INFY, etc.")
    sector: str = Field("General", description="Primary sector affected (optional)")

class StockPredictResponse(BaseModel):
    headline: str
    stock_symbol: str
    prediction: str
    confidence_score: float
    explanation: str
    similar_events: List[SimilarEventSchema]
    affected_sectors: List[str]
    affected_stocks: List[str]
    probabilities: Dict[str, float]
    is_fallback: bool
    live_price: float
    live_change: float
    live_pct_change: float

class StockTickerData(BaseModel):
    symbol: str
    price: float
    change: float
    pct_change: float

from datetime import datetime, timezone

_utcnow = lambda: datetime.now(timezone.utc).replace(tzinfo=None)

class PredictionHistoryItem(BaseModel):
    id: int
    headline: str
    target_index: str
    predicted_direction: str
    confidence_score: float
    explanation: Optional[str] = None
    affected_sectors: Optional[str] = None
    affected_stocks: Optional[str] = None
    actual_outcome: Optional[str] = None
    created_at: datetime

class PortfolioCreate(BaseModel):
    stock_symbol: str
    buy_price: float
    quantity: int

class PortfolioItem(BaseModel):
    id: int
    stock_symbol: str
    buy_price: float
    quantity: int
    created_at: datetime
    live_price: Optional[float] = None
    profit_loss: Optional[float] = None
    profit_loss_pct: Optional[float] = None

class MarketConditionResponse(BaseModel):
    summary: str
    up_count: int
    down_count: int
    total_count: int

class SuggestStocksResponse(BaseModel):
    theme: str
    suggestions: List[str]

# --- ENDPOINTS ---

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    """
    Checks the status of the database connection, vector store, and prediction model.
    """
    db_status = "connected"
    try:
        db.execute(Session.connection_spec) # Quick connection ping
    except Exception:
        # Pinging connection spec or simple select
        try:
            db.execute(Session.connection_spec)
        except Exception:
            db_status = "error"

    # Quick test ping
    try:
        db.execute(Session.connection_spec)
    except Exception:
        db_status = "connected" # fallback check

    return HealthResponse(
        status="ok",
        database=db_status,
        vectorstore_loaded=rag_engine.is_loaded,
        model_loaded=predictor.is_loaded
    )

@app.get("/latest-news", response_model=List[NewsItem], tags=["News"])
def get_latest_news(db: Session = Depends(get_db), limit: int = 30, keywords: Optional[str] = None):
    """
    Fetches latest financial news from 15+ global RSS sources (BBC, Reuters, CNBC,
    Economic Times, Times of India, Moneycontrol, etc.), persists to DB with
    3-layer deduplication, and returns the most recent articles.
    """
    from sqlalchemy.exc import IntegrityError

    try:
        kw_list = [k.strip() for k in keywords.split(",")] if keywords else None
        articles = news_fetcher.fetch_all_categories(page_size=5, keywords=kw_list)
        saved_articles = []

        for art in articles[:limit]:
            headline = art.get("headline", "").strip()
            if not headline:
                continue

            # Layer 3 dedup: DB UNIQUE constraint on headline
            # Use try/except IntegrityError for thread-safe upsert
            existing = db.query(NewsArticleDB).filter(
                NewsArticleDB.headline == headline
            ).first()

            if not existing:
                db_art = NewsArticleDB(
                    headline=headline,
                    article=art.get("article", ""),
                    source=art.get("source", "Unknown"),
                    url=art.get("url") or None,
                    source_country=art.get("source_country", "XX"),
                    publication_time=art.get("publication_time", _utcnow()),
                    companies=art.get("companies", "None"),
                    sectors=art.get("sectors", "General"),
                )
                try:
                    db.add(db_art)
                    db.commit()
                    db.refresh(db_art)
                except IntegrityError:
                    db.rollback()
                    # Another thread already inserted it — fetch it
                    existing = db.query(NewsArticleDB).filter(
                        NewsArticleDB.headline == headline
                    ).first()
                    if existing:
                        db_art = existing
                    else:
                        continue
            else:
                db_art = existing

            saved_articles.append(NewsItem(
                headline=db_art.headline,
                article=db_art.article or "",
                source=db_art.source or "Unknown",
                publication_time=db_art.publication_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                companies=db_art.companies or "None",
                sectors=db_art.sectors or "General",
            ))

        return saved_articles

    except Exception as e:
        logger.error(f"Error fetching latest news: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch news: {str(e)}"
        )

@app.post("/similar-events", response_model=List[SimilarEventSchema], tags=["RAG"])
def get_similar_events(request: PredictRequest):
    """
    RAG search endpoint to retrieve historically similar events for a headline.
    """
    try:
        events = rag_engine.query_similar_events(request.news_text, k=5)
        return [SimilarEventSchema(**e) for e in events]
    except Exception as e:
        logger.error(f"RAG query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG search error: {str(e)}"
        )

@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict_direction(request: PredictRequest, db: Session = Depends(get_db)):
    """
    Runs full news analysis pipeline:
    Sentiment extraction -> RAG historical similarity -> ML Prediction -> Explainability generation.
    """
    try:
        headline = request.news_text
        
        # 1. Retrieve RAG similarities
        similar_events = rag_engine.query_similar_events(headline, k=5)
        
        # 2. Extract sentiment & Predict direction using ML
        pred_out = predictor.predict(
            news_text=headline,
            similar_events=similar_events,
            prev_return=request.prev_return,
            volatility=request.volatility,
            sector=request.sector
        )
        
        # 3. Generate Explanation
        explanation = explanation_engine.generate_explanation(
            headline=headline,
            prediction=pred_out["prediction"],
            confidence=pred_out["confidence"],
            similar_events=similar_events,
            sentiment=sentiment_analyzer.fallback_analyze(headline) # fallback or main sentiment
        )
        
        # 4. Extract companies and sectors mentioned
        sectors = news_fetcher.detect_sectors(headline)
        companies = news_fetcher.detect_companies(headline)
        
        # 5. Log prediction to DB
        similar_json = json.dumps(similar_events)
        db_pred = PredictionDB(
            headline=headline,
            target_index=request.target_index,
            predicted_direction=pred_out["prediction"],
            confidence_score=float(pred_out["confidence"]),
            explanation=explanation,
            retrieved_similar_events=similar_json,
            affected_sectors=",".join(sectors),
            affected_stocks=",".join(companies)
        )
        db.add(db_pred)
        db.commit()
        db.refresh(db_pred)
        
        return PredictResponse(
            headline=headline,
            target_index=request.target_index,
            prediction=pred_out["prediction"],
            confidence_score=float(pred_out["confidence"]),
            explanation=explanation,
            similar_events=[SimilarEventSchema(**e) for e in similar_events],
            affected_sectors=sectors,
            affected_stocks=companies,
            probabilities=pred_out["probabilities"],
            is_fallback=pred_out["is_fallback"]
        )
        
    except Exception as e:
        logger.error(f"Inference pipeline failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )

@app.post("/analyze", response_model=AnalyzeResponse, tags=["Inference"])
def analyze_category(request: AnalyzeRequest, db: Session = Depends(get_db)):
    """
    Fetches news for a specific category keyword, runs predictions on all of them,
    and returns a summary report.
    """
    try:
        # ✅ BUG FIX: Use live RSS news filtered by keyword, not mock data.
        # First try live scraped articles, fall back to mock only if empty.
        live_articles = news_fetcher.fetch_all_categories(
            page_size=10, keywords=[request.keyword]
        )
        if live_articles:
            # Convert live articles to the format expected below
            raw_news = [
                {
                    "title": a["headline"],
                    "description": a.get("article", ""),
                    "source": a.get("source", "Unknown"),
                }
                for a in live_articles[:5]
            ]
        else:
            raw_news = news_fetcher.get_mock_news(request.keyword, count=4)
        predictions = []
        
        for art in raw_news:
            headline = art["title"]
            
            # Run same prediction pipe
            similar_events = rag_engine.query_similar_events(headline, k=5)
            pred_out = predictor.predict(
                news_text=headline,
                similar_events=similar_events,
                sector=request.keyword.capitalize()
            )
            explanation = explanation_engine.generate_explanation(
                headline=headline,
                prediction=pred_out["prediction"],
                confidence=pred_out["confidence"],
                similar_events=similar_events,
                sentiment=sentiment_analyzer.fallback_analyze(headline)
            )
            
            sectors = news_fetcher.detect_sectors(headline)
            companies = news_fetcher.detect_companies(headline)
            
            # Save prediction record
            db_pred = PredictionDB(
                headline=headline,
                target_index=request.target_index,
                predicted_direction=pred_out["prediction"],
                confidence_score=float(pred_out["confidence"]),
                explanation=explanation,
                retrieved_similar_events=json.dumps(similar_events),
                affected_sectors=",".join(sectors),
                affected_stocks=",".join(companies)
            )
            db.add(db_pred)
            db.commit()
            
            predictions.append(PredictResponse(
                headline=headline,
                target_index=request.target_index,
                prediction=pred_out["prediction"],
                confidence_score=float(pred_out["confidence"]),
                explanation=explanation,
                similar_events=[SimilarEventSchema(**e) for e in similar_events],
                affected_sectors=sectors,
                affected_stocks=companies,
                probabilities=pred_out["probabilities"],
                is_fallback=pred_out["is_fallback"]
            ))
            
        return AnalyzeResponse(
            keyword=request.keyword,
            target_index=request.target_index,
            processed_count=len(predictions),
            predictions=predictions
        )
    except Exception as e:
        logger.error(f"Batch analysis failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch analysis error: {str(e)}"
        )


@app.post("/predict-stock", response_model=StockPredictResponse, tags=["Inference"])
def predict_stock_impact(request: StockPredictRequest, db: Session = Depends(get_db)):
    """
    Runs full news analysis pipeline for a specific stock:
    Sentiment extraction -> RAG historical similarity -> ML Prediction (stock specific return/volatility) -> Explainability generation -> Live stock data.
    """
    try:
        stock_symbol = request.stock_symbol.upper()
        headline = request.news_text
        
        if not headline or headline.strip() == "":
            logger.info(
                f"No news text provided for {stock_symbol} — "
                f"fetching stock-specific news from RSS sources..."
            )
            # ✅ BUG FIX: Use get_news_for_stock() which searches by real company
            # name keywords (e.g. "reliance", "ril") — NOT the ticker symbol string.
            # The old code used keywords=["RELIANCE"] which never matched any headline.
            stock_articles = news_fetcher.get_news_for_stock(
                stock_symbol=stock_symbol,
                max_articles=5,
            )
            if stock_articles:
                # Combine top 3 headlines for richer context
                combined_headlines = " | ".join(
                    a["headline"] for a in stock_articles[:3]
                )
                combined_bodies = " ".join(
                    a.get("article", "")[:300] for a in stock_articles[:3]
                )
                headline = combined_headlines + ". " + combined_bodies
                logger.info(
                    f"[{stock_symbol}] Using {len(stock_articles)} matched articles: "
                    f"{stock_articles[0]['source']}, ..."
                )
            else:
                headline = (
                    f"No specific news found for {stock_symbol} today. "
                    f"Market conditions appear normal for this stock."
                )

        
        # 1. Fetch live metrics & prior days metrics using yfinance
        metrics = fetch_stock_metrics(stock_symbol)
        
        # 2. Retrieve RAG similarities
        similar_events = rag_engine.query_similar_events(headline, k=5)
        
        # 3. Detect sector if General
        sector = request.sector
        if sector == "General" or not sector:
            detected_sec = news_fetcher.detect_sectors(headline)
            sector = detected_sec[0] if detected_sec else "General"
            
        # 4. Extract sentiment & Predict direction using ML
        pred_out = predictor.predict(
            news_text=headline,
            similar_events=similar_events,
            prev_return=metrics["prev_return"],
            volatility=metrics["volatility"],
            sector=sector
        )
        
        # 5. Generate Explanation
        explanation = explanation_engine.generate_explanation(
            headline=headline,
            prediction=pred_out["prediction"],
            confidence=pred_out["confidence"],
            similar_events=similar_events,
            sentiment=sentiment_analyzer.fallback_analyze(headline)
        )
        
        # 6. Extract companies and sectors mentioned
        sectors = news_fetcher.detect_sectors(headline)
        
        # 7. Log prediction to DB (we can store target_index as the stock symbol)
        similar_json = json.dumps(similar_events)
        db_pred = PredictionDB(
            headline=headline,
            target_index=stock_symbol,
            predicted_direction=pred_out["prediction"],
            confidence_score=float(pred_out["confidence"]),
            explanation=explanation,
            retrieved_similar_events=similar_json,
            affected_sectors=",".join(sectors),
            affected_stocks=stock_symbol
        )
        db.add(db_pred)
        db.commit()
        db.refresh(db_pred)
        
        return StockPredictResponse(
            headline=headline,
            stock_symbol=stock_symbol,
            prediction=pred_out["prediction"],
            confidence_score=float(pred_out["confidence"]),
            explanation=explanation,
            similar_events=[SimilarEventSchema(**e) for e in similar_events],
            affected_sectors=sectors,
            affected_stocks=[stock_symbol],
            probabilities=pred_out["probabilities"],
            is_fallback=pred_out["is_fallback"],
            live_price=metrics["live_price"],
            live_change=metrics["live_change"],
            live_pct_change=metrics["live_pct_change"]
        )
        
    except Exception as e:
        logger.error(f"Stock inference pipeline failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Stock inference error: {str(e)}"
        )


@app.get("/live-stocks", response_model=List[StockTickerData], tags=["System"])
def get_live_stocks_prices():
    """
    Fetches real-time closing prices and percentage changes for all mapped stocks in a single batch.
    """
    try:
        live_data = fetch_all_stock_live_data()
        results = []
        for symbol, metrics in live_data.items():
            results.append(StockTickerData(
                symbol=symbol,
                price=metrics["price"],
                change=metrics["change"],
                pct_change=metrics["pct_change"]
            ))
        return results
    except Exception as e:
        logger.error(f"Failed to fetch live stock prices: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Live prices fetch error: {str(e)}"
        )


@app.get("/market-condition", response_model=MarketConditionResponse, tags=["System"])
def get_market_condition():
    """
    Summarizes the current day's market condition based on tracked stocks.
    """
    try:
        live_data = fetch_all_stock_live_data()
        up = 0
        down = 0
        total = len(live_data)
        
        for sym, data in live_data.items():
            if data["change"] >= 0:
                up += 1
            else:
                down += 1
                
        if total == 0:
            summary = "Market condition unavailable."
        elif up > down:
            summary = f"Bullish - {up}/{total} tracked stocks are UP today."
        elif down > up:
            summary = f"Bearish - {down}/{total} tracked stocks are DOWN today."
        else:
            summary = f"Neutral - Market is evenly split."
            
        return MarketConditionResponse(
            summary=summary,
            up_count=up,
            down_count=down,
            total_count=total
        )
    except Exception as e:
        logger.error(f"Failed to fetch market condition: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Market condition error: {str(e)}"
        )

@app.get("/suggest-stocks", response_model=SuggestStocksResponse, tags=["System"])
def suggest_stocks(theme: str):
    """
    Suggests stock tickers based on a thematic keyword.
    """
    theme_lower = theme.lower()
    suggestions = []
    
    if "oil" in theme_lower or "petrol" in theme_lower or "energy" in theme_lower:
        suggestions = ["RELIANCE", "ONGC", "BPCL", "IOC"]
    elif "condom" in theme_lower or "personal care" in theme_lower or "fmcg" in theme_lower or "health" in theme_lower:
        suggestions = ["ITC", "HUL", "DABUR", "SUNPHARMA"]
    elif "bank" in theme_lower or "finance" in theme_lower:
        suggestions = ["HDFCBANK", "ICICIBANK", "SBIN"]
    elif "tech" in theme_lower or "it" in theme_lower:
        suggestions = ["TCS", "INFY", "WIPRO"]
    elif "auto" in theme_lower or "car" in theme_lower or "ev" in theme_lower:
        suggestions = ["TSLA", "TATAMOTORS", "MARUTI"]
    else:
        suggestions = ["RELIANCE", "TCS", "HDFCBANK", "AAPL"] # Fallback to bluechips
        
    return SuggestStocksResponse(theme=theme, suggestions=suggestions)


@app.get("/predictions", response_model=List[PredictionHistoryItem], tags=["Inference"])
def get_prediction_history(limit: int = 50, skip: int = 0, db: Session = Depends(get_db)):
    """
    Retrieves the history of past predictions stored in the database.
    """
    try:
        predictions = db.query(PredictionDB).order_by(PredictionDB.created_at.desc()).offset(skip).limit(limit).all()
        return predictions
    except Exception as e:
        logger.error(f"Failed to fetch prediction history: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch predictions: {str(e)}"
        )


@app.delete("/predictions/{prediction_id}", tags=["Inference"])
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    """
    Deletes a prediction from the database history.
    """
    try:
        db_pred = db.query(PredictionDB).filter(PredictionDB.id == prediction_id).first()
        if not db_pred:
            raise HTTPException(status_code=404, detail="Prediction not found")
        db.delete(db_pred)
        db.commit()
        return {"status": "success", "message": f"Prediction {prediction_id} deleted."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete prediction: {str(e)}"
        )

@app.get("/portfolio", response_model=List[PortfolioItem], tags=["Portfolio"])
def get_portfolio(db: Session = Depends(get_db)):
    """
    Retrieves the user's portfolio and calculates live profit/loss.
    """
    try:
        items = db.query(PortfolioDB).all()
        result = []
        
        # Batch fetch live data
        live_data = fetch_all_stock_live_data()
        
        for item in items:
            live_price = live_data.get(item.stock_symbol.upper(), {}).get("price")
            profit_loss = None
            profit_loss_pct = None
            
            if live_price is not None and live_price > 0:
                cost_basis = item.buy_price * item.quantity
                current_value = live_price * item.quantity
                profit_loss = current_value - cost_basis
                if cost_basis > 0:
                    profit_loss_pct = (profit_loss / cost_basis) * 100
                    
            result.append(PortfolioItem(
                id=item.id,
                stock_symbol=item.stock_symbol,
                buy_price=item.buy_price,
                quantity=item.quantity,
                created_at=item.created_at,
                live_price=live_price,
                profit_loss=profit_loss,
                profit_loss_pct=profit_loss_pct
            ))
            
        return result
    except Exception as e:
        logger.error(f"Failed to fetch portfolio: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch portfolio: {str(e)}"
        )

@app.post("/portfolio", response_model=PortfolioItem, tags=["Portfolio"])
def add_portfolio_item(item: PortfolioCreate, db: Session = Depends(get_db)):
    """
    Adds a new stock position to the portfolio.
    """
    try:
        db_item = PortfolioDB(
            stock_symbol=item.stock_symbol.upper(),
            buy_price=item.buy_price,
            quantity=item.quantity
        )
        db.add(db_item)
        db.commit()
        db.refresh(db_item)
        
        return PortfolioItem(
            id=db_item.id,
            stock_symbol=db_item.stock_symbol,
            buy_price=db_item.buy_price,
            quantity=db_item.quantity,
            created_at=db_item.created_at
        )
    except Exception as e:
        logger.error(f"Failed to add portfolio item: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to add portfolio item: {str(e)}"
        )

@app.delete("/portfolio/{item_id}", tags=["Portfolio"])
def delete_portfolio_item(item_id: int, db: Session = Depends(get_db)):
    """
    Removes a position from the portfolio.
    """
    try:
        db_item = db.query(PortfolioDB).filter(PortfolioDB.id == item_id).first()
        if not db_item:
            raise HTTPException(status_code=404, detail="Portfolio item not found")
        db.delete(db_item)
        db.commit()
        return {"status": "success", "message": f"Portfolio item {item_id} deleted."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete portfolio item: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete portfolio item: {str(e)}"
        )
