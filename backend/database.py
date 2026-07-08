import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from backend.config import settings

# Determine database engine
# SQLite needs connect_args={"check_same_thread": False}
is_sqlite = settings.DATABASE_URL.startswith("sqlite")
connect_args = {"check_same_thread": False} if is_sqlite else {}

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class NewsArticleDB(Base):
    """
    SQLAlchemy table schema for ingested news articles.
    """
    __tablename__ = "news_articles"

    id = Column(Integer, primary_key=True, index=True)
    headline = Column(String(500), unique=True, index=True, nullable=False)
    article = Column(Text, nullable=True)
    source = Column(String(100), nullable=True)
    publication_time = Column(DateTime, default=datetime.utcnow, nullable=False)
    companies = Column(String(500), nullable=True)  # Comma-separated or JSON string
    sectors = Column(String(500), nullable=True)    # Comma-separated or JSON string
    created_at = Column(DateTime, default=datetime.utcnow)

class PredictionDB(Base):
    """
    SQLAlchemy table schema for predictions and analysis reports.
    """
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    headline = Column(String(500), nullable=False)
    target_index = Column(String(50), nullable=False)  # NIFTY 50, SENSEX, BANK NIFTY
    predicted_direction = Column(String(20), nullable=False)  # UP, DOWN, NEUTRAL
    confidence_score = Column(Float, nullable=False)
    explanation = Column(Text, nullable=True)
    retrieved_similar_events = Column(Text, nullable=True)  # JSON representation of similar news
    affected_sectors = Column(Text, nullable=True)          # Comma-separated or JSON list
    affected_stocks = Column(Text, nullable=True)           # Comma-separated or JSON list
    actual_outcome = Column(String(20), nullable=True)      # Actual next-day direction if known
    created_at = Column(DateTime, default=datetime.utcnow)

class PortfolioDB(Base):
    """
    SQLAlchemy table schema for tracked portfolio investments.
    """
    __tablename__ = "portfolio"

    id = Column(Integer, primary_key=True, index=True)
    stock_symbol = Column(String(50), nullable=False)
    buy_price = Column(Float, nullable=False)
    quantity = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

def init_db():
    """
    Initializes database tables.
    """
    Base.metadata.create_all(bind=engine)

def get_db():
    """
    FastAPI dependency for database sessions.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
