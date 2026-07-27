"""
database.py
-----------
SQLAlchemy ORM models for MarketPulse AI.

Changes:
- Migrated from deprecated declarative_base() to sqlalchemy.orm.DeclarativeBase
- Added `url` (unique) and `source_country` columns to NewsArticleDB
  for URL-based deduplication and news origin tracking
- init_db() now runs ALTER TABLE migrations for existing DBs so new columns
  are added without dropping data (SQLite-compatible, idempotent)
"""

import logging
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, Text, Float, DateTime, inspect, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from backend.config import settings

logger = logging.getLogger("database")

# ---------------------------------------------------------------------------
# UTC helper — avoids deprecated datetime.utcnow()
# ---------------------------------------------------------------------------

def _utcnow() -> datetime:
    """Returns current UTC time as a naive datetime (SQLite-compatible)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Engine setup
# ---------------------------------------------------------------------------

is_sqlite = settings.DATABASE_URL.startswith("sqlite")
connect_args = {"check_same_thread": False} if is_sqlite else {}

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Modern SQLAlchemy declarative base (replaces deprecated declarative_base())."""
    pass


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class NewsArticleDB(Base):
    """
    Stores ingested news articles from RSS scraping and NewsAPI.
    Deduplication keys: headline (UNIQUE) + url (UNIQUE).
    """
    __tablename__ = "news_articles"

    id               = Column(Integer, primary_key=True, index=True)
    headline         = Column(String(500), unique=True, index=True, nullable=False)
    article          = Column(Text, nullable=True)
    source           = Column(String(200), nullable=True)
    url              = Column(String(1000), unique=True, nullable=True, index=True)
    source_country   = Column(String(10),  nullable=True, default="XX")
    publication_time = Column(DateTime, default=_utcnow, nullable=False)
    companies        = Column(String(500), nullable=True)
    sectors          = Column(String(500), nullable=True)
    created_at       = Column(DateTime, default=_utcnow)


class PredictionDB(Base):
    """Stores ML predictions and explainability outputs."""
    __tablename__ = "predictions"

    id                       = Column(Integer, primary_key=True, index=True)
    headline                 = Column(String(500), nullable=False)
    target_index             = Column(String(50),  nullable=False)
    predicted_direction      = Column(String(20),  nullable=False)
    confidence_score         = Column(Float, nullable=False)
    explanation              = Column(Text, nullable=True)
    retrieved_similar_events = Column(Text, nullable=True)
    affected_sectors         = Column(Text, nullable=True)
    affected_stocks          = Column(Text, nullable=True)
    actual_outcome           = Column(String(20), nullable=True)
    created_at               = Column(DateTime, default=_utcnow)


class PortfolioDB(Base):
    """Stores user portfolio positions."""
    __tablename__ = "portfolio"

    id           = Column(Integer, primary_key=True, index=True)
    stock_symbol = Column(String(50), nullable=False)
    buy_price    = Column(Float, nullable=False)
    quantity     = Column(Integer, nullable=False)
    created_at   = Column(DateTime, default=_utcnow)


# ---------------------------------------------------------------------------
# Schema migration helpers
# ---------------------------------------------------------------------------

# Columns to add if missing: (table_name, column_name, DDL_definition)
_MIGRATIONS = [
    ("news_articles", "url",            "VARCHAR(1000)"),
    ("news_articles", "source_country", "VARCHAR(10) DEFAULT 'XX'"),
]


def _run_migrations() -> None:
    """
    Adds any new columns to existing tables using raw ALTER TABLE statements.
    Idempotent — skips columns that already exist.
    Works with SQLite (which supports ADD COLUMN but not DROP/MODIFY).
    """
    inspector = inspect(engine)
    with engine.connect() as conn:
        for table_name, col_name, col_def in _MIGRATIONS:
            # Only migrate if the table already exists
            if table_name not in inspector.get_table_names():
                continue
            existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
            if col_name not in existing_cols:
                ddl = f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}"
                logger.info(f"Migration: {ddl}")
                conn.execute(text(ddl))
                conn.commit()
            else:
                logger.debug(f"Column '{table_name}.{col_name}' already exists — skipping.")


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def init_db() -> None:
    """
    Creates all tables (CREATE IF NOT EXISTS) and runs column migrations
    for any existing tables that are missing new columns.
    Safe to call multiple times.
    """
    Base.metadata.create_all(bind=engine)
    _run_migrations()


def get_db():
    """FastAPI dependency that yields a DB session and ensures cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
