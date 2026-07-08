import os
import pandas as pd
import logging
from backend.config import settings
from backend.vector_storage import VectorStoreManager

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("rebuild_vectorstore")

def rebuild():
    """
    Rebuilds the vector store by reading the historical news CSV,
    generating embeddings, and storing them in FAISS.
    """
    csv_path = os.path.join(settings.DATA_DIR, "historical_news_dataset.csv")
    
    if not os.path.exists(csv_path):
        logger.error(f"Historical news CSV not found at {csv_path}. Please run create_historical_dataset.py first.")
        return

    logger.info(f"Reading historical news dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Fill empty values
    df["article"] = df["article"].fillna("")
    df["sector"] = df["sector"].fillna("General")
    df["companies"] = df["companies"].fillna("None")
    
    docs = []
    for _, row in df.iterrows():
        docs.append({
            "headline": str(row["headline"]),
            "article": str(row["article"]),
            "date": str(row["date"]),
            "market_outcome": str(row["market_outcome"]),
            "sector": str(row["sector"]),
            "companies": str(row["companies"])
        })
        
    logger.info(f"Parsed {len(docs)} documents for vector database indexing.")
    
    # Initialize and build index
    manager = VectorStoreManager()
    manager.add_documents(docs)
    manager.save()
    logger.info("Vector store rebuilt successfully!")

if __name__ == "__main__":
    rebuild()
