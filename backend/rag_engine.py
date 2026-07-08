import logging
from typing import List, Dict, Any
from backend.vector_storage import VectorStoreManager

logger = logging.getLogger("rag_engine")

class RAGEngine:
    def __init__(self):
        self.vector_manager = VectorStoreManager()
        self.is_loaded = self.vector_manager.load()
        if not self.is_loaded:
            logger.warning("RAGEngine initialized but vector store files are missing. Please build the index first.")

    def query_similar_events(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves top k historically similar news events for a query.
        """
        # Ensure we try to reload the vector database if it wasn't loaded
        if not self.is_loaded:
            self.is_loaded = self.vector_manager.load()

        if not self.is_loaded:
            logger.error("RAGEngine: Search failed because vector store is not loaded.")
            return []

        logger.info(f"Querying similar events for: '{query}'")
        search_results = self.vector_manager.search_similar(query, k=k)
        
        retrieved = []
        for doc, score in search_results:
            retrieved.append({
                "headline": doc.get("headline", ""),
                "article": doc.get("article", ""),
                "date": doc.get("date", ""),
                "market_outcome": doc.get("market_outcome", "NEUTRAL"),
                "sector": doc.get("sector", "General"),
                "companies": doc.get("companies", "None"),
                "similarity_score": round(score * 100, 2)  # Convert similarity to 0-100%
            })
            
        return retrieved
