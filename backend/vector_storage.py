import os
import pickle
import numpy as np
import logging
from typing import List, Dict, Any, Tuple
from backend.config import settings

logger = logging.getLogger("vector_storage")

class FallbackEmbedder:
    """
    A deterministic fallback embedder that runs offline without any downloads.
    It hashes words in the input text and projects them into a 384-dimensional normalized vector.
    """
    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def encode(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for text in texts:
            # Simple deterministic random projection based on text hash
            state = hash(text) & 0xffffffff
            np.random.seed(state)
            vec = np.random.normal(0, 1, self.dimension)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        return np.array(embeddings, dtype=np.float32)

class VectorStoreManager:
    def __init__(self, index_path: str = None):
        self.index_path = index_path or settings.FAISS_INDEX_PATH
        self.dimension = 384  # Dimension of all-MiniLM-L6-v2
        self.model = None
        self.index = None
        self.documents: List[Dict[str, Any]] = []
        
        self._init_embedding_model()

    def _init_embedding_model(self) -> None:
        """
        Loads the SentenceTransformer model or falls back to FallbackEmbedder.
        """
        try:
            if not settings.USE_FINBERT:
                raise RuntimeError("Low memory mode enabled (USE_FINBERT=false). Skipping sentence-transformers.")
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("SentenceTransformer loaded successfully.")
        except Exception as e:
            logger.warning(
                f"Failed to load sentence-transformers: {e}. "
                "Falling back to local deterministic FallbackEmbedder."
            )
            self.model = FallbackEmbedder(dimension=self.dimension)

    def _get_faiss_module(self):
        """Imports FAISS and raises error if not found."""
        try:
            import faiss
            return faiss
        except ImportError:
            logger.error("FAISS is not installed. Please install faiss-cpu or faiss-gpu.")
            raise

    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generates embeddings for a list of texts."""
        embeddings = self.model.encode(texts)
        return np.array(embeddings, dtype=np.float32)

    def add_documents(self, docs: List[Dict[str, Any]]) -> None:
        """
        Generates embeddings for the documents and adds them to the FAISS index.
        docs is a list of dicts with keys: headline, article, date, market_outcome, sector, companies
        """
        faiss = self._get_faiss_module()
        
        if not docs:
            return

        headlines = [doc["headline"] for doc in docs]
        embeddings = self.get_embeddings(headlines)

        if self.index is None:
            # Initialize IndexFlatIP (Inner Product / Cosine Similarity since we normalize vectors)
            self.index = faiss.IndexFlatIP(self.dimension)
            self.documents = []

        # FAISS IndexFlatIP requires normalized vectors for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.documents.extend(docs)
        logger.info(f"Added {len(docs)} documents to the vector index. Total documents: {len(self.documents)}")

    def search_similar(self, query: str, k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Searches the FAISS index for top k documents similar to query.
        Returns a list of tuples containing (document, similarity_score).
        """
        faiss = self._get_faiss_module()
        
        if self.index is None or len(self.documents) == 0:
            logger.warning("Search failed: Vector index is empty.")
            return []

        query_vector = self.get_embeddings([query])
        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(query_vector, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            # Convert inner product score to a percentage-like confidence score
            # FlatIP output range is [-1, 1] for normalized vectors
            sim_score = float((score + 1) / 2)  # Scale to [0, 1]
            results.append((doc, sim_score))

        return results

    def save(self) -> None:
        """Saves the FAISS index and metadata documents to disk."""
        faiss = self._get_faiss_module()
        if self.index is None:
            logger.warning("No index to save.")
            return

        # Ensure output folder exists
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)

        index_file = f"{self.index_path}.index"
        meta_file = f"{self.index_path}.pkl"

        # Save index
        faiss.write_index(self.index, index_file)
        # Save documents metadata
        with open(meta_file, "wb") as f:
            pickle.dump(self.documents, f)

        logger.info(f"Saved FAISS index to {index_file} and metadata to {meta_file}.")

    def load(self) -> bool:
        """Loads the FAISS index and metadata documents from disk."""
        faiss = self._get_faiss_module()
        index_file = f"{self.index_path}.index"
        meta_file = f"{self.index_path}.pkl"

        if not os.path.exists(index_file) or not os.path.exists(meta_file):
            logger.warning(f"Index files not found at {self.index_path}. Rebuilding is required.")
            return False

        try:
            self.index = faiss.read_index(index_file)
            with open(meta_file, "rb") as f:
                self.documents = pickle.load(f)
            logger.info(f"Successfully loaded vector index with {len(self.documents)} items.")
            return True
        except Exception as e:
            logger.error(f"Failed to load vector index: {e}")
            return False
