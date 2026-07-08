import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional
import logging

# Set up logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("config")

# Get workspace directory (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    """
    Application settings loaded from environment variables and .env file.
    """
    model_config = SettingsConfigDict(
        env_file=os.path.join(PROJECT_ROOT, ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    # Database
    DATABASE_URL: str = f"sqlite:///{PROJECT_ROOT}/data/marketpulse.db"

    # Paths (relative to project root)
    FAISS_INDEX_PATH: str = str(PROJECT_ROOT / "vectorstore" / "faiss_index")
    MODEL_DIR: str = str(PROJECT_ROOT / "models")
    DATA_DIR: str = str(PROJECT_ROOT / "data")

    # API Keys
    NEWS_API_KEY: Optional[str] = None

    # LLM Settings
    LLM_PROVIDER: str = "mock"
    OPENAI_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    OLLAMA_API_BASE: str = "http://localhost:11434"

    # Toggles
    USE_FINBERT: bool = False

    def create_required_directories(self) -> None:
        """
        Creates required data, models, and vectorstore directories.
        """
        dirs = [
            Path(self.MODEL_DIR),
            Path(self.DATA_DIR),
            Path(self.FAISS_INDEX_PATH).parent
        ]
        for d in dirs:
            if not d.exists():
                d.mkdir(parents=True, exist_ok=True)
                logger.info(f"Created directory: {d}")

# Instantiate settings
settings = Settings()
# Ensure directories are created upon import
settings.create_required_directories()
