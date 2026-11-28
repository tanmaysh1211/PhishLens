from typing import Optional, List
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "PhishLens"
    API_V1_STR: str = "/api/v1"
    DATABASE_URL: Optional[str] = None

    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"

    MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"
    TESSERACT_CMD: Optional[str] = None

    BERT_MODEL_DIR: str = "./bert_model"
    REQUIRE_TRAINED_MODEL: bool = True
    MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024
    MAX_IMAGE_PIXELS: int = 20_000_000
    CORS_ORIGINS: List[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]
    LLM_TIMEOUT_SECONDS: float = 30.0

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True, extra="ignore")

settings = Settings()
