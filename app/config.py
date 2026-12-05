
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore")

    database_url: str = "postgresql+psycopg://support:support@localhost:5432/support"

    # Auth: secret used to sign and verify login tokens. Never commit the real value.
    jwt_secret: str = ""

    # LLM (Groq). Pin the model name so eval results are reproducible.
    groq_api_key: str = ""
    groq_model: str = ""

    # Embeddings (Hugging Face). Dimension MUST match the model.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Observability (optional)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"


settings = Settings()
