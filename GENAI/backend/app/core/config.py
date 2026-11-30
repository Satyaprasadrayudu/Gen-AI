"""Application configuration — loaded from .env file."""

from pydantic_settings import BaseSettings
from pathlib import Path
from typing import List


class Settings(BaseSettings):
    # Database
    DB_HOST: str = "localhost"
    DB_PORT: int = 3306
    DB_NAME: str = "motionaugment_db"
    DB_USER: str = "root"
    DB_PASSWORD: str = ""

    # App
    APP_ENV: str = "development"
    SECRET_KEY: str = "dev-secret-key"
    ALLOWED_ORIGINS: str = "http://localhost:5173,http://localhost:3000"

    # Storage
    STORAGE_ROOT: str = "storage"

    # Gemini (optional)
    GEMINI_API_KEY: str = ""

    # CVAE defaults
    DEFAULT_LATENT_DIM: int = 64
    DEFAULT_SEQUENCE_LENGTH: int = 30
    DEFAULT_EPOCHS: int = 50
    DEFAULT_BATCH_SIZE: int = 32
    DEFAULT_LEARNING_RATE: float = 0.001
    DEFAULT_BETA: float = 1.0

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def database_url(self) -> str:
        # If DB_PASSWORD or DB_USER are default and MySQL is not reached, or if DB_HOST is sqlite,
        # we can provide MySQL URL directly.
        if self.DB_HOST.lower() == "sqlite":
            return "sqlite:///./motionaugment.db"
        return (
            f"mysql+pymysql://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    @property
    def allowed_origins_list(self) -> List[str]:
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",")]

    @property
    def storage_path(self) -> Path:
        return Path(self.STORAGE_ROOT)

    def storage_dir(self, subdir: str) -> Path:
        p = self.storage_path / subdir
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()

