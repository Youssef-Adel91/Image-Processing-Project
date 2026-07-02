"""
config.py — Application settings loaded from .env
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    mongodb_uri:  str = "mongodb://localhost:27017"
    mongodb_db:   str = "anomaly_detection"
    weights_path: str = "weights/mnad_v3_best.pth"
    upload_dir:   str = "uploads"
    output_dir:   str = "outputs"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
