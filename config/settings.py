"""
Centralised configuration using Pydantic BaseSettings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import os
import dotenv
dotenv.load_dotenv()
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "OCR Document Pipeline"
    app_env: Literal["development", "staging", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = True

    ocr_engine: Literal["paddleocr", "tesseract", "easyocr", "deepseek_ocr"] = "paddleocr"
    ocr_lang: str = "en"
    ocr_use_gpu: bool = False
    ocr_confidence_threshold: float = Field(0.6, ge=0.0, le=1.0)
    deepseek_ocr_model: str = "deepseek-ai/DeepSeek-OCR"
    deepseek_ocr_max_tokens: int = 8192
    deepseek_ocr_prompt: str = "<image>\n<|grounding|>Convert the document to markdown."
    deepseek_ocr_base_size: int = 1024
    deepseek_ocr_image_size: int = 640
    deepseek_ocr_crop_mode: bool = True
    deepseek_ocr_test_compress: bool = True
    deepseek_ocr_save_results: bool = False

    preprocess_dpi: int = 300
    preprocess_denoise: bool = True
    preprocess_deskew: bool = True
    preprocess_binarize: bool = True

    enable_llm_extraction: bool = False
    llm_provider: Literal["bedrock"] = "bedrock"
    aws_region: str = os.getenv("AWS_REGION")
    aws_access_key_id: str = os.getenv("AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = os.getenv("AWS_SECRET_ACCESS_KEY")
    llm_model: str = os.getenv("BEDROCK_MODEL_ARN")

    output_dir: Path = Path("./outputs")
    output_format: Literal["json", "csv", "both"] = "json"
    upload_dir: Path = Path("./uploads")
    max_file_size_mb: int = 50

    use_database: bool = False
    db_type: Literal["mongodb", "postgresql"] = "mongodb"
    mongodb_uri: str = os.getenv("MONGODB_URI")
    mongodb_db: str = os.getenv("MONGODB_DB")
    postgres_uri: str = os.getenv("POSTGRES_URI")

    celery_broker_url: str = os.getenv("CELERY_BROKER_URL")
    celery_result_backend: str = os.getenv("CELERY_RESULT_BACKEND")

    batch_size: int = 50
    max_workers: int = 4
    retry_max_attempts: int = 3
    retry_wait_seconds: int = 2

    log_level: str = "INFO"
    log_file: Path = Path("./logs/pipeline.log")
    sentry_dsn: str = ""

    @field_validator("output_dir", "upload_dir", mode="before")
    @classmethod
    def ensure_dir(cls, v: str | Path) -> Path:
        p = Path(v)
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()

for d in [
    settings.output_dir / "json",
    settings.output_dir / "csv",
    settings.upload_dir,
    settings.log_file.parent,
]:
    d.mkdir(parents=True, exist_ok=True)
