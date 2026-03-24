"""
Pydantic v2 request / response models for the FastAPI layer.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    ocr_engine: str


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    size_bytes: int
    upload_path: str
    message: str = "File uploaded successfully"


class ProcessRequest(BaseModel):
    file_id: str
    ocr_engine: Optional[Literal["paddleocr", "tesseract", "easyocr", "deepseek_ocr"]] = None
    enable_llm: bool = False


class BatchProcessRequest(BaseModel):
    file_ids: list[str] = Field(..., min_length=1, max_length=500)
    ocr_engine: Optional[Literal["paddleocr", "tesseract", "easyocr", "deepseek_ocr"]] = None
    enable_llm: bool = False
    async_mode: bool = True


class ValidationSummary(BaseModel):
    is_valid: bool
    confidence_score: float
    issues: list[str]
    field_scores: dict[str, float]


class QualityReport(BaseModel):
    blur_score: float
    contrast_score: float
    noise_level: float
    skew_angle: float
    is_low_quality: bool


class DocumentResponse(BaseModel):
    document_id: str
    file_path: str
    document_type: Literal["advertisement", "email", "unknown"]
    entities: dict[str, Any]
    confidence_score: float = Field(ge=0.0, le=1.0)
    ocr_confidence: float = Field(ge=0.0, le=1.0)
    classification_confidence: float = Field(ge=0.0, le=1.0)
    validation: dict[str, Any]
    quality_report: dict[str, Any]
    raw_text: str
    processing_time_ms: float
    engine_used: str
    errors: list[str] = []


class BatchResponse(BaseModel):
    batch_id: str
    total: int
    processed: int
    failed: int
    results: list[DocumentResponse]
    output_files: dict[str, str] = {}


class AsyncBatchResponse(BaseModel):
    batch_id: str
    total: int
    task_ids: list[dict]
    status_url: str
    message: str = "Batch submitted for async processing"


class BatchStatusResponse(BaseModel):
    batch_id: str
    total: int
    completed: int
    pending: int
    failed: int
    status: Literal["pending", "processing", "completed", "failed"]
    results_url: Optional[str] = None


class InsightsRequest(BaseModel):
    batch_id: Optional[str] = None
    results_file: Optional[str] = None


class InsightsResponse(BaseModel):
    total_documents: int
    document_type_distribution: dict[str, int]
    average_confidence_score: float
    low_confidence_count: int
    ad_count: int
    top_brands: list[dict]
    top_offers: list[dict]
    email_count: int
    intent_distribution: dict[str, int]
    sentiment_distribution: dict[str, int]
    urgency_distribution: dict[str, int]
    avg_ocr_confidence: float
    avg_processing_time_ms: float
    error_count: int
    top_ctas: list[dict] = []
    top_keywords_ads: list[dict] = []
    top_keywords_emails: list[dict] = []
    top_senders: list[dict] = []
    markdown_report: Optional[str] = None
