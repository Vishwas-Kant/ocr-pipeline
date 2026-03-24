"""
FastAPI routes for single-document upload and processing.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import aiofiles
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from loguru import logger

from api.schemas.models import DocumentResponse, UploadResponse, ProcessRequest
from config.settings import settings
from src.pipeline.document_pipeline import pipeline

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])

_upload_store: dict[str, dict] = {}
_result_store: dict[str, dict] = {}


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document image for processing",
)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:

    allowed = {".tiff", ".tif", ".png", ".jpg", ".jpeg", ".pdf", ".docx"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}",
        )

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large ({size_mb:.1f} MB). Max: {settings.max_file_size_mb} MB",
        )

    file_id = str(uuid.uuid4())
    safe_name = f"{file_id}{suffix}"
    save_path = settings.upload_dir / safe_name

    async with aiofiles.open(save_path, "wb") as f:
        await f.write(contents)

    _upload_store[file_id] = {
        "file_id": file_id,
        "original_name": file.filename,
        "path": str(save_path),
        "size_bytes": len(contents),
    }

    logger.info(f"Uploaded: {file.filename} → {save_path} ({size_mb:.2f} MB)")

    return UploadResponse(
        file_id=file_id,
        filename=file.filename or safe_name,
        size_bytes=len(contents),
        upload_path=str(save_path),
    )


@router.post(
    "/process",
    response_model=DocumentResponse,
    summary="Process a previously uploaded document",
)
async def process_document(request: ProcessRequest) -> DocumentResponse:
    meta = _upload_store.get(request.file_id)
    if not meta:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File ID '{request.file_id}' not found. Upload first.",
        )

    file_path = Path(meta["path"])
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Uploaded file no longer exists on disk.",
        )

    custom_runner = None
    if request.ocr_engine and request.ocr_engine != settings.ocr_engine:
        if request.ocr_engine == "paddleocr":
            from src.ocr.paddle_ocr import PaddleOCREngine
            custom_runner = PaddleOCREngine(lang=settings.ocr_lang, use_gpu=settings.ocr_use_gpu)
        elif request.ocr_engine == "tesseract":
            from src.ocr.tesseract_ocr import TesseractOCREngine
            custom_runner = TesseractOCREngine(lang="eng" if settings.ocr_lang == "en" else settings.ocr_lang, use_gpu=settings.ocr_use_gpu)
        elif request.ocr_engine == "easyocr":
            from src.ocr.easyocr_engine import EasyOCREngine
            custom_runner = EasyOCREngine(lang=settings.ocr_lang, use_gpu=settings.ocr_use_gpu)
        elif request.ocr_engine == "deepseek_ocr":
            from src.ocr.deepseek_ocr import DeepSeekOCREngine
            custom_runner = DeepSeekOCREngine()

    result = pipeline.process_file(file_path, custom_ocr_engine=custom_runner)

    result_dict = result.to_dict()
    _result_store[result.document_id] = result_dict

    return DocumentResponse(**result_dict)


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Retrieve a processed document result",
)
async def get_document(document_id: str) -> DocumentResponse:
    result = _result_store.get(document_id)
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document ID '{document_id}' not found.",
        )
    return DocumentResponse(**result)


@router.delete(
    "/{file_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an uploaded file",
)
async def delete_document(file_id: str) -> None:
    meta = _upload_store.pop(file_id, None)
    if not meta:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File ID '{file_id}' not found.",
        )
    path = Path(meta["path"])
    if path.exists():
        path.unlink()
    logger.info(f"Deleted upload: {file_id}")
