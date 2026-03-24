"""
Celery task definitions for asynchronous batch processing.
"""

from __future__ import annotations

import json
from pathlib import Path

from celery import Celery
from celery.utils.log import get_task_logger
from loguru import logger
from src.pipeline.document_pipeline import pipeline
from config.settings import settings

broker_url = settings.celery_broker_url or "redis://localhost:6379/0"
backend_url = settings.celery_result_backend or "redis://localhost:6379/1"

celery_app = Celery(
    "ocr_pipeline",
    broker=broker_url,
    backend=backend_url,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,           # Ack after completion (safe retry on crash)
    worker_prefetch_multiplier=1,  # One task at a time per worker (memory safety)
    task_soft_time_limit=300,      # 5 min soft limit per task
    task_time_limit=360,           # 6 min hard limit
)

task_logger = get_task_logger(__name__)


@celery_app.task(bind=True, max_retries=3, default_retry_delay=5)
def process_document_task(self, file_path: str, batch_id: str = "") -> dict:
    try:
        task_logger.info(f"Task {self.request.id}: processing {file_path}")
        result = pipeline.process_file(Path(file_path))
        result_dict = result.to_dict()
        result_dict["batch_id"] = batch_id
        result_dict["task_id"] = self.request.id

        _persist_result(result_dict, batch_id)

        return result_dict

    except Exception as exc:
        task_logger.error(f"Task {self.request.id} failed: {exc}")
        try:
            raise self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            return {
                "document_id": "error",
                "file_path": file_path,
                "document_type": "unknown",
                "errors": [str(exc)],
                "confidence_score": 0.0,
                "batch_id": batch_id,
                "task_id": self.request.id,
            }


@celery_app.task
def process_batch_task(file_paths: list[str], batch_id: str = "") -> dict:
    task_ids = []
    for fp in file_paths:
        task = process_document_task.apply_async(
            args=[fp, batch_id],
            queue="documents",
        )
        task_ids.append({"file": fp, "task_id": task.id})

    return {
        "batch_id": batch_id,
        "total": len(file_paths),
        "task_ids": task_ids,
    }


def _persist_result(result: dict, batch_id: str) -> None:
    from src.utils.file_utils import serializer
    serializer.save([result], batch_id=batch_id or result["document_id"])
