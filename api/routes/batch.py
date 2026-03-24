"""
FastAPI routes for batch document processing.
"""

from __future__ import annotations

import uuid
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from loguru import logger

from api.schemas.models import (
    AsyncBatchResponse,
    BatchProcessRequest,
    BatchResponse,
    BatchStatusResponse,
)
from config.settings import settings
from src.insights.insights_generator import insights_generator
from src.pipeline.document_pipeline import pipeline
from src.utils.file_utils import collect_image_files, serializer
from api.routes.documents import _upload_store
from src.pipeline.celery_worker import process_batch_task

router = APIRouter(prefix="/api/v1/batch", tags=["Batch Processing"])

_batch_store: dict[str, dict[str, Any]] = {}


@router.post(
    "/process",
    summary="Process a batch of uploaded files",
)
async def process_batch(
    request: BatchProcessRequest,
    background_tasks: BackgroundTasks,
) -> BatchResponse | AsyncBatchResponse:

    file_paths: list[Path] = []
    missing: list[str] = []
    for fid in request.file_ids:
        meta = _upload_store.get(fid)
        if not meta:
            missing.append(fid)
        else:
            file_paths.append(Path(meta["path"]))

    if missing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File IDs not found: {missing}",
        )

    batch_id = str(uuid.uuid4())[:8]

    if request.async_mode and len(file_paths) > 20:
        try:
            task_result = process_batch_task.delay(
                [str(p) for p in file_paths], batch_id
            )
            _batch_store[batch_id] = {
                "status": "processing",
                "total": len(file_paths),
                "completed": 0,
                "task_ids": [],
                "results": [],
            }
            return AsyncBatchResponse(
                batch_id=batch_id,
                total=len(file_paths),
                task_ids=[{"master_task": task_result.id}],
                status_url=f"/api/v1/batch/{batch_id}",
            )
        except Exception as exc:
            logger.warning(f"Celery unavailable, falling back to multi-process: {exc}")

    _batch_store[batch_id] = {
        "status": "processing",
        "total": len(file_paths),
        "completed": 0,
        "results": [],
        "output_files": {},
    }

    def _run_parallel_batch(fps: list[Path], bid: str) -> None:
        def on_progress(completed, total):
            _batch_store[bid]["completed"] = completed

        results_objs = pipeline.process_batch(fps, progress_callback=on_progress)
        results = [r.to_dict() for r in results_objs]

        output_files = serializer.save(results, batch_id=bid)
        _batch_store[bid]["results"] = results
        _batch_store[bid]["output_files"] = {k: str(v) for k, v in output_files.items()}
        _batch_store[bid]["status"] = "completed"
        logger.info(f"Batch {bid} completed: {len(results)} documents")

    background_tasks.add_task(_run_parallel_batch, file_paths, batch_id)

    return BatchResponse(
        batch_id=batch_id,
        total=len(file_paths),
        processed=0,
        failed=0,
        results=[],
        output_files={},
    )


@router.post(
    "/directory",
    summary="Process all images in a server-side directory",
)
async def process_directory(
    directory: str,
    background_tasks: BackgroundTasks,
    offset: int = 0,
    limit: int = 10000,
) -> AsyncBatchResponse:
    if ".." in directory or directory.startswith("/"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Absolute paths and parent directory traversals are forbidden.",
        )
        
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Directory not found: {directory}",
        )

    all_files = collect_image_files(dir_path)
    files = all_files[offset:offset + limit]

    if not files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No supported image files found for the given offset and limit.",
        )

    batch_id = str(uuid.uuid4())[:8]
    _batch_store[batch_id] = {
        "status": "processing",
        "total": len(files),
        "completed": 0,
        "results": [],
        "output_files": {},
    }

    def _run_dir_batch(fps: list[Path], bid: str) -> None:
        def on_progress(completed, total):
            _batch_store[bid]["completed"] = completed

        results_objs = pipeline.process_batch(fps, progress_callback=on_progress)
        results = [r.to_dict() for r in results_objs]
        failed = sum(1 for r in results if r.get("errors"))

        output_files = serializer.save(results, batch_id=bid, format_="both")
        _batch_store[bid]["results"] = results
        _batch_store[bid]["output_files"] = {k: str(v) for k, v in output_files.items()}
        _batch_store[bid]["status"] = "completed"
        _batch_store[bid]["failed"] = failed

        if results:
            report = insights_generator.generate(results)
            insights_path = settings.output_dir / "json" / f"insights_{bid}.json"
            with open(insights_path, "w") as f:
                json.dump(report.to_dict(), f, indent=2, default=str)
            _batch_store[bid]["insights_file"] = str(insights_path)
            logger.info(f"Insights saved → {insights_path}")

    background_tasks.add_task(_run_dir_batch, files, batch_id)

    est_time_min = (len(files) * 20) / 60

    return AsyncBatchResponse(
        batch_id=batch_id,
        total=len(files),
        task_ids=[],
        status_url=f"/api/v1/batch/{batch_id}",
        message=(
            f"Processing {len(files)} files from {directory} "
            f"(offset {offset}, limit {limit}) (est. ~{est_time_min:.0f} min)"
        ),
    )


@router.get(
    "/{batch_id}",
    response_model=BatchStatusResponse,
    summary="Poll batch processing status",
)
async def get_batch_status(batch_id: str) -> BatchStatusResponse:
    info = _batch_store.get(batch_id)
    if not info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Batch ID '{batch_id}' not found.",
        )

    total = info["total"]
    completed = info["completed"]
    results_url = (
        f"/api/v1/batch/{batch_id}/results"
        if info["status"] == "completed"
        else None
    )

    return BatchStatusResponse(
        batch_id=batch_id,
        total=total,
        completed=completed,
        pending=total - completed,
        failed=info.get("failed", 0),
        status=info["status"],
        results_url=results_url,
    )


@router.get(
    "/{batch_id}/results",
    summary="Download completed batch results as JSON",
)
async def get_batch_results(batch_id: str) -> dict:
    info = _batch_store.get(batch_id)
    if not info:
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    if info["status"] != "completed":
        raise HTTPException(
            status_code=status.HTTP_202_ACCEPTED,
            detail=f"Batch still processing ({info['completed']}/{info['total']})",
        )

    return {
        "batch_id": batch_id,
        "total": info["total"],
        "results": info.get("results", []),
        "output_files": info.get("output_files", {}),
    }
