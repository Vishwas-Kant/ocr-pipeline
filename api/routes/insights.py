"""
Insights and analytics endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from loguru import logger

from api.schemas.models import InsightsRequest, InsightsResponse
from config.settings import settings
from src.insights.insights_generator import insights_generator

router = APIRouter(prefix="/api/v1/insights", tags=["Insights & Analytics"])

_insights_store: dict[str, dict] = {}


@router.post(
    "/generate",
    response_model=InsightsResponse,
    summary="Generate analytics from processed batch results",
)
async def generate_insights(request: InsightsRequest) -> InsightsResponse:
    """
    Generate a comprehensive analytics report from:
    - A completed batch (by batch_id), OR
    - A previously saved results JSON file
    """
    results: list[dict] = []

    if request.batch_id:
        from api.routes.batch import _batch_store
        info = _batch_store.get(request.batch_id)
        if not info:
            raise HTTPException(404, f"Batch '{request.batch_id}' not found.")
        if info["status"] != "completed":
            raise HTTPException(202, "Batch still processing.")
        results = info.get("results", [])

    elif request.results_file:
        path = Path(request.results_file)
        if not path.exists():
            raise HTTPException(404, f"Results file not found: {path}")
        with open(path, "r") as f:
            results = json.load(f)

    else:
        raise HTTPException(422, "Provide either batch_id or results_file.")

    if not results:
        raise HTTPException(422, "No results to analyse.")

    report = insights_generator.generate(results)
    report_dict = report.to_dict()
    report_dict["markdown_report"] = report.to_markdown()

    cache_key = request.batch_id or "custom"
    _insights_store[cache_key] = report_dict

    return InsightsResponse(**report_dict)


@router.get(
    "/{batch_id}",
    response_model=InsightsResponse,
    summary="Retrieve cached insights for a batch",
)
async def get_insights(batch_id: str) -> InsightsResponse:
    report = _insights_store.get(batch_id)
    if not report:
        path = settings.output_dir / "json" / f"insights_{batch_id}.json"
        if path.exists():
            with open(path) as f:
                report = json.load(f)
            _insights_store[batch_id] = report
        else:
            raise HTTPException(
                404,
                f"Insights for batch '{batch_id}' not found. "
                "Call POST /insights/generate first.",
            )
    return InsightsResponse(**report)


@router.get(
    "/{batch_id}/report",
    summary="Get human-readable markdown report",
)
async def get_markdown_report(batch_id: str) -> dict:
    report = _insights_store.get(batch_id)
    if not report:
        raise HTTPException(404, f"No insights found for batch '{batch_id}'.")
    return {
        "batch_id": batch_id,
        "report": report.get("markdown_report", "No markdown report available."),
    }
