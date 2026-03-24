"""
FastAPI application factory and server entry point.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from api.routes import batch, documents, insights
from api.schemas.models import HealthResponse
from config.settings import settings
from src.utils.logger import setup_logger

setup_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.app_name} [{settings.app_env}]")
    logger.info(f"OCR engine  : {settings.ocr_engine}")
    logger.info(f"LLM enabled : {settings.enable_llm_extraction}")
    logger.info(f"Output dir  : {settings.output_dir}")

    try:
        from src.pipeline.document_pipeline import ocr_runner
        ocr_runner.ensure_initialized()
        logger.info(f"OCR engine '{settings.ocr_engine}' pre-warmed")
    except Exception as exc:
        logger.warning(f"OCR pre-warm failed (will init on first request): {exc}")

    yield

    logger.info("Shutting down OCR Pipeline")


app = FastAPI(
    title="OCR Document Pipeline API",
    description=(
        "Production-grade API for extracting structured data from scanned advertisement and email documents using OCR + NLP."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else ["https://vishwaskant.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(
        f"{request.method} {request.url.path} → {response.status_code} "
        f"({elapsed:.0f}ms)"
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )

app.include_router(documents.router)
app.include_router(batch.router)
app.include_router(insights.router)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="API health check",
)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="1.0.0",
        ocr_engine=settings.ocr_engine,
    )


@app.get("/", include_in_schema=False)
async def root():
    return {
        "message": "OCR Document Pipeline API",
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
