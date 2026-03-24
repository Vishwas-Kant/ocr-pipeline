"""
Integration tests for the FastAPI endpoints.
Uses httpx.AsyncClient to test without starting a real server.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

client = TestClient(app)


def _make_tiff_bytes(width: int = 400, height: int = 200) -> bytes:
    img_array = np.ones((height, width, 3), dtype=np.uint8) * 240
    img_array[30:40, 20:300] = 0
    img_array[60:70, 20:250] = 0
    pil_img = Image.fromarray(img_array)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="TIFF")
    buffer.seek(0)
    return buffer.read()


@pytest.fixture
def tiff_file():
    return _make_tiff_bytes()


@pytest.fixture
def mock_pipeline_result():
    return {
        "document_id": "test-uuid-1234",
        "file_path": "/tmp/test.tiff",
        "document_type": "advertisement",
        "entities": {
            "brand": "TestBrand",
            "offer": "50% off",
            "discount": ["50% off"],
            "contact_phone": ["+1-800-555-0000"],
            "contact_email": ["test@brand.com"],
            "website": ["www.testbrand.com"],
            "cta": ["buy now"],
            "price": ["$99.99"],
            "tagline": "Best deals in town!",
            "address": "",
            "valid_until": [],
            "keywords": ["sale", "offer", "brand"],
        },
        "confidence_score": 0.82,
        "ocr_confidence": 0.78,
        "classification_confidence": 0.91,
        "validation": {
            "is_valid": True,
            "issues": [],
            "confidence_score": 0.82,
            "field_scores": {"brand": 1.0, "contact_phone": 1.0},
        },
        "quality_report": {
            "blur_score": 120.5,
            "contrast_score": 65.3,
            "noise_level": 0.02,
            "skew_angle": 0.3,
            "is_low_quality": False,
        },
        "raw_text": "MEGA SALE\n50% off all items\nCall +1-800-555-0000",
        "processing_time_ms": 450.5,
        "engine_used": "paddleocr",
        "errors": [],
    }


class TestHealth:
    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_status(self):
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "ok"
        assert "ocr_engine" in data

    def test_root_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200


class TestUpload:
    def test_upload_tiff_success(self, tiff_file):
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.tiff", tiff_file, "image/tiff")},
        )
        assert response.status_code == 201
        data = response.json()
        assert "file_id" in data
        assert data["filename"] == "test.tiff"
        assert data["size_bytes"] > 0

    def test_upload_invalid_extension(self):
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.exe", b"fake content", "application/x-msdownload")},
        )
        assert response.status_code == 415

    def test_upload_png_accepted(self):
        img = Image.fromarray(np.ones((100, 100, 3), dtype=np.uint8) * 255)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.png", buf.read(), "image/png")},
        )
        assert response.status_code == 201

    def test_upload_returns_file_id(self, tiff_file):
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("scan.tiff", tiff_file, "image/tiff")},
        )
        assert response.status_code == 201
        assert len(response.json()["file_id"]) == 36  


class TestProcess:
    def test_process_nonexistent_file(self):
        response = client.post(
            "/api/v1/documents/process",
            json={"file_id": "nonexistent-uuid-0000"},
        )
        assert response.status_code == 404

    def test_process_uploaded_file(self, tiff_file, mock_pipeline_result):
        upload_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.tiff", tiff_file, "image/tiff")},
        )
        file_id = upload_resp.json()["file_id"]

        with patch(
            "api.routes.documents.pipeline.process_file",
            return_value=MagicMock(
                to_dict=lambda: mock_pipeline_result,
                **mock_pipeline_result,
            ),
        ):
            response = client.post(
                "/api/v1/documents/process",
                json={"file_id": file_id},
            )

        assert response.status_code == 200
        data = response.json()
        assert "document_id" in data
        assert "document_type" in data
        assert "entities" in data
        assert "confidence_score" in data


class TestBatch:
    def test_batch_with_no_files(self):
        response = client.post(
            "/api/v1/batch/process",
            json={"file_ids": ["nonexistent-1", "nonexistent-2"]},
        )
        assert response.status_code == 404

    def test_batch_status_not_found(self):
        response = client.get("/api/v1/batch/fakebatchid")
        assert response.status_code == 404


class TestInsights:
    def test_insights_requires_batch_or_file(self):
        response = client.post("/api/v1/insights/generate", json={})
        assert response.status_code == 422

    def test_insights_not_found_batch(self):
        response = client.post(
            "/api/v1/insights/generate",
            json={"batch_id": "nonexistent"},
        )
        assert response.status_code == 404
