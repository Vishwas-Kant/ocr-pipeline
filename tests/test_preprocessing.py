"""
Unit tests for image preprocessing module.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.image_processor import ImagePreprocessor, ImageQualityReport


@pytest.fixture
def preprocessor():
    return ImagePreprocessor(denoise=True, deskew=True, binarize=True)


@pytest.fixture
def clean_gray_image():
    img = np.ones((300, 400), dtype=np.uint8) * 255
    img[50:60, 50:200] = 0  
    img[80:90, 50:300] = 0
    return img


@pytest.fixture
def noisy_image():
    img = np.ones((300, 400), dtype=np.uint8) * 200
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 256, (300, 400), dtype=np.uint8)
    mask = rng.random((300, 400)) < 0.05  
    img[mask] = noise[mask]
    return img


class TestImagePreprocessor:

    def test_process_numpy_array(self, preprocessor, clean_gray_image):
        processed, report = preprocessor.process(clean_gray_image)
        assert processed is not None
        assert isinstance(processed, np.ndarray)
        assert isinstance(report, ImageQualityReport)

    def test_output_is_uint8(self, preprocessor, clean_gray_image):
        processed, _ = preprocessor.process(clean_gray_image)
        assert processed.dtype == np.uint8

    def test_quality_report_fields(self, preprocessor, clean_gray_image):
        _, report = preprocessor.process(clean_gray_image)
        assert hasattr(report, "blur_score")
        assert hasattr(report, "contrast_score")
        assert hasattr(report, "noise_level")
        assert hasattr(report, "skew_angle")
        assert hasattr(report, "is_low_quality")

    def test_report_to_dict(self, preprocessor, clean_gray_image):
        _, report = preprocessor.process(clean_gray_image)
        d = report.to_dict()
        assert isinstance(d, dict)
        assert "blur_score" in d
        assert "is_low_quality" in d

    def test_upscale_small_image(self, preprocessor):
        small = np.ones((100, 200), dtype=np.uint8) * 200
        processed, _ = preprocessor.process(small)
        assert processed.shape[1] >= preprocessor.MIN_WIDTH

    def test_denoise_reduces_noise(self, noisy_image):
        p = ImagePreprocessor(denoise=True, deskew=False, binarize=False)
        processed, _ = p.process(noisy_image)
        original_std = noisy_image.std()
        processed_std = processed.std()
        assert processed_std <= original_std * 1.1  

    def test_binarize_produces_binary_image(self, preprocessor, clean_gray_image):
        p = ImagePreprocessor(denoise=False, deskew=False, binarize=True)
        processed, _ = p.process(clean_gray_image)
        unique_values = set(np.unique(processed))
        assert unique_values.issubset({0, 255})

    def test_process_batch(self, preprocessor, clean_gray_image, noisy_image):
        results = preprocessor.process_batch([clean_gray_image, noisy_image])
        assert len(results) == 2
        for img, report in results:
            assert img is not None
            assert report is not None

    def test_file_not_found(self, preprocessor):
        from pathlib import Path
        with pytest.raises(FileNotFoundError):
            preprocessor.process(Path("/nonexistent/path/image.tiff"))

    def test_blur_score_is_positive(self, preprocessor, clean_gray_image):
        _, report = preprocessor.process(clean_gray_image)
        assert report.blur_score >= 0


class TestImageQualityReport:

    def test_low_quality_flag(self):
        report = ImageQualityReport(
            blur_score=10.0,
            contrast_score=15.0,
            noise_level=0.5,
            skew_angle=0.0,
        )
        assert report.is_low_quality is True

    def test_high_quality_flag(self):
        report = ImageQualityReport(
            blur_score=200.0,
            contrast_score=80.0,
            noise_level=0.01,
            skew_angle=0.5,
        )
        assert report.is_low_quality is False
