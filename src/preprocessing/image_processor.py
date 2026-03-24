"""
Production-grade image preprocessing pipeline for scanned documents.
Simplified to use CLAHE contrast enhancement and JPG conversion.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from config.settings import settings


class ImageQualityReport:
    """Lightweight quality metrics attached to each processed image."""

    def __init__(self) -> None:
        self.blur_score = 100.0
        self.contrast_score = 100.0
        self.noise_level = 0.0
        self.skew_angle = 0.0
        self.is_low_quality = False

    def to_dict(self) -> dict:
        return {
            "blur_score": self.blur_score,
            "contrast_score": self.contrast_score,
            "noise_level": self.noise_level,
            "skew_angle": self.skew_angle,
            "is_low_quality": self.is_low_quality,
        }


class ImagePreprocessor:
    """
    Stateless preprocessing service.
    """

    def process(
        self, image_input: Path | np.ndarray
    ) -> tuple[np.ndarray | None, ImageQualityReport]:
        """
        Processes image using CLAHE.
        Returns the enhanced image as a numpy array and a quality report.
        """
        try:
            if isinstance(image_input, np.ndarray):
                image = image_input.copy()
            else:
                path = Path(image_input)
                if not path.exists():
                    logger.error(f"Image not found: {path}")
                    return None, ImageQualityReport()
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    logger.error(f"Failed to read image: {path}")
                    return None, ImageQualityReport()

            # 🔥 Contrast enhancement (CLAHE)
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
                
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=3.0)
            cl = clahe.apply(l)

            enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

            return enhanced, ImageQualityReport()
            
        except Exception as e:
            logger.error(f"Error in ImagePreprocessor: {e}")
            return None, ImageQualityReport()

    def process_batch(
        self, paths: list[Path]
    ) -> list[tuple[str | None, ImageQualityReport]]:
        return [self.process(p) for p in paths]


preprocessor = ImagePreprocessor()
