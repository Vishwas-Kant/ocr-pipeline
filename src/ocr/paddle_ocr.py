"""
PaddleOCR adapter - HIGH ACCURACY (Optimized for low-quality scans)
"""

from __future__ import annotations

import os
import numpy as np
import cv2
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# --- Paddle Flags ---
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_mkldnn"] = "0"
os.environ["FLAGS_allocator_strategy"] = "auto_growth" 
# --------------------

from src.ocr.schemas import OCRLine, OCRResult, OCRWord
from config.settings import settings


class PaddleOCREngine:
    engine_name = "paddleocr"

    def __init__(self, lang: str = "en", use_gpu: bool = False) -> None:
        self.lang = lang
        self.use_gpu = use_gpu
        self._initialized = False
        self._ocr = None

    def ensure_initialized(self) -> None:
        if not self._initialized:
            self._initialize()
            self._initialized = True

    def _initialize(self) -> None:
        try:
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="PP-OCRv5_mobile_rec",
                use_doc_orientation_classify=True,
                use_doc_unwarping=True,
                enable_mkldnn=False,
                text_det_box_thresh=0.4,
                text_det_thresh=0.2,
                text_det_unclip_ratio=1,
                text_det_limit_side_len=1216,
                text_rec_score_thresh=0.25,
                return_word_box=True,
            )

            logger.info("PaddleOCR HIGH-ACC initialised")

        except ImportError:
            raise ImportError(
                "paddleocr is not installed. Run: pip install paddlepaddle paddleocr"
            )

    @staticmethod
    def _aggregate_confidence(words: list[OCRWord]) -> float:
        if not words:
            return 0.0
        return float(np.mean([w.confidence for w in words]))

    def run(self, image_path: str) -> OCRResult:
        self.ensure_initialized()

        @retry(
            stop=stop_after_attempt(settings.retry_max_attempts),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type((RuntimeError, OSError)),
            reraise=True,
        )
        def _do_infer():
            return self._ocr.predict(image_path)

        try:
            paddle_result = _do_infer()
        except Exception as exc:
            logger.error(f"PaddleOCR inference error: {exc}")
            return self._empty_result(error=str(exc))

        words: list[OCRWord] = []
        lines: list[OCRLine] = []
        raw_lines: list[str] = []

        if not paddle_result or paddle_result[0] is None:
            return self._empty_result()

        for res_obj in paddle_result:
            if res_obj is None:
                continue

            if hasattr(res_obj, "get") and "rec_texts" in res_obj:
                texts = res_obj.get("rec_texts", [])
                scores = res_obj.get("rec_scores", [])
                polys = res_obj.get("rec_polys", [])
                items = zip(polys, zip(texts, scores))
            elif isinstance(res_obj, list):
                items = res_obj
            else:
                continue

            for item in items:
                try:
                    pts, (text, score) = item
                    if not text.strip():
                        continue

                    xs = [int(p[0]) for p in pts]
                    ys = [int(p[1]) for p in pts]
                    bbox = (min(xs), min(ys), max(xs), max(ys))

                    word = OCRWord(
                        text=text.strip(),
                        confidence=float(score),
                        bbox=bbox,
                    )
                    words.append(word)

                    lines.append(
                        OCRLine(
                            text=text.strip(),
                            confidence=float(score),
                            words=[word],
                            bbox=bbox,
                        )
                    )
                    raw_lines.append(text.strip())

                except Exception as e:
                    logger.debug(f"Skipping malformed OCR block: {e}")
                    continue

        raw_text = "\n".join(raw_lines)
        overall_conf = self._aggregate_confidence(words)

        return OCRResult(
            raw_text=raw_text,
            lines=lines,
            words=words,
            overall_confidence=overall_conf,
            engine=self.engine_name,
            metadata={"block_count": len(lines)},
        )

    @staticmethod
    def _empty_result(error: str | None = None) -> OCRResult:
        return OCRResult(
            raw_text="",
            lines=[],
            words=[],
            overall_confidence=0.0,
            engine="paddleocr",
            metadata={"error": error or "no_text_detected"},
        )