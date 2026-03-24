"""
EasyOCR engine adapter.
"""

from __future__ import annotations
import numpy as np
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.ocr.schemas import OCRLine, OCRResult, OCRWord
from config.settings import settings


class EasyOCREngine:
    """
    EasyOCR adapter.
    """

    engine_name = "easyocr"

    def __init__(self, lang: str = "en", use_gpu: bool = False) -> None:
        self.lang = lang
        self.use_gpu = use_gpu
        self._initialized = False

    def ensure_initialized(self) -> None:
        if not self._initialized:
            self._initialize()
            self._initialized = True

    def _initialize(self) -> None:
        try:
            import easyocr
            self._reader = easyocr.Reader(
                [self.lang],
                gpu=self.use_gpu,
                verbose=False,
            )
            logger.info(
                f"EasyOCR initialised (lang={self.lang}, gpu={self.use_gpu})"
            )
        except ImportError:
            raise ImportError("easyocr not installed. Run: pip install easyocr")

    @staticmethod
    def _aggregate_confidence(words: list[OCRWord]) -> float:
        if not words:
            return 0.0
        return float(np.mean([w.confidence for w in words]))

    def run(self, image: str | np.ndarray) -> OCRResult:
        self.ensure_initialized()

        @retry(
            stop=stop_after_attempt(settings.retry_max_attempts),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type((RuntimeError, OSError)),
            reraise=True,
        )
        def _do_infer():
            return self._reader.readtext(image, detail=1, paragraph=False)

        try:
            results = _do_infer()
        except Exception as exc:
            logger.error(f"EasyOCR error: {exc}")
            return self._empty_result()

        words: list[OCRWord] = []
        lines: list[OCRLine] = []
        raw_lines: list[str] = []

        for (bbox_pts, text, score) in results:
            if not text.strip():
                continue
            xs = [int(p[0]) for p in bbox_pts]
            ys = [int(p[1]) for p in bbox_pts]
            bbox = (min(xs), min(ys), max(xs), max(ys))

            word = OCRWord(text=text.strip(), confidence=float(score), bbox=bbox)
            words.append(word)
            lines.append(
                OCRLine(text=text.strip(), confidence=float(score), words=[word], bbox=bbox)
            )
            raw_lines.append(text.strip())

        raw_text = "\n".join(raw_lines)
        overall_conf = self._aggregate_confidence(words)

        return OCRResult(
            raw_text=raw_text,
            lines=lines,
            words=words,
            overall_confidence=overall_conf,
            engine=self.engine_name,
            metadata={"result_count": len(results)},
        )

    @staticmethod
    def _empty_result() -> OCRResult:
        return OCRResult(
            raw_text="", lines=[], words=[],
            overall_confidence=0.0, engine="easyocr",
            metadata={"error": "no_text_detected"},
        )
