"""
Tesseract OCR engine adapter.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.ocr.schemas import OCRLine, OCRResult, OCRWord
from config.settings import settings


class TesseractOCREngine:
    """
    Pytesseract wrapper.
    """

    engine_name = "tesseract"

    def __init__(
        self,
        lang: str = "eng",
        use_gpu: bool = False,
        psm: int = 3,       # Page segmentation mode (3 = auto)
        oem: int = 3,       # OCR engine mode (3 = LSTM + legacy)
    ) -> None:
        self.lang = lang
        self.use_gpu = use_gpu
        self._initialized = False
        self.psm = psm
        self.oem = oem

    def ensure_initialized(self) -> None:
        if not self._initialized:
            self._initialize()
            self._initialized = True

    def _initialize(self) -> None:
        try:
            import pytesseract
            self._tess = pytesseract
            version = pytesseract.get_tesseract_version()
            logger.info(f"Tesseract {version} initialised (psm={self.psm}, oem={self.oem})")
        except ImportError:
            raise ImportError("pytesseract not installed. Run: pip install pytesseract")
        except Exception as exc:
            raise RuntimeError(
                f"Tesseract not found on PATH. Install with: "
                f"sudo apt install tesseract-ocr\n{exc}"
            )

    @staticmethod
    def _aggregate_confidence(words: list[OCRWord]) -> float:
        if not words:
            return 0.0
        return float(np.mean([w.confidence for w in words]))

    def run(self, image: str | np.ndarray) -> OCRResult:
        self.ensure_initialized()

        config = f"--oem {self.oem} --psm {self.psm}"

        @retry(
            stop=stop_after_attempt(settings.retry_max_attempts),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type((RuntimeError, OSError)),
            reraise=True,
        )
        def _do_infer():
            return self._tess.image_to_data(
                image,
                lang=self.lang,
                config=config,
                output_type=self._tess.Output.DICT,
            )

        try:
            data = _do_infer()
        except Exception as exc:
            logger.error(f"Tesseract error: {exc}")
            return self._empty_result()

        words: list[OCRWord] = []
        line_map: dict[int, list[OCRWord]] = {}

        n = len(data["text"])
        for i in range(n):
            text = data["text"][i].strip()
            if not text:
                continue
            conf = int(data["conf"][i])
            if conf < 0:
                conf = 0
            x, y, w, h = (
                data["left"][i], data["top"][i],
                data["width"][i], data["height"][i],
            )
            word = OCRWord(
                text=text,
                confidence=conf / 100.0,
                bbox=(x, y, x + w, y + h),
            )
            words.append(word)
            line_num = data["line_num"][i]
            line_map.setdefault(line_num, []).append(word)

        lines: list[OCRLine] = []
        for line_words in line_map.values():
            line_text = " ".join(w.text for w in line_words)
            line_conf = float(np.mean([w.confidence for w in line_words]))
            lines.append(OCRLine(text=line_text, confidence=line_conf, words=line_words))

        raw_text = "\n".join(ln.text for ln in lines)
        overall_conf = self._aggregate_confidence(words)

        return OCRResult(
            raw_text=raw_text,
            lines=lines,
            words=words,
            overall_confidence=overall_conf,
            engine=self.engine_name,
            metadata={"psm": self.psm, "oem": self.oem},
        )

    @staticmethod
    def _empty_result() -> OCRResult:
        return OCRResult(
            raw_text="", lines=[], words=[],
            overall_confidence=0.0, engine="tesseract",
            metadata={"error": "no_text_detected"},
        )
