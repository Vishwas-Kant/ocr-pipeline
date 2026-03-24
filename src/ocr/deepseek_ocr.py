"""DeepSeek OCR (transformers) engine adapter."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config.settings import settings
from src.ocr.schemas import OCRLine, OCRResult


class DeepSeekOCREngine:
    engine_name = "deepseek_ocr"

    def __init__(self) -> None:
        self._initialized = False
        self._tokenizer = None
        self._model = None

    def ensure_initialized(self) -> None:
        if not self._initialized:
            self._initialize()
            self._initialized = True

    def _initialize(self) -> None:
        try:
            from transformers import AutoModel, AutoTokenizer
            import torch
        except ImportError as exc:
            raise ImportError(
                "transformers/torch are not installed for DeepSeek OCR. "
                "Run: pip install torch==2.6.0 transformers==4.46.3 tokenizers==0.20.3"
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(
            settings.deepseek_ocr_model,
            trust_remote_code=True,
        )

        # CPU-safe setup: avoid CUDA/flash-attn specific path.
        self._model = AutoModel.from_pretrained(
            settings.deepseek_ocr_model,
            trust_remote_code=True,
            use_safetensors=True,
        )
        self._model = self._model.eval().to("cpu")

        logger.info(
            "DeepSeek OCR initialised "
            f"(model={settings.deepseek_ocr_model}, backend=transformers, device=cpu)"
        )

    @staticmethod
    def _to_rgb_uint8(image: np.ndarray) -> np.ndarray:
        image_in = image
        if image_in.ndim == 2:
            image_in = np.stack([image_in, image_in, image_in], axis=-1)
        elif image_in.ndim == 3 and image_in.shape[2] == 1:
            image_in = np.repeat(image_in, 3, axis=2)

        if image_in.dtype != np.uint8:
            img_float = image_in.astype(np.float32, copy=False)
            if float(img_float.max()) <= 1.0:
                img_float *= 255.0
            image_in = np.clip(img_float, 0, 255).astype(np.uint8)

        return np.ascontiguousarray(image_in)

    @staticmethod
    def _extract_text_from_infer_result(result: object) -> str:
        if isinstance(result, str):
            return result.strip()
        if isinstance(result, dict):
            for key in ("text", "output", "response", "result", "markdown"):
                value = result.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return str(result).strip()

    def run(self, image: str | np.ndarray) -> OCRResult:
        self.ensure_initialized()

        image_rgb = self._to_rgb_uint8(image) if isinstance(image, np.ndarray) else None
        temp_output = settings.output_dir / "deepseek_ocr"
        temp_output.mkdir(parents=True, exist_ok=True)

        @retry(
            stop=stop_after_attempt(settings.retry_max_attempts),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type((RuntimeError, OSError)),
            reraise=True,
        )
        def _do_infer() -> object:
            if isinstance(image, str):
                return self._model.infer(
                    self._tokenizer,
                    prompt=settings.deepseek_ocr_prompt,
                    image_file=image,
                    output_path=str(temp_output),
                    base_size=settings.deepseek_ocr_base_size,
                    image_size=settings.deepseek_ocr_image_size,
                    crop_mode=settings.deepseek_ocr_crop_mode,
                    test_compress=settings.deepseek_ocr_test_compress,
                    save_results=settings.deepseek_ocr_save_results,
                )
            
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                img_path = Path(tmp.name)
            try:
                Image.fromarray(image_rgb).save(img_path)
                return self._model.infer(
                    self._tokenizer,
                    prompt=settings.deepseek_ocr_prompt,
                    image_file=str(img_path),
                    output_path=str(temp_output),
                    base_size=settings.deepseek_ocr_base_size,
                    image_size=settings.deepseek_ocr_image_size,
                    crop_mode=settings.deepseek_ocr_crop_mode,
                    test_compress=settings.deepseek_ocr_test_compress,
                    save_results=settings.deepseek_ocr_save_results,
                )
            finally:
                try:
                    img_path.unlink(missing_ok=True)
                except Exception:
                    pass

        try:
            infer_result = _do_infer()
            text = self._extract_text_from_infer_result(infer_result)
        except Exception as exc:
            logger.error(f"DeepSeek OCR inference error: {exc}")
            return self._empty_result(error=str(exc))

        if not text:
            return self._empty_result()

        lines = [
            OCRLine(text=line.strip(), confidence=1.0, words=[], bbox=None)
            for line in text.splitlines()
            if line.strip()
        ]

        return OCRResult(
            raw_text=text,
            lines=lines,
            words=[],
            overall_confidence=1.0,
            engine=self.engine_name,
            metadata={"model": settings.deepseek_ocr_model, "backend": "transformers"},
        )

    @staticmethod
    def _empty_result(error: str | None = None) -> OCRResult:
        return OCRResult(
            raw_text="",
            lines=[],
            words=[],
            overall_confidence=0.0,
            engine="deepseek_ocr",
            metadata={"error": error or "no_text_detected"},
        )
