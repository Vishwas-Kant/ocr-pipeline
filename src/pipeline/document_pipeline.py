"""
End-to-end orchestration pipeline for a single document.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from config.settings import settings
from src.extraction.advertisement_extractor import advertisement_extractor
from src.extraction.document_classifier import document_classifier
from src.extraction.email_extractor import email_extractor
from src.extraction.llm_extractor import llm_extractor
from src.extraction.nlp_service import nlp_service
from src.preprocessing.image_processor import preprocessor

def _get_ocr_engine():
    engine_name = settings.ocr_engine
    if engine_name == "tesseract":
        from src.ocr.tesseract_ocr import TesseractOCREngine
        return TesseractOCREngine(
            lang="eng" if settings.ocr_lang == "en" else settings.ocr_lang,
            use_gpu=settings.ocr_use_gpu
        )
    elif engine_name == "easyocr":
        from src.ocr.easyocr_engine import EasyOCREngine
        return EasyOCREngine(lang=settings.ocr_lang, use_gpu=settings.ocr_use_gpu)
    elif engine_name == "deepseek_ocr":
        from src.ocr.deepseek_ocr import DeepSeekOCREngine
        return DeepSeekOCREngine()
    
    from src.ocr.paddle_ocr import PaddleOCREngine
    return PaddleOCREngine(lang=settings.ocr_lang, use_gpu=settings.ocr_use_gpu)

ocr_runner = _get_ocr_engine()
from src.utils.text_cleaner import text_cleaner
from src.validation.data_validator import data_validator


class DocumentResult:
    """Structured result for a single processed document."""

    def __init__(
        self,
        document_id: str,
        file_path: str,
        document_type: str,
        entities: dict[str, Any],
        confidence_score: float,
        ocr_confidence: float,
        classification_confidence: float,
        validation: dict,
        quality_report: dict,
        raw_text: str,
        processing_time_ms: float,
        engine_used: str,
        errors: list[str],
    ) -> None:
        self.document_id = document_id
        self.file_path = file_path
        self.document_type = document_type
        self.entities = entities
        self.confidence_score = confidence_score
        self.ocr_confidence = ocr_confidence
        self.classification_confidence = classification_confidence
        self.validation = validation
        self.quality_report = quality_report
        self.raw_text = raw_text
        self.processing_time_ms = processing_time_ms
        self.engine_used = engine_used
        self.errors = errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "file_path": self.file_path,
            "document_type": self.document_type,
            "entities": self.entities,
            "confidence_score": round(self.confidence_score, 4),
            "ocr_confidence": round(self.ocr_confidence, 4),
            "classification_confidence": round(self.classification_confidence, 4),
            "validation": self.validation,
            "quality_report": self.quality_report,
            "raw_text": self.raw_text,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "engine_used": self.engine_used,
            "errors": self.errors,
        }


class DocumentPipeline:
    """
    Stateless pipeline that processes one document image at a time.
    """

    def process_file(self, file_path: Path, custom_ocr_engine=None) -> DocumentResult:
        doc_id = str(uuid.uuid4())
        errors: list[str] = []
        start_time = time.perf_counter()

        logger.info(f"[{doc_id}] Processing: {file_path.name}")

        extension = file_path.suffix.lower()
        native_text = ""
        is_native_text = False
        temp_img_path = file_path

        if extension == ".pdf":
            try:
                import fitz
                doc = fitz.open(file_path)
                for page in doc:
                    native_text += page.get_text() + "\n"
                doc.close()
                if native_text.strip():
                    is_native_text = True
                else:
                    from pdf2image import convert_from_path
                    import numpy as np
                    images = convert_from_path(file_path)
                    if images:
                        temp_img_path = [np.array(img) for img in images]
            except Exception as e:
                logger.warning(f"Native PDF extraction failed: {e}")
        elif extension == ".docx":
            try:
                import docx
                doc = docx.Document(file_path)
                native_text = "\n".join([para.text for para in doc.paragraphs]).strip()
                if native_text:
                    is_native_text = True
            except Exception as e:
                logger.warning(f"Native DOCX extraction failed: {e}")

        quality_report = None
        if is_native_text:
            raw_text = native_text.strip()
            ocr_confidence = 1.0
            engine_used = "native_extractor"
        else:
            images_to_process = temp_img_path if isinstance(temp_img_path, list) else [temp_img_path]
            raw_texts = []
            ocr_confidences = []
            engine_used = "none"

            for img_arr in images_to_process:
                try:
                    processed_img, q_report = preprocessor.process(img_arr)
                    if q_report:
                        quality_report = q_report
                except Exception as exc:
                    logger.error(f"[{doc_id}] Preprocessing failed on a page: {exc}")
                    errors.append(f"Preprocessing error: {exc}")
                    continue

                if processed_img is None:
                    continue

                try:
                    runner = custom_ocr_engine if custom_ocr_engine else ocr_runner
                    res = runner.run(processed_img)
                    if res and res.raw_text.strip():
                        raw_texts.append(res.raw_text.strip())
                        ocr_confidences.append(res.overall_confidence)
                        engine_used = res.engine
                except Exception as exc:
                    errors.append(f"OCR failed on a page: {exc}")
                    logger.error(f"[{doc_id}] OCR error: {exc}")

            if not raw_texts:
                logger.warning(f"[{doc_id}] No text extracted. Image may be blank or too noisy.")
                errors.append("No text extracted from image")

            raw_text = "\n".join(raw_texts)
            ocr_confidence = sum(ocr_confidences) / len(ocr_confidences) if ocr_confidences else 0.0

        clean_text = text_cleaner.clean(raw_text)

        # 🔥 Single SLM call for all NLP tasks (summary, sentiment, NER)
        nlp_result = nlp_service.extract_all(clean_text)
        # nlp_result = {
        #     "summary": "",
        #     "sentiment": "neutral",
        #     "entities": {"PERSON": [], "ORG": [], "GPE": [], "PRODUCT": []}
        # }

        doc_type = "email" if "email" in str(file_path).lower() else "advertisement"
        logger.debug(
            f"[{doc_id}] Classified as '{doc_type}' by {str(file_path).lower()}"
        )

        try:
            if doc_type == "advertisement":
                fields_obj = advertisement_extractor.extract(clean_text, nlp_result=nlp_result)
                entities = fields_obj.to_dict()
            elif doc_type == "email":
                fields_obj = email_extractor.extract(clean_text, nlp_result=nlp_result)
                entities = fields_obj.to_dict()
            else:
                ad_fields = advertisement_extractor.extract(clean_text, nlp_result=nlp_result).to_dict()
                em_fields = email_extractor.extract(clean_text, nlp_result=nlp_result).to_dict()
                entities = {"advertisement_fields": ad_fields, "email_fields": em_fields}
        except Exception as exc:
            errors.append(f"Extraction failed: {exc}")
            logger.error(f"[{doc_id}] Extraction error: {exc}")
            entities = {}

        if settings.enable_llm_extraction and llm_extractor.is_available():
            try:
                if doc_type == "advertisement":
                    entities = llm_extractor.enhance_advertisement(clean_text, entities)
                elif doc_type == "email":
                    entities = llm_extractor.enhance_email(clean_text, entities)
                logger.debug(f"[{doc_id}] LLM enhancement applied")
            except Exception as exc:
                errors.append(f"LLM enhancement failed: {exc}")
                logger.warning(f"[{doc_id}] LLM error (non-fatal): {exc}")

        try:
            if doc_type == "advertisement":
                val_report = data_validator.validate_advertisement(entities, ocr_confidence)
            elif doc_type == "email":
                val_report = data_validator.validate_email(entities, ocr_confidence)
            else:
                from src.validation.data_validator import ValidationReport
                val_report = ValidationReport(
                    is_valid=bool(clean_text),
                    issues=["Unknown document type"],
                    confidence_score=0.3,
                    field_scores={},
                )
        except Exception as exc:
            errors.append(f"Validation failed: {exc}")
            from src.validation.data_validator import ValidationReport
            val_report = ValidationReport(is_valid=False, issues=[str(exc)],
                                          confidence_score=0.0, field_scores={})

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            f"[{doc_id}] Done in {elapsed_ms:.0f}ms | "
            f"type={doc_type} | conf={val_report.confidence_score:.2f}"
        )

        return DocumentResult(
            document_id=doc_id,
            file_path=str(file_path),
            document_type=doc_type,
            entities=entities,
            confidence_score=val_report.confidence_score,
            ocr_confidence=ocr_confidence,
            classification_confidence=1.0,
            validation=val_report.to_dict(),
            quality_report=quality_report.to_dict() if quality_report else {},
            raw_text=clean_text,
            processing_time_ms=elapsed_ms,
            engine_used=engine_used,
            errors=errors,
        )

    def process_batch(
        self,
        file_paths: list[Path],
        progress_callback=None,
        custom_ocr_engine=None,
    ) -> list[DocumentResult]:
        results = []
        total = len(file_paths)

        for i, path in enumerate(file_paths):
            try:
                result = self.process_file(path, custom_ocr_engine=custom_ocr_engine)
                results.append(result)
            except Exception as exc:
                logger.error(f"Pipeline failed for {path}: {exc}")
                results.append(self._error_result("N/A", str(path), str(exc)))

            if progress_callback:
                progress_callback(i + 1, total)

        return results

    @staticmethod
    def _error_result(doc_id: str, file_path: str, error: str) -> DocumentResult:
        return DocumentResult(
            document_id=doc_id,
            file_path=file_path,
            document_type="unknown",
            entities={},
            confidence_score=0.0,
            ocr_confidence=0.0,
            classification_confidence=0.0,
            validation={"is_valid": False, "issues": [error]},
            quality_report={},
            raw_text="",
            processing_time_ms=0.0,
            engine_used="none",
            errors=[error],
        )

pipeline = DocumentPipeline()
