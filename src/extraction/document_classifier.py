"""
Classifies OCR text as 'advertisement' or 'email'.
Uses pre-computed NLP results from the unified SLM call when available.
"""

from __future__ import annotations

from dataclasses import dataclass
from loguru import logger
from src.extraction.nlp_service import nlp_service


@dataclass
class ClassificationResult:
    document_type: str
    ad_score: float
    email_score: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "document_type": self.document_type,
            "classification_confidence": round(self.confidence, 4),
        }


class DocumentClassifier:

    def classify_from_result(self, nlp_result: dict) -> ClassificationResult:
        """Use pre-computed classification from extract_all()."""
        doc_type = nlp_result.get("classification", "email")
        return ClassificationResult(
            document_type=doc_type,
            ad_score=1.0 if doc_type == "advertisement" else 0.0,
            email_score=1.0 if doc_type == "email" else 0.0,
            confidence=0.9,
        )

    def classify(self, text: str) -> ClassificationResult:
        """Fallback: triggers a full SLM call if no pre-computed result."""
        if not text.strip():
            return ClassificationResult("unknown", 0.0, 0.0, 0.0)
        try:
            doc_type = nlp_service.classify_document(text[:2000])
            return ClassificationResult(
                document_type=doc_type,
                ad_score=1.0 if doc_type == "advertisement" else 0.0,
                email_score=1.0 if doc_type == "email" else 0.0,
                confidence=0.9,
            )
        except Exception as e:
            logger.warning(f"Classification failed: {e}. Defaulting to unknown.")
            return ClassificationResult("unknown", 0.0, 0.0, 0.0)

document_classifier = DocumentClassifier()
