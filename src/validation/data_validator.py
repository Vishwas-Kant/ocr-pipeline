"""
Validates and scores extracted document fields.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from loguru import logger


_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_PHONE_RE = re.compile(r"^\+?\d[\d\s\-().]{6,18}\d$")
_URL_RE   = re.compile(r"^https?://|^www\.")
_DATE_RE  = re.compile(
    r"\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}"
    r"|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2}"
)


@dataclass
class ValidationReport:
    is_valid: bool
    issues: list[str]
    confidence_score: float
    field_scores: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "is_valid": self.is_valid,
            "issues": self.issues,
            "confidence_score": round(self.confidence_score, 4),
            "field_scores": {k: round(v, 4) for k, v in self.field_scores.items()},
        }


class DataValidator:
    """
    Validates extracted fields and computes a composite confidence score.
    """

    def validate_advertisement(
        self,
        fields: dict[str, Any],
        ocr_confidence: float,
    ) -> ValidationReport:
        issues: list[str] = []
        field_scores: dict[str, float] = {}

        brand = fields.get("brand", "")
        if brand and isinstance(brand, str) and 1 < len(brand) <= 60:
            field_scores["brand"] = 1.0
        elif brand:
            field_scores["brand"] = 0.5
            issues.append("Brand name unusually long or short")
        else:
            field_scores["brand"] = 0.0
            issues.append("Brand not extracted")

        phones = fields.get("contact_phone") or []
        valid_phones = [p for p in phones if _PHONE_RE.match(p.replace(" ", "").replace("-", ""))]
        field_scores["contact_phone"] = (
            1.0 if valid_phones else (0.5 if phones else 0.0)
        )
        if phones and not valid_phones:
            issues.append(f"Phone numbers may be malformed: {phones}")

        emails = fields.get("contact_email") or []
        valid_emails = [e for e in emails if _EMAIL_RE.match(e)]
        field_scores["contact_email"] = (
            1.0 if valid_emails else (0.5 if emails else 0.0)
        )
        if emails and not valid_emails:
            issues.append(f"Email addresses may be malformed: {emails}")

        has_offer = bool(fields.get("offer") or fields.get("discount"))
        field_scores["offer"] = 1.0 if has_offer else 0.0

        field_scores["cta"] = 1.0 if fields.get("cta") else 0.0

        confidence = self._compute_confidence(
            field_scores=field_scores,
            ocr_confidence=ocr_confidence,
            weights={
                "brand": 0.25,
                "contact_phone": 0.15,
                "contact_email": 0.10,
                "offer": 0.30,
                "cta": 0.20,
            },
        )

        return ValidationReport(
            is_valid=confidence >= 0.3,
            issues=issues,
            confidence_score=confidence,
            field_scores=field_scores,
        )

    def validate_email(
        self,
        fields: dict[str, Any],
        ocr_confidence: float,
    ) -> ValidationReport:
        issues: list[str] = []
        field_scores: dict[str, float] = {}

        sender = fields.get("sender_email", "")
        if sender and _EMAIL_RE.match(sender):
            field_scores["sender_email"] = 1.0
        elif sender:
            field_scores["sender_email"] = 0.5
            issues.append(f"Sender email may be malformed: {sender}")
        else:
            field_scores["sender_email"] = 0.0
            issues.append("Sender email not extracted")

        subject = fields.get("subject", "")
        field_scores["subject"] = 1.0 if subject and 2 < len(subject) < 200 else 0.0
        if not subject:
            issues.append("Subject not extracted")
        valid_intents = {"inquiry", "complaint", "promotion", "notification", "spam", "request", "acknowledgment", "other"}
        intent = fields.get("intent", "")
        field_scores["intent"] = 1.0 if intent in valid_intents else 0.5
        if intent not in valid_intents:
            issues.append(f"Unexpected intent value: {intent}")

        date = fields.get("date_sent", "")
        field_scores["date_sent"] = 1.0 if date else 0.0

        body = fields.get("body_preview", "")
        field_scores["body_preview"] = (
            1.0 if len(body) > 50
            else (0.5 if body else 0.0)
        )

        confidence = self._compute_confidence(
            field_scores=field_scores,
            ocr_confidence=ocr_confidence,
            weights={
                "sender_email": 0.25,
                "subject":      0.25,
                "intent":       0.20,
                "date_sent":    0.15,
                "body_preview": 0.15,
            },
        )

        return ValidationReport(
            is_valid=confidence >= 0.3,
            issues=issues,
            confidence_score=confidence,
            field_scores=field_scores,
        )

    @staticmethod
    def _compute_confidence(
        field_scores: dict[str, float],
        ocr_confidence: float,
        weights: dict[str, float],
    ) -> float:
        field_conf = sum(
            field_scores.get(k, 0.0) * w for k, w in weights.items()
        )
        total_weights = sum(weights.values())
        if total_weights:
            field_conf /= total_weights

        return 0.70 * field_conf + 0.30 * ocr_confidence


data_validator = DataValidator()
