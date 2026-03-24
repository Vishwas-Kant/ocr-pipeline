"""
Tools for measuring OCR accuracy and extraction quality.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any
import numpy as np
from loguru import logger


def _edit_distance(a: str, b: str) -> int:
    """Optimized DP Levenshtein distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            curr[j] = prev[j - 1] if ca == cb else min(prev[j], curr[j - 1], prev[j - 1]) + 1
        prev = curr
    return prev[-1]


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


@dataclass
class OCRMetrics:
    cer: float              # Character Error Rate (0=perfect, 1=worst)
    wer: float              # Word Error Rate
    bleu_1: float           # BLEU-1 (unigram precision)
    bleu_2: float           # BLEU-2
    char_accuracy: float    # 1 - CER
    word_accuracy: float    # 1 - WER

    def to_dict(self) -> dict:
        return {
            "character_error_rate": round(self.cer, 4),
            "word_error_rate": round(self.wer, 4),
            "bleu_1": round(self.bleu_1, 4),
            "bleu_2": round(self.bleu_2, 4),
            "char_accuracy": round(self.char_accuracy, 4),
            "word_accuracy": round(self.word_accuracy, 4),
        }


@dataclass
class ExtractionMetrics:
    field_coverage: float       # % of expected fields that are non-empty
    validation_pass_rate: float # % of docs that pass validation
    avg_confidence: float
    low_confidence_pct: float   # % below 0.4
    error_rate: float           # % of docs with any error

    def to_dict(self) -> dict:
        return {
            "field_coverage": round(self.field_coverage, 4),
            "validation_pass_rate": round(self.validation_pass_rate, 4),
            "avg_confidence": round(self.avg_confidence, 4),
            "low_confidence_pct": round(self.low_confidence_pct, 4),
            "error_rate": round(self.error_rate, 4),
        }


class OCREvaluator:

    AD_FIELDS = {"brand", "offer", "discount", "contact_phone", "cta", "tagline"}
    EMAIL_FIELDS = {"sender_email", "subject", "intent", "sentiment", "body_preview"}

    def evaluate_ocr(
        self, hypothesis: str, reference: str
    ) -> OCRMetrics:

        hyp = hypothesis.strip()
        ref = reference.strip()

        cer = _edit_distance(hyp, ref) / max(len(ref), 1)
        cer = min(cer, 1.0)

        hyp_words = hyp.lower().split()
        ref_words = ref.lower().split()
        wer = _edit_distance(hyp_words, ref_words) / max(len(ref_words), 1)
        wer = min(wer, 1.0)

        bleu_1 = self._bleu(hyp_words, ref_words, n=1)
        bleu_2 = self._bleu(hyp_words, ref_words, n=2)

        return OCRMetrics(
            cer=cer,
            wer=wer,
            bleu_1=bleu_1,
            bleu_2=bleu_2,
            char_accuracy=1.0 - cer,
            word_accuracy=1.0 - wer,
        )

    @staticmethod
    def _bleu(hyp: list[str], ref: list[str], n: int) -> float:
        """Simplified corpus BLEU-n (precision only)."""
        if len(hyp) < n or len(ref) < n:
            return 0.0
        hyp_ngrams = _ngrams(hyp, n)
        ref_ngrams = _ngrams(ref, n)
        clipped = sum(min(hyp_ngrams[ng], ref_ngrams.get(ng, 0)) for ng in hyp_ngrams)
        total = sum(hyp_ngrams.values())
        return clipped / total if total else 0.0

    def evaluate_intrinsic(self, result: dict[str, Any]) -> dict[str, Any]:

        doc_type = result.get("document_type", "unknown")
        entities = result.get("entities", {})
        confidence = result.get("confidence_score", 0.0)
        ocr_conf = result.get("ocr_confidence", 0.0)

        if doc_type == "advertisement":
            expected = self.AD_FIELDS
        elif doc_type == "email":
            expected = self.EMAIL_FIELDS
        else:
            expected = set()

        filled = sum(
            1 for f in expected
            if entities.get(f) not in (None, "", [], {})
        )
        coverage = filled / len(expected) if expected else 0.0

        return {
            "document_type": doc_type,
            "confidence_score": round(confidence, 4),
            "ocr_confidence": round(ocr_conf, 4),
            "field_coverage": round(coverage, 4),
            "fields_expected": len(expected),
            "fields_filled": filled,
            "validation_passed": result.get("validation", {}).get("is_valid", False),
            "has_errors": bool(result.get("errors")),
            "quality_tier": self._quality_tier(confidence, coverage),
        }

    @staticmethod
    def _quality_tier(confidence: float, coverage: float) -> str:
        score = 0.5 * confidence + 0.5 * coverage
        if score >= 0.75:
            return "HIGH"
        if score >= 0.45:
            return "MEDIUM"
        return "LOW"

    def evaluate_batch(
        self, results: list[dict[str, Any]]
    ) -> ExtractionMetrics:

        if not results:
            return ExtractionMetrics(0, 0, 0, 0, 0)

        intrinsics = [self.evaluate_intrinsic(r) for r in results]
        n = len(intrinsics)

        coverages = [m["field_coverage"] for m in intrinsics]
        confs = [m["confidence_score"] for m in intrinsics]
        passed = sum(1 for m in intrinsics if m["validation_passed"])
        errors = sum(1 for m in intrinsics if m["has_errors"])
        low_conf = sum(1 for c in confs if c < 0.4)

        return ExtractionMetrics(
            field_coverage=float(np.mean(coverages)),
            validation_pass_rate=passed / n,
            avg_confidence=float(np.mean(confs)),
            low_confidence_pct=low_conf / n,
            error_rate=errors / n,
        )

    def print_report(self, results: list[dict[str, Any]]) -> None:
        metrics = self.evaluate_batch(results)
        print("\n" + "=" * 55)
        print("EXTRACTION EVALUATION REPORT")
        print("=" * 55)
        print(f"Documents evaluated     : {len(results)}")
        print(f"Field coverage (avg)    : {metrics.field_coverage:.1%}")
        print(f"Validation pass rate    : {metrics.validation_pass_rate:.1%}")
        print(f"Avg confidence score    : {metrics.avg_confidence:.3f}")
        print(f"Low-confidence (<40%)   : {metrics.low_confidence_pct:.1%}")
        print(f"Error rate              : {metrics.error_rate:.1%}")
        print("=" * 55 + "\n")


evaluator = OCREvaluator()
