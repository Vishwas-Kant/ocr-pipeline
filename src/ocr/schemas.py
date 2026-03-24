"""
Core data structures for OCR engine outputs.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class OCRWord:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass
class OCRLine:
    text: str
    confidence: float
    words: list[OCRWord] = field(default_factory=list)
    bbox: tuple[int, int, int, int] | None = None


@dataclass
class OCRResult:
    raw_text: str
    lines: list[OCRLine]
    words: list[OCRWord]
    overall_confidence: float
    engine: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_reliable(self) -> bool:
        return self.overall_confidence >= 0.5

    def to_dict(self) -> dict:
        return {
            "raw_text": self.raw_text,
            "overall_confidence": round(self.overall_confidence, 4),
            "engine": self.engine,
            "line_count": len(self.lines),
            "word_count": len(self.words),
            "metadata": self.metadata,
        }
