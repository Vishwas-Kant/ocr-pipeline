"""
src/utils/text_cleaner.py
──────────────────────────
Post-OCR text cleaning pipeline.

OCR engines introduce common artefacts:
  • Mis-recognised characters (0/O, 1/l/I, rn/m)
  • Broken ligatures, stray punctuation
  • Unicode mojibake
  • Inconsistent whitespace / line-breaks
  • Hyphenated word splits across lines
"""

from __future__ import annotations

import re
import unicodedata

import ftfy
from loguru import logger


_OCR_CORRECTIONS: dict[str, str] = {
    r"\b0(?=[a-zA-Z])": "O",
    r"(?<=[a-zA-Z])0\b": "o",
    r"\bl(?=[A-Z])": "I",
    r"[|]{2,}": "",
    r"[_]{3,}": "",
    r"[=]{3,}": "",
}

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_MULTI_SPACE   = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_HYPHEN_WRAP   = re.compile(r"(\w)-\n(\w)")
_LINE_NOISE    = re.compile(r"^[\.\-_|]{3,}$", re.MULTILINE)


class TextCleaner:
    """
    Stateless text cleaning pipeline.
    """

    def clean(self, text: str) -> str:
        if not text:
            return ""

        text = ftfy.fix_text(text)
        text = unicodedata.normalize("NFC", text)
        text = _CONTROL_CHARS.sub("", text)
        text = _HYPHEN_WRAP.sub(r"\1\2", text)
        text = _LINE_NOISE.sub("", text)
        for pattern, replacement in _OCR_CORRECTIONS.items():
            text = re.sub(pattern, replacement, text)
        text = _MULTI_SPACE.sub(" ", text)
        text = _MULTI_NEWLINE.sub("\n\n", text)
        lines = [ln.strip() for ln in text.splitlines()]
        text = "\n".join(lines).strip()

        return text

    def clean_batch(self, texts: list[str]) -> list[str]:
        return [self.clean(t) for t in texts]


def extract_emails_from_text(text: str) -> list[str]:
    pattern = re.compile(
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
    )
    return list(set(pattern.findall(text)))


def extract_phones_from_text(text: str) -> list[str]:
    pattern = re.compile(
        r"(?:\+?\d{1,3}[\s\-.])?(?:\(?\d{2,4}\)?[\s\-.]?){2,4}\d{3,4}"
    )
    candidates = pattern.findall(text)
    return [p.strip() for p in candidates if len(re.sub(r"\D", "", p)) >= 7]


def extract_urls_from_text(text: str) -> list[str]:
    pattern = re.compile(
        r"https?://[^\s/$.?#].[^\s]*|www\.[^\s/$.?#].[^\s]*"
    )
    return list(set(pattern.findall(text)))


def extract_prices_from_text(text: str) -> list[str]:
    pattern = re.compile(
        r"(?:[$€£₹¥])\s?\d+(?:[,.\d]*)|\b\d+(?:\.\d+)?\s?(?:USD|EUR|GBP|INR|off)\b"
        r"|\b\d+\s?%\s?(?:off|discount|sale)\b",
        re.IGNORECASE,
    )
    return list(set(pattern.findall(text)))


def extract_dates_from_text(text: str) -> list[str]:
    pattern = re.compile(
        r"\b(?:\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}"
        r"|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2}"
        r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}"
        r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})\b",
        re.IGNORECASE,
    )
    return list(set(pattern.findall(text)))


text_cleaner = TextCleaner()
