"""
Extracts structured fields from scanned advertisement images.
Accepts pre-computed NLP results to avoid redundant SLM calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

from loguru import logger
from src.extraction.nlp_service import nlp_service
from src.utils.text_cleaner import (
    extract_emails_from_text,
    extract_phones_from_text,
    extract_prices_from_text,
    extract_urls_from_text,
    extract_dates_from_text,
)


CTA_PATTERNS = re.compile(
    r"\b("
    # Purchase / order
    r"buy now|order now|order today|shop now|shop today|add to cart|checkout|"
    r"get yours|grab yours|grab it|get it now|get started|start now|"
    # Contact / visit
    r"call now|call today|call us|contact us|visit us|visit today|walk[- ]?in|"
    r"reach out|enquire now|inquire now|write to us|"
    # Urgency / scarcity
    r"limited time|limited stock|limited offer|while supplies last|while stocks last|"
    r"hurry|act now|act fast|act today|last chance|final sale|ending soon|"
    r"don'?t miss|don'?t wait|only \d+ left|selling fast|going fast|"
    # Deals / offers
    r"exclusive|free shipping|free delivery|free trial|free sample|no cost|"
    r"try free|risk[- ]?free|money[- ]?back|satisfaction guaranteed|"
    # Sign-up / digital
    r"subscribe|sign up|sign[- ]?up|register|join now|join today|join free|"
    r"download|download now|install|claim|redeem|activate|unlock|"
    r"book now|book today|reserve|pre[- ]?order|pre[- ]?book|"
    # Social / sharing
    r"follow us|like us|share now|tag a friend|spread the word|tell a friend|"
    r"learn more|find out more|discover|explore|see details|view offer|"
    r"apply now|apply today|enroll|enrol"
    r")\b",
    re.IGNORECASE,
)

BRAND_INDICATORS = re.compile(
    r"(?:"
    r"(?:^|\n)(?:by |from |brand[:\s]+|presented by\s+|brought to you by\s+|"
    r"powered by\s+|sponsored by\s+|a product of\s+|manufactured by\s+)"
    r"([A-Z][A-Za-z0-9\s&\.'\-]+)"
    r"|"
    # Catch trademarked brand names (e.g., "Nike®", "Apple™")
    r"\b([A-Z][A-Za-z0-9]+(?:\s[A-Z][A-Za-z0-9]+){0,3})\s?[®™©]"
    r")",
    re.MULTILINE,
)

DISCOUNT_PATTERNS = re.compile(
    r"("
    # Percentage off
    r"\d+\s?%\s?(?:off|discount|savings?|cashback|cash\s?back|rebate)"
    r"|up to \d+\s?%\s?(?:off|discount|savings?)"
    r"|flat \d+\s?%\s?(?:off|discount)?"
    r"|extra \d+\s?%\s?off"
    # Dollar/currency off
    r"|(?:save|flat|get)\s+[\$€£₹¥]?\s?\d+(?:[,.]\d+)?\s?(?:off)?"
    r"|[\$€£₹¥]\s?\d+(?:[,.]\d+)?\s+off"
    # BOGO / bundle deals
    r"|buy \d+\s+get \d+\s+(?:free|half[- ]?price)"
    r"|b[\d]g[\d](?:\s?free)?"
    r"|buy one get one(?:\s+free)?"
    # Flat/fixed discounts
    r"|half[- ]?price"
    r"|\d+[- ]?for[- ]?\d+"
    r"|clearance"
    r"|doorbuster"
    r"|flash sale"
    # Coupon/promo codes
    r"|(?:coupon|promo|code|voucher)[:\s]+[A-Z0-9]{3,15}"
    r"|use code\s+[A-Z0-9]{3,15}"
    r")",
    re.IGNORECASE,
)

TAGLINE_HEURISTIC = re.compile(
    # Catches declarative and exclamatory taglines, plus question-style hooks
    r"^([A-Z][^\n]{8,80}[.!?])$",
    re.MULTILINE,
)


@dataclass
class AdvertisementFields:
    brand: str = ""
    product: str = ""
    tagline: str = ""
    offer: str = ""
    discount: list[str] = field(default_factory=list)
    price: list[str] = field(default_factory=list)
    contact_phone: list[str] = field(default_factory=list)
    contact_email: list[str] = field(default_factory=list)
    website: list[str] = field(default_factory=list)
    address: str = ""
    cta: list[str] = field(default_factory=list)
    valid_until: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    summary: str = ""
    sentiment: str = ""
    raw_entities: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdvertisementExtractor:
    """
    Multi-strategy extractor incorporating fast heuristics and Transformers.
    Accepts pre-computed nlp_result to avoid redundant SLM calls.
    """

    def extract(self, text: str, nlp_result: Optional[dict] = None) -> AdvertisementFields:
        fields = AdvertisementFields()

        if not text.strip():
            return fields

        fields.contact_phone = extract_phones_from_text(text)
        fields.contact_email = extract_emails_from_text(text)
        fields.website        = extract_urls_from_text(text)
        fields.price          = extract_prices_from_text(text)
        fields.valid_until    = extract_dates_from_text(text)

        fields.discount = [m.strip() for m in DISCOUNT_PATTERNS.findall(text)]
        fields.cta = list({m.strip().lower() for m in CTA_PATTERNS.findall(text)})

        if fields.discount:
            fields.offer = fields.discount[0]

        # Use pre-computed NLP results if available (from single SLM call)
        if nlp_result:
            raw_ents = nlp_result.get("entities", {})
            fields.raw_entities = raw_ents
            fields.summary = nlp_result.get("summary", "")
            fields.sentiment = nlp_result.get("sentiment", "")
        else:
            raw_ents = nlp_service.extract_entities(text)
            fields.raw_entities = raw_ents
            fields.summary = nlp_service.summarize(text)
            fields.sentiment = nlp_service.analyze_sentiment(text)

        if not fields.brand and raw_ents.get("ORG"):
            fields.brand = raw_ents["ORG"][0]
        if not fields.product and raw_ents.get("PRODUCT"):
            fields.product = raw_ents["PRODUCT"][0]
        if not fields.address and raw_ents.get("GPE"):
            fields.address = ", ".join(raw_ents["GPE"][:3])

        fields = self._apply_heuristics(text, fields)
        fields.keywords = self._extract_keywords(text)

        return fields

    def _apply_heuristics(self, text: str, fields: AdvertisementFields) -> AdvertisementFields:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        if not fields.brand:
            for ln in lines[:5]:
                if ln.isupper() and 2 <= len(ln.split()) <= 6:
                    fields.brand = ln.title()
                    break

        if not fields.tagline:
            matches = TAGLINE_HEURISTIC.findall(text)
            if matches:
                fields.tagline = matches[0].strip()
        if not fields.brand:
            m = BRAND_INDICATORS.search(text)
            if m:
                fields.brand = m.group(1).strip()

        return fields

    @staticmethod
    def _extract_keywords(text: str, top_n: int = 10) -> list[str]:
        from collections import Counter
        stop_words = {
            "the", "a", "an", "is", "are", "was", "and", "or", "for",
            "in", "on", "at", "to", "of", "with", "from", "by", "be",
            "this", "that", "it", "we", "our", "you", "your",
        }
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        counter = Counter(w for w in words if w not in stop_words)
        return [w for w, _ in counter.most_common(top_n)]

advertisement_extractor = AdvertisementExtractor()
