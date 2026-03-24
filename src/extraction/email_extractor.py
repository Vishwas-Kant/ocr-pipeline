"""
Extracts structured fields from scanned email images.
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
    extract_dates_from_text,
)


_FROM_RE   = re.compile(r"(?:^|\n)From[:\s]+(.+?)(?:\n|$)", re.IGNORECASE)
_TO_RE     = re.compile(r"(?:^|\n)To[:\s]+(.+?)(?:\n|$)", re.IGNORECASE)
_CC_RE     = re.compile(r"(?:^|\n)CC[:\s]+(.+?)(?:\n|$)", re.IGNORECASE)
_SUBJECT_RE = re.compile(r"(?:^|\n)Subject[:\s]+(.+?)(?:\n|$)", re.IGNORECASE)
_DATE_RE   = re.compile(r"(?:^|\n)Date[:\s]+(.+?)(?:\n|$)", re.IGNORECASE)
_REPLY_RE  = re.compile(r"(?:^|\n)Reply-To[:\s]+(.+?)(?:\n|$)", re.IGNORECASE)

_INTENT_MAP: dict[str, list[str]] = {
    "inquiry": [
        "please let me know", "could you", "can you", "i have a question",
        "kindly inform", "would like to know", "request information",
        "i was wondering", "i'd like to ask", "seeking clarification",
        "need more details", "could you clarify", "looking for information",
        "any update on", "what is the status", "follow up", "following up",
        "checking in", "wanted to check", "quick question",
    ],
    "complaint": [
        "not satisfied", "disappointed", "issue with", "problem with",
        "complaint", "unacceptable", "refund", "not working", "broken",
        "poor service", "terrible", "worst", "horrible", "frustrated",
        "disgusted", "appalling", "outrageous", "dissatisfied", "defective",
        "damaged", "faulty", "malfunctioning", "unresolved", "still waiting",
        "escalate", "escalation", "compensation", "sue", "legal action",
        "consumer rights", "better business bureau", "trading standards",
    ],
    "promotion": [
        "sale", "offer", "discount", "% off", "limited time", "deal",
        "special price", "free", "exclusive", "buy now", "promo",
        "coupon", "voucher", "clearance", "flash sale", "doorbuster",
        "bundle", "save big", "best price", "lowest price", "cashback",
        "reward", "loyalty", "earn points", "redeem", "giveaway",
    ],
    "notification": [
        "please note", "we are writing", "this is to inform",
        "update on", "reminder", "your account", "scheduled",
        "important notice", "policy change", "terms of service",
        "maintenance", "downtime", "system update", "migration",
        "effective immediately", "starting from", "as of", "be advised",
        "for your information", "fyi", "heads up", "please be aware",
    ],
    "spam": [
        "click here", "you have won", "congratulations", "act now",
        "earn money", "work from home", "make $", "guaranteed",
        "no obligation", "risk free", "double your", "million dollar",
        "nigerian", "prince", "inheritance", "lottery", "selected winner",
        "claim your prize", "wire transfer", "cryptocurrency opportunity",
        "unsubscribe", "opt out", "bulk email", "mass mailing",
    ],
    "request": [
        "i need", "we need", "we require", "requesting", "please send",
        "please provide", "please share", "looking for", "in need of",
        "require your assistance", "would appreciate", "grateful if",
        "please arrange", "please schedule", "please set up",
    ],
    "acknowledgment": [
        "thank you", "thanks for", "received", "acknowledged",
        "noted", "will do", "understood", "confirmed", "approved",
        "looks good", "lgtm", "sounds good", "perfect", "great",
    ],
}

_URGENCY_HIGH = re.compile(
    r"\b("
    r"urgent|asap|immediately|critical|emergency|deadline|"
    r"by eod|by end of day|by end of business|by cob|by close of business|"
    r"time[- ]?sensitive|high priority|highest priority|top priority|"
    r"as soon as possible|right away|without delay|at the earliest|"
    r"needs immediate|requires immediate|action required|response required|"
    r"overdue|past due|final notice|final warning|last reminder|"
    r"do not delay|cannot wait|before \d+|by \d+\s?(?:am|pm|:\d+)|"
    r"today|tonight|this morning|this afternoon|within \d+ hours?"
    r")\b",
    re.IGNORECASE,
)
_URGENCY_LOW = re.compile(
    r"\b("
    r"whenever you can|no rush|low priority|when possible|at your convenience|"
    r"no hurry|take your time|when you get a chance|whenever convenient|"
    r"not urgent|non[- ]?urgent|whenever you're free|no pressure|"
    r"at your leisure|in your own time|when you have a moment|"
    r"no immediate rush|sometime this week|sometime next week|"
    r"fyi only|for your information only|just an fyi|no action needed|"
    r"no action required|for reference|for your records"
    r")\b",
    re.IGNORECASE,
)

_ACTION_RE = re.compile(
    r"(?:"
    r"please|kindly|could you|would you|can you|will you|"
    r"i(?:'d| would) (?:like|need|want) you to|"
    r"make sure to|be sure to|don'?t forget to|"
    r"ensure that|ensure you|remember to|"
    r"i need you to|we need you to|you(?:'ll| will) need to|"
    r"go ahead and|i(?:'d| would) appreciate if you"
    r")\s+([^.!?\n]{5,120})[.!?]?",
    re.IGNORECASE,
)
_ATTACHMENT_RE = re.compile(
    r"(?:"
    r"attached|attachment|attachments|enclosed|enclosure|"
    r"see attached|find attached|please find attached|pfa|"
    r"attaching|i(?:'ve| have) attached|herewith|hereby|"
    r"included (?:below|herein|herewith)|"
    r"refer(?:ring)? to the (?:attached|enclosed)|"
    r"sending (?:you |this |the )?(?:file|document|report|spreadsheet|presentation)|"
    # Inline file references
    r"(?:the |this |my )?(?:file|document|report|invoice|receipt|contract|agreement|"
    r"proposal|spreadsheet|presentation|form|certificate|resume|cv)"
    r"\s+(?:is |has been )?(?:attached|enclosed|included)"
    r")\s*"
    r"(?:is\s+|are\s+)?([^.!\n]{3,80})?",
    re.IGNORECASE,
)


@dataclass
class EmailFields:
    sender_name: str = ""
    sender_email: str = ""
    recipient_name: list[str] = field(default_factory=list)
    recipient_email: list[str] = field(default_factory=list)
    cc_name: list[str] = field(default_factory=list)
    cc_email: list[str] = field(default_factory=list)
    reply_to: str = ""
    subject: str = ""
    date_sent: str = ""
    summary: str = ""
    body_preview: str = ""
    intent: str = "other"
    sentiment: str = "neutral"
    urgency: str = "medium"
    key_entities: dict[str, list[str]] = field(default_factory=dict)
    action_items: list[str] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    mentioned_dates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EmailExtractor:
    """
    Extracts structured fields from raw OCR text of scanned emails.
    Accepts pre-computed nlp_result to avoid redundant SLM calls.
    """

    def extract(self, text: str, nlp_result: Optional[dict] = None) -> EmailFields:
        fields = EmailFields()

        if not text.strip():
            return fields

        fields = self._parse_headers(text, fields)

        body = self._extract_body(text)
        fields.body_preview = body[:300].strip()

        fields.mentioned_dates = extract_dates_from_text(text)
        fields.intent = self._classify_intent(text)
        fields.urgency = self._classify_urgency(text)

        fields.action_items = [
            m.strip() for m in _ACTION_RE.findall(text)
        ][:5]

        att_matches = _ATTACHMENT_RE.findall(text)
        fields.attachments = [a.strip() for a in att_matches if a.strip()]

        # Use pre-computed NLP results if available (from single SLM call)
        if nlp_result:
            fields.summary = nlp_result.get("summary", "")
            fields.sentiment = nlp_result.get("sentiment", "neutral")
            fields.key_entities = nlp_result.get("entities", {})
        elif body.strip():
            fields.summary = nlp_service.summarize(body)
            fields.sentiment = nlp_service.analyze_sentiment(body)
            fields.key_entities = nlp_service.extract_entities(text)

        if not fields.sender_name and fields.key_entities.get("PERSON"):
            fields.sender_name = fields.key_entities["PERSON"][0]

        return fields

    def _parse_headers(self, text: str, fields: EmailFields) -> EmailFields:
        from_match = _FROM_RE.search(text)
        if from_match:
            from_raw = from_match.group(1).strip()
            emails = extract_emails_from_text(from_raw)
            if emails:
                fields.sender_email = emails[0]
                name_match = re.match(r"^(.+?)\s*<", from_raw)
                if name_match:
                    fields.sender_name = name_match.group(1).strip().strip('"')
            else:
                fields.sender_name = from_raw

        to_match = _TO_RE.search(text)
        if to_match:
            to_raw = to_match.group(1).strip()
            emails = extract_emails_from_text(to_raw)
            if emails:
                fields.recipient_email = emails
                names = [re.sub(r'<[^>]+>', '', part).strip().strip('"') for part in to_raw.split(',') if '<' in part]
                fields.recipient_name = [n for n in names if n]
            else:
                fields.recipient_name = [n.strip().strip('"') for n in to_raw.split(',') if n.strip()]

        cc_match = _CC_RE.search(text)
        if cc_match:
            cc_raw = cc_match.group(1).strip()
            emails = extract_emails_from_text(cc_raw)
            if emails:
                fields.cc_email = emails
                names = [re.sub(r'<[^>]+>', '', part).strip().strip('"') for part in cc_raw.split(',') if '<' in part]
                fields.cc_name = [n for n in names if n]
            else:
                fields.cc_name = [n.strip().strip('"') for n in cc_raw.split(',') if n.strip()]

        sub_match = _SUBJECT_RE.search(text)
        if sub_match:
            fields.subject = sub_match.group(1).strip()
        date_match = _DATE_RE.search(text)
        if date_match:
            fields.date_sent = date_match.group(1).strip()

        reply_match = _REPLY_RE.search(text)
        if reply_match:
            reply_emails = extract_emails_from_text(reply_match.group(1))
            fields.reply_to = reply_emails[0] if reply_emails else ""

        return fields

    @staticmethod
    def _extract_body(text: str) -> str:
        header_keys = {"from:", "to:", "cc:", "bcc:", "subject:", "date:", "reply-to:"}
        lines = text.splitlines()
        body_start = 0
        in_headers = True

        for i, line in enumerate(lines):
            lower = line.strip().lower()
            if in_headers and any(lower.startswith(k) for k in header_keys):
                body_start = i + 1
            elif in_headers and not line.strip():
                in_headers = False
                body_start = i + 1
                break

        return "\n".join(lines[body_start:]).strip()

    @staticmethod
    def _classify_intent(text: str) -> str:
        text_lower = text.lower()
        scores: dict[str, int] = {intent: 0 for intent in _INTENT_MAP}

        for intent, keywords in _INTENT_MAP.items():
            for kw in keywords:
                if kw in text_lower:
                    scores[intent] += 1

        best_intent = max(scores, key=scores.get)
        return best_intent if scores[best_intent] > 0 else "other"

    @staticmethod
    def _classify_urgency(text: str) -> str:
        if _URGENCY_HIGH.search(text):
            return "high"
        if _URGENCY_LOW.search(text):
            return "low"
        return "medium"

email_extractor = EmailExtractor()
