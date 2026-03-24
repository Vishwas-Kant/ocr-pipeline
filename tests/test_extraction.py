"""
Unit tests for advertisement and email extraction modules.
"""

from __future__ import annotations

import pytest

from src.extraction.advertisement_extractor import AdvertisementExtractor
from src.extraction.document_classifier import DocumentClassifier
from src.extraction.email_extractor import EmailExtractor
from src.utils.text_cleaner import (
    TextCleaner,
    extract_dates_from_text,
    extract_emails_from_text,
    extract_phones_from_text,
    extract_prices_from_text,
    extract_urls_from_text,
)


SAMPLE_AD = """
MEGA SUMMER SALE!
UP TO 50% OFF ALL PRODUCTS
LIMITED TIME OFFER - ENDS JULY 31, 2024

BRAND: StyleZone
Premium Clothing for Everyone

Call us: +1-800-555-1234
Email: sales@stylezone.com
Visit: www.stylezone.com

BUY NOW and get FREE SHIPPING on orders over $50!
"""

SAMPLE_EMAIL = """
From: John Smith <john.smith@company.com>
To: jane.doe@example.com
CC: manager@company.com
Subject: Follow-up on Project Proposal
Date: March 15, 2024

Dear Jane,

I hope this email finds you well. I am writing to follow up on the project proposal
I sent last week. Could you please let me know if you have had a chance to review it?

I would appreciate your feedback by end of week if possible.

Please find the revised document attached.

Best regards,
John Smith
"""

SAMPLE_COMPLAINT_EMAIL = """
From: angry.customer@gmail.com
To: support@company.com
Subject: Terrible experience - Order #12345

I am extremely disappointed with my recent purchase.
The product arrived broken and the customer service was unacceptable.
I demand a full refund immediately.

This is absolutely unacceptable behavior from your company.
"""


class TestTextCleaner:
    def setup_method(self):
        self.cleaner = TextCleaner()

    def test_removes_control_chars(self):
        result = self.cleaner.clean("hello\x00world\x07")
        assert "\x00" not in result
        assert "\x07" not in result

    def test_fixes_hyphen_wrap(self):
        result = self.cleaner.clean("com-\nputer")
        assert "computer" in result

    def test_normalises_whitespace(self):
        result = self.cleaner.clean("hello    world")
        assert "hello world" in result

    def test_empty_string(self):
        assert self.cleaner.clean("") == ""

    def test_clean_batch(self):
        results = self.cleaner.clean_batch(["hello  world", "", "test\x00"])
        assert len(results) == 3
        assert "hello world" in results[0]


class TestRegexExtractors:
    def test_extract_email(self):
        emails = extract_emails_from_text("Contact us at sales@company.com or info@test.org")
        assert "sales@company.com" in emails
        assert "info@test.org" in emails

    def test_extract_phone(self):
        phones = extract_phones_from_text("Call +1-800-555-1234 or (202) 456-7890")
        assert len(phones) >= 1

    def test_extract_url(self):
        urls = extract_urls_from_text("Visit www.example.com or https://shop.test.com")
        assert len(urls) >= 1

    def test_extract_price(self):
        prices = extract_prices_from_text("Only $99.99! Save 30% off!")
        assert len(prices) >= 1

    def test_extract_date(self):
        dates = extract_dates_from_text("Valid until 31/12/2024 and March 15, 2024")
        assert len(dates) >= 1

    def test_no_emails_in_clean_text(self):
        emails = extract_emails_from_text("No emails here just plain text")
        assert emails == []


class TestDocumentClassifier:
    def setup_method(self):
        self.classifier = DocumentClassifier()

    def test_classifies_advertisement(self):
        result = self.classifier.classify(SAMPLE_AD)
        assert result.document_type == "advertisement"
        assert result.confidence > 0.5

    def test_classifies_email(self):
        result = self.classifier.classify(SAMPLE_EMAIL)
        assert result.document_type == "email"
        assert result.confidence > 0.5

    def test_empty_text_returns_unknown(self):
        result = self.classifier.classify("")
        assert result.document_type == "unknown"

    def test_result_has_scores(self):
        result = self.classifier.classify(SAMPLE_AD)
        assert hasattr(result, "ad_score")
        assert hasattr(result, "email_score")
        assert result.ad_score > result.email_score

    def test_to_dict(self):
        result = self.classifier.classify(SAMPLE_EMAIL)
        d = result.to_dict()
        assert "document_type" in d
        assert "classification_confidence" in d


class TestAdvertisementExtractor:
    def setup_method(self):
        self.extractor = AdvertisementExtractor()

    def test_extracts_phone(self):
        fields = self.extractor.extract(SAMPLE_AD)
        assert len(fields.contact_phone) > 0

    def test_extracts_email(self):
        fields = self.extractor.extract(SAMPLE_AD)
        assert "sales@stylezone.com" in fields.contact_email

    def test_extracts_website(self):
        fields = self.extractor.extract(SAMPLE_AD)
        assert any("stylezone" in url.lower() for url in fields.website)

    def test_extracts_discount(self):
        fields = self.extractor.extract(SAMPLE_AD)
        assert len(fields.discount) > 0
        assert any("50%" in d or "50" in d for d in fields.discount)

    def test_extracts_cta(self):
        fields = self.extractor.extract(SAMPLE_AD)
        assert len(fields.cta) > 0

    def test_extracts_date(self):
        fields = self.extractor.extract(SAMPLE_AD)
        assert len(fields.valid_until) > 0

    def test_empty_text(self):
        fields = self.extractor.extract("")
        assert fields.brand == ""
        assert fields.contact_phone == []

    def test_to_dict(self):
        fields = self.extractor.extract(SAMPLE_AD)
        d = fields.to_dict()
        assert isinstance(d, dict)
        assert "brand" in d
        assert "contact_phone" in d
        assert "cta" in d

    def test_keywords_extracted(self):
        fields = self.extractor.extract(SAMPLE_AD)
        assert len(fields.keywords) > 0


class TestEmailExtractor:
    def setup_method(self):
        self.extractor = EmailExtractor()

    def test_extracts_sender_email(self):
        fields = self.extractor.extract(SAMPLE_EMAIL)
        assert "john.smith@company.com" in fields.sender_email

    def test_extracts_sender_name(self):
        fields = self.extractor.extract(SAMPLE_EMAIL)
        assert "John Smith" in fields.sender_name or fields.sender_name != ""

    def test_extracts_subject(self):
        fields = self.extractor.extract(SAMPLE_EMAIL)
        assert "Project Proposal" in fields.subject or fields.subject != ""

    def test_extracts_date(self):
        fields = self.extractor.extract(SAMPLE_EMAIL)
        assert fields.date_sent != "" or len(fields.mentioned_dates) > 0

    def test_classifies_intent_inquiry(self):
        fields = self.extractor.extract(SAMPLE_EMAIL)
        assert fields.intent in ("inquiry", "notification", "other")

    def test_classifies_intent_complaint(self):
        fields = self.extractor.extract(SAMPLE_COMPLAINT_EMAIL)
        assert fields.intent == "complaint"

    def test_sentiment_negative_for_complaint(self):
        fields = self.extractor.extract(SAMPLE_COMPLAINT_EMAIL)
        assert fields.sentiment == "negative"

    def test_urgency_high_for_urgent_email(self):
        urgent_text = "URGENT: Please respond ASAP. This is critical!"
        fields = self.extractor.extract(urgent_text)
        assert fields.urgency == "high"

    def test_action_items_extracted(self):
        fields = self.extractor.extract(SAMPLE_EMAIL)
        assert len(fields.action_items) > 0

    def test_to_dict(self):
        fields = self.extractor.extract(SAMPLE_EMAIL)
        d = fields.to_dict()
        assert isinstance(d, dict)
        assert "sender_email" in d
        assert "intent" in d
        assert "sentiment" in d
