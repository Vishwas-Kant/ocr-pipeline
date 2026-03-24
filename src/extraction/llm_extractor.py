"""
LLM-powered extraction via AWS Bedrock.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal, Optional

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings


_AD_SYSTEM_PROMPT = """
You are an expert document analysis AI. You will receive raw OCR text from a scanned advertisement image.
Extract the following fields as a JSON object. If a field cannot be determined, use null.
Return ONLY valid JSON — no markdown fences, no commentary.

Fields to extract:
{
  "brand": "company or brand name",
  "product": "product or service name",
  "tagline": "advertising slogan or headline",
  "offer": "the main promotional offer",
  "discount": ["list of discount mentions"],
  "price": ["list of prices"],
  "contact_phone": ["phone numbers"],
  "contact_email": ["email addresses"],
  "website": ["URLs"],
  "address": "physical address",
  "cta": ["call-to-action phrases"],
  "valid_until": ["offer expiry dates"],
  "keywords": ["top 5 keywords"],
  "confidence_note": "brief note on extraction quality"
}
""".strip()

_EMAIL_SYSTEM_PROMPT = """
You are an expert document analysis AI. You will receive raw OCR text from a scanned email image.
Extract the following fields as a JSON object. If a field cannot be determined, use null.
Return ONLY valid JSON — no markdown fences, no commentary.

Fields to extract:
{
  "sender_name": "display name of sender",
  "sender_email": "sender email address",
  "recipient_email": ["to addresses"],
  "subject": "email subject line",
  "date_sent": "send date",
  "body_preview": "first 200 characters of body",
  "intent": "one of: inquiry|complaint|promotion|notification|spam|other",
  "sentiment": "one of: positive|negative|neutral",
  "urgency": "one of: high|medium|low",
  "action_items": ["list of requested actions"],
  "key_entities": {"PERSON": [], "ORG": [], "MONEY": []},
  "confidence_note": "brief note on extraction quality"
}
""".strip()


class LLMExtractor:
    """
    Uses OpenAI or Gemini to enhance structured extraction.
    Falls back gracefully if LLM is unavailable.
    """

    def __init__(
        self,
        provider: Literal["bedrock"] = "bedrock",
        model: Optional[str] = "arn:aws:bedrock:us-east-1:298090938200:inference-profile/us.amazon.nova-2-lite-v1:0",
        aws_region: str = "us-east-1",
    ) -> None:
        self.provider = provider
        self.model = model
        self.aws_region = aws_region
        self._client = None

    def is_available(self) -> bool:
        if self.provider == "bedrock":
            return bool(settings.aws_access_key_id and settings.aws_secret_access_key)
        return False

    def enhance_advertisement(self, raw_text: str, existing_fields: dict) -> dict:
        if not self.is_available():
            return existing_fields
        return self._call_llm(
            system_prompt=_AD_SYSTEM_PROMPT,
            user_text=raw_text,
            existing=existing_fields,
        )

    def enhance_email(self, raw_text: str, existing_fields: dict) -> dict:
        if not self.is_available():
            return existing_fields
        return self._call_llm(
            system_prompt=_EMAIL_SYSTEM_PROMPT,
            user_text=raw_text,
            existing=existing_fields,
        )

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm(self, system_prompt: str, user_text: str, existing: dict) -> dict:
        user_message = (
            f"OCR Text:\n```\n{user_text[:3000]}\n```\n\n"
            f"Already extracted (partial):\n{json.dumps(existing, indent=2, default=str)}"
        )

        try:
            if self.provider == "bedrock":
                return self._call_bedrock(system_prompt, user_message)
        except Exception as exc:
            logger.error(f"LLM extraction failed ({self.provider}): {exc}")
            return existing

        return existing

    def _call_bedrock(self, system: str, user: str) -> dict:
        import boto3
        if self._client is None:
            self._client = boto3.client("bedrock-runtime", region_name=self.aws_region, aws_access_key_id=settings.aws_access_key_id, aws_secret_access_key=settings.aws_secret_access_key)
        
        payload = {
            "system": [{"text": system}],
            "messages": [
                {"role": "user", "content": [{"text": user}]}
            ],
            "inferenceConfig": {
                "temperature": 0.1,
            }
        }
        
        model_id = self.model if self.model and "arn:aws:bedrock" in self.model else "arn:aws:bedrock:us-east-1:298090938200:inference-profile/us.amazon.nova-2-lite-v1:0"
        
        response = self._client.invoke_model(
            modelId=model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(payload),
        )
        
        response_body = json.loads(response.get("body").read())
        raw = response_body.get("output", {}).get("message", {}).get("content", [{}])[0].get("text", "{}")
        return self._safe_parse(raw)

    @staticmethod
    def _safe_parse(raw: str) -> dict:
        raw = re.sub(r"```(?:json)?\n?", "", raw).strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("LLM returned invalid JSON; returning raw text in dict")
            return {"llm_raw": raw}


llm_extractor = LLMExtractor(
    provider=settings.llm_provider,
    model=settings.llm_model,
    aws_region=settings.aws_region,
)
