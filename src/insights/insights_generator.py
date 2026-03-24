"""
Generates a statistical summary and insights report from a batch of processed document results.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Any

import pandas as pd
from loguru import logger


@dataclass
class InsightsReport:
    total_documents: int
    document_type_distribution: dict[str, int]
    average_confidence_score: float
    low_confidence_count: int          # confidence < 0.4

    ad_count: int
    top_brands: list[dict]             # [{brand: str, count: int}]
    top_offers: list[dict]
    top_ctas: list[dict]
    top_keywords_ads: list[dict]

    email_count: int
    intent_distribution: dict[str, int]
    sentiment_distribution: dict[str, int]
    urgency_distribution: dict[str, int]
    top_keywords_emails: list[dict]
    top_senders: list[dict]

    avg_ocr_confidence: float
    avg_processing_time_ms: float
    error_count: int

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "# OCR Pipeline — Insights Report",
            "",
            f"**Total Documents Processed:** {self.total_documents}",
            "",
            "## Document Type Distribution",
        ]
        for dtype, count in self.document_type_distribution.items():
            pct = count / self.total_documents * 100 if self.total_documents else 0
            lines.append(f"- **{dtype.title()}**: {count} ({pct:.1f}%)")

        lines += [
            "",
            "## Quality Metrics",
            f"- Average Confidence Score: **{self.average_confidence_score:.2f}**",
            f"- Average OCR Confidence: **{self.avg_ocr_confidence:.2f}**",
            f"- Low-confidence Documents (<0.4): **{self.low_confidence_count}**",
            f"- Documents with Errors: **{self.error_count}**",
            f"- Avg Processing Time: **{self.avg_processing_time_ms:.0f} ms**",
        ]

        if self.ad_count > 0:
            lines += [
                "",
                f"## Advertisement Insights ({self.ad_count} docs)",
                "",
                "### Top Brands",
            ]
            for item in self.top_brands[:10]:
                lines.append(f"- {item['value']}: {item['count']}")

            lines += ["", "### Top Offers / Discounts"]
            for item in self.top_offers[:10]:
                lines.append(f"- {item['value']}: {item['count']}")

            lines += ["", "### Top Calls-to-Action"]
            for item in self.top_ctas[:5]:
                lines.append(f"- {item['value']}: {item['count']}")

            lines += ["", "### Top Keywords (Ads)"]
            lines.append(", ".join(k["value"] for k in self.top_keywords_ads[:15]))

        if self.email_count > 0:
            lines += [
                "",
                f"## Email Insights ({self.email_count} docs)",
                "",
                "### Intent Distribution",
            ]
            for intent, count in self.intent_distribution.items():
                pct = count / self.email_count * 100 if self.email_count else 0
                lines.append(f"- **{intent}**: {count} ({pct:.1f}%)")

            lines += ["", "### Sentiment Distribution"]
            for sent, count in self.sentiment_distribution.items():
                pct = count / self.email_count * 100 if self.email_count else 0
                lines.append(f"- **{sent}**: {count} ({pct:.1f}%)")

            lines += ["", "### Urgency Distribution"]
            for urgency, count in self.urgency_distribution.items():
                pct = count / self.email_count * 100 if self.email_count else 0
                lines.append(f"- **{urgency}**: {count} ({pct:.1f}%)")

            lines += ["", "### Top Keywords (Emails)"]
            lines.append(", ".join(k["value"] for k in self.top_keywords_emails[:15]))

        return "\n".join(lines)


class InsightsGenerator:

    def generate(self, results: list[dict[str, Any]]) -> InsightsReport:
        if not results:
            return self._empty_report()

        df = pd.DataFrame(results)

        total = len(df)
        type_dist = dict(df["document_type"].value_counts())

        ads_df = df[df["document_type"] == "advertisement"]
        emails_df = df[df["document_type"] == "email"]

        conf_scores = df["confidence_score"].fillna(0)
        ocr_conf = df.get("ocr_confidence", pd.Series([0.0] * total)).fillna(0)
        pt = df.get("processing_time_ms", pd.Series([0.0] * total)).fillna(0)

        errors = df["errors"].apply(lambda x: len(x) if isinstance(x, list) else 0)

        report = InsightsReport(
            total_documents=total,
            document_type_distribution=type_dist,
            average_confidence_score=round(float(conf_scores.mean()), 4),
            low_confidence_count=int((conf_scores < 0.4).sum()),
            ad_count=len(ads_df),
            top_brands=self._top_values(ads_df, "entities.brand"),
            top_offers=self._top_list_values(ads_df, "entities.offer"),
            top_ctas=self._top_list_values(ads_df, "entities.cta"),
            top_keywords_ads=self._top_list_values(ads_df, "entities.keywords"),
            email_count=len(emails_df),
            intent_distribution=self._value_counts(emails_df, "entities.intent"),
            sentiment_distribution=self._value_counts(emails_df, "entities.sentiment"),
            urgency_distribution=self._value_counts(emails_df, "entities.urgency"),
            top_keywords_emails=self._top_list_values(emails_df, "entities.keywords"),
            top_senders=self._top_values(emails_df, "entities.sender_email"),
            avg_ocr_confidence=round(float(ocr_conf.mean()), 4),
            avg_processing_time_ms=round(float(pt.mean()), 2),
            error_count=int((errors > 0).sum()),
        )
        return report

    @staticmethod
    def _resolve(df: pd.DataFrame, dotted_key: str) -> pd.Series:
        """Resolve 'entities.brand' into df['entities'].apply(lambda x: x.get('brand'))."""
        parts = dotted_key.split(".")
        series = df[parts[0]] if parts[0] in df.columns else pd.Series(dtype=object)
        for part in parts[1:]:
            series = series.apply(
                lambda x: x.get(part) if isinstance(x, dict) else None
            )
        return series

    def _top_values(
        self, df: pd.DataFrame, key: str, top_n: int = 15
    ) -> list[dict]:
        if df.empty:
            return []
        series = self._resolve(df, key).dropna()
        counts = Counter(
            str(v).strip() for v in series if v and str(v).strip() not in ("", "None")
        )
        return [{"value": v, "count": c} for v, c in counts.most_common(top_n)]

    def _top_list_values(
        self, df: pd.DataFrame, key: str, top_n: int = 15
    ) -> list[dict]:
        if df.empty:
            return []
        series = self._resolve(df, key).dropna()
        all_values: list[str] = []
        for v in series:
            if isinstance(v, list):
                all_values.extend(str(i).strip().lower() for i in v if i)
            elif v:
                all_values.append(str(v).strip().lower())
        counts = Counter(all_values)
        return [{"value": v, "count": c} for v, c in counts.most_common(top_n)]

    def _value_counts(self, df: pd.DataFrame, key: str) -> dict[str, int]:
        if df.empty:
            return {}
        series = self._resolve(df, key).dropna()
        return dict(Counter(str(v) for v in series if v))

    @staticmethod
    def _empty_report() -> InsightsReport:
        return InsightsReport(
            total_documents=0,
            document_type_distribution={},
            average_confidence_score=0.0,
            low_confidence_count=0,
            ad_count=0,
            top_brands=[],
            top_offers=[],
            top_ctas=[],
            top_keywords_ads=[],
            email_count=0,
            intent_distribution={},
            sentiment_distribution={},
            urgency_distribution={},
            top_keywords_emails=[],
            top_senders=[],
            avg_ocr_confidence=0.0,
            avg_processing_time_ms=0.0,
            error_count=0,
        )


insights_generator = InsightsGenerator()
