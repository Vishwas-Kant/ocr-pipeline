"""
Centralized NLP service using a single Small Language Model (SLM).
Uses ONE prompt to extract all NLP features at once for maximum performance.
"""

import json
from loguru import logger


class NLPService:
    def __init__(self):
        self._pipeline = None

    def get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline
            import torch
            logger.info("Loading SLM pipeline (Qwen/Qwen2.5-0.5B-Instruct) on CPU...")
            self._pipeline = pipeline(
                "text-generation", 
                model="Qwen/Qwen2.5-0.5B-Instruct", 
                torch_dtype=torch.float32,
                device="cpu",
                trust_remote_code=True
            )
        return self._pipeline

    def _generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        try:
            pipe = self.get_pipeline()
            messages = [
                {"role": "system", "content": "You are a precise data extraction assistant. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ]
            
            prompt_text = pipe.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            outputs = pipe(
                prompt_text, 
                max_new_tokens=max_new_tokens, 
                do_sample=False, 
                temperature=None,
                top_p=None,
                top_k=None,
                return_full_text=False
            )
            return outputs[0]["generated_text"].strip()
        except Exception as e:
            logger.error(f"SLM Generation failed: {e}")
            return ""

    def extract_all(self, text: str) -> dict:
        """
        Single-prompt extraction of summary, sentiment, and NER.
        This replaces 4 separate inference calls with 1, saving ~25-30 seconds.
        """
        prompt = f"""Analyze the following document text and return ONLY a valid JSON object with these exact keys:

1. "summary": a 3-4 sentence summary of the text
2. "sentiment": exactly one of "positive", "negative", or "neutral"
3. "entities": an object with keys "PERSON", "ORG", "GPE", "PRODUCT", each containing a list of strings

Do not include any text outside the JSON. Do not use markdown formatting.

Text:
{text[:2500]}"""

        res = self._generate(prompt, max_new_tokens=300)
        return self._parse_extract_all(res, text)

    def _parse_extract_all(self, res: str, original_text: str) -> dict:
        defaults = {
            "summary": "",
            "sentiment": "neutral",
            "entities": {"PERSON": [], "ORG": [], "GPE": [], "PRODUCT": []}
        }
        
        try:
            clean_res = res.strip()
            # Strip markdown fences if present
            if clean_res.startswith("```json"):
                clean_res = clean_res[7:]
            if clean_res.startswith("```"):
                clean_res = clean_res[3:]
            if clean_res.endswith("```"):
                clean_res = clean_res[:-3]
            
            data = json.loads(clean_res.strip())

            # Validate sentiment
            sentiment = str(data.get("sentiment", "neutral")).lower()
            if "positive" in sentiment:
                data["sentiment"] = "positive"
            elif "negative" in sentiment:
                data["sentiment"] = "negative"
            else:
                data["sentiment"] = "neutral"
            
            # Ensure summary is a string
            data["summary"] = str(data.get("summary", ""))
            
            # Ensure entities structure
            ents = data.get("entities", {})
            if not isinstance(ents, dict):
                ents = {}
            data["entities"] = {
                "PERSON": ents.get("PERSON", []),
                "ORG": ents.get("ORG", []),
                "GPE": ents.get("GPE", []),
                "PRODUCT": ents.get("PRODUCT", []),
            }
            
            return data
            
        except Exception as e:
            logger.warning(f"Failed to parse combined SLM JSON: {e}. Raw: {res[:200]}")
            return defaults

    # --- Legacy single-task methods (kept as fallbacks) ---

    def summarize(self, text: str) -> str:
        if len(text.split()) < 20:
            return text.strip()
        result = self.extract_all(text)
        return result["summary"]

    def analyze_sentiment(self, text: str) -> str:
        result = self.extract_all(text)
        return result["sentiment"]

    def extract_entities(self, text: str) -> dict[str, list[str]]:
        result = self.extract_all(text)
        return result["entities"]


nlp_service = NLPService()
