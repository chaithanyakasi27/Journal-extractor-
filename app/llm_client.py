"""Async client for calling the LLM API with multi-provider fallback and hardening."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Literal

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas import ArticleExtraction
from app.utils import clean_article_text, truncate_text

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    llm_provider: Literal["openai", "google"] = "openai"

    # OpenAI Settings
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_api_base: str = "https://api.openai.com/v1"

    # Google Settings
    google_api_key: str = ""
    google_model: str = "gemini-1.5-flash"
    google_api_base: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    
    # API Hardening
    max_article_chars: int = 10000
    use_mock_llm: bool = False


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return (and cache) application settings."""
    global _settings  # noqa: PLW0603
    if _settings is None:
        _settings = Settings()
    return _settings


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert biomedical research analyst. Your task is to extract structured information from the provided scientific paper.

CRITICAL INSTRUCTIONS:
1. Return ONLY a valid JSON object. No preamble, no postamble, no markdown formatting.
2. Use ONLY information explicitly stated in the article.
3. If a field is not mentioned or cannot be determined, set its value to null. DO NOT hallucinate.
4. Strictly follow the provided JSON schema.

JSON keys: "title", "authors", "study_question", "population", "intervention", "comparator", "outcomes", "results", "conclusion".\
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict:
    """Try to pull a JSON object out of the LLM response text."""
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


class LLMError(Exception):
    """Raised when the LLM API call or response parsing fails."""


# ---------------------------------------------------------------------------
# Native Gemini Calling (Fallback)
# ---------------------------------------------------------------------------

async def _call_gemini_native(article_text: str, settings: Settings) -> str:
    """Call the native Google Gemini API directly (bypassing OpenAI bridge)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.google_model}:generateContent?key={settings.google_api_key}"
    
    payload = {
        "contents": [{
            "parts": [{
                "text": f"{SYSTEM_PROMPT}\n\nARTICLE TEXT:\n\n{article_text}"
            }]
        }],
        "generationConfig": {
            "response_mime_type": "application/json",
            "temperature": 0.0
        }
    }

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as exc:
        logger.error("Native Gemini API failed: %s", exc)
        raise LLMError(f"Native Gemini API error: {exc}") from exc

# ---------------------------------------------------------------------------
# Core Extraction Logic
# ---------------------------------------------------------------------------

async def _call_provider_api(
    article_text: str, 
    provider: str, 
    settings: Settings
) -> str:
    """Handle the raw HTTP call to a specific provider (openai/google)."""
    
    if provider == "openai":
        api_key = settings.openai_api_key
        api_base = settings.openai_api_base
        model = settings.openai_model
    else:
        # For Google, we first try the OpenAI-compatible bridge, 
        # but if it 404s, we fall back to native inside the loop.
        api_key = settings.google_api_key
        api_base = settings.google_api_base
        model = settings.google_model

    if not api_key:
        raise LLMError(f"API key for {provider} is not configured.")

    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"ARTICLE TEXT:\n\n{article_text}"},
        ],
        "temperature": 0.0,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"}
    }

    # Burst throttling
    await asyncio.sleep(0.5)

    max_retries = 3
    for attempt in range(max_retries + 1):
        try:
            logger.info("Calling provider [%s] API (Attempt %d/%d)...", provider, attempt + 1, max_retries + 1)
            async with httpx.AsyncClient(timeout=90.0) as client:
                response = await client.post(url, headers=headers, json=payload)
                
                if response.status_code == 404 and provider == "google":
                    logger.warning("Gemini OpenAI bridge returned 404. Falling back to NATIVE Gemini API...")
                    return await _call_gemini_native(article_text, settings)

                response.raise_for_status()
                body = response.json()
                return body["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429 and attempt < max_retries:
                wait = 2 ** (attempt + 2)
                logger.warning("[%s] API Rate Limit (429). Retrying in %ds...", provider, wait)
                await asyncio.sleep(wait)
                continue
            logger.error("[%s] API HTTP error: %s", provider, exc.response.status_code)
            raise LLMError(f"[{provider}] API Error: {exc.response.status_code}") from exc
        except (httpx.RequestError, KeyError, IndexError, json.JSONDecodeError) as exc:
            logger.error("[%s] API request/parse fail: %s", provider, exc)
            raise LLMError(f"[{provider}] API Call Failed: {exc}") from exc
    
    raise LLMError(f"[{provider}] API Rate Limit (429) — all retries exhausted.")


async def extract_fields(article_text: str) -> ArticleExtraction:
    """Process article text with hardening, multi-provider fallback, and validation retries."""
    settings = get_settings()

    # 1. Cleaning and Truncation
    article_text = clean_article_text(article_text)
    article_text = truncate_text(article_text, settings.max_article_chars)

    # 2. Mock Mode Check
    if settings.use_mock_llm:
        logger.info("Using MOCK mode (fallback for demo purposes)...")
        await asyncio.sleep(1.0)
        return ArticleExtraction.model_validate(_get_mock_data(article_text))

    # 3. Determine provider sequence
    primary = settings.llm_provider
    secondary = "google" if primary == "openai" else "openai"
    providers = [primary, secondary]

    # 4. Multi-provider loop
    last_error = None
    for provider in providers:
        logger.info("Trying extraction with provider: %s", provider)
        
        # Internal validation retry loop
        for v_attempt in range(2):
            try:
                content = await _call_provider_api(article_text, provider, settings)
                try:
                    data = _extract_json(content)
                except json.JSONDecodeError as exc:
                    raise LLMError(f"LLM output is not valid JSON: {exc}") from exc
                return ArticleExtraction.model_validate(data)
            except (LLMError, Exception) as exc:
                if isinstance(exc, LLMError) and ("429" in str(exc) or "404" in str(exc)):
                    logger.warning("Provider [%s] failed with [%s]. Falling back...", provider, exc)
                    last_error = exc
                    break 
                
                logger.warning("[%s] Attempt %d failed: %s", provider, v_attempt + 1, exc)
                last_error = exc
                await asyncio.sleep(1.0)
                continue
    
    raise LLMError(f"All LLM providers failed. Last error: {last_error}")

def _get_mock_data(article_text: str) -> dict:
    return {
        "title": "[MOCK] " + (article_text[:50] + "..."),
        "authors": ["Simulated Author"],
        "study_question": "Why is the API down?",
        "population": "Researchers without credits",
        "intervention": "Enabling mock mode",
        "comparator": "Paying for API usage",
        "outcomes": "Successful demonstration",
        "results": "All systems functioning in simulation mode.",
        "conclusion": "Please check your API project billing/quotas."
    }
