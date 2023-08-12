"""Tests for the LLM client and schema validation."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.llm_client import LLMError, _extract_json, extract_fields
from app.schemas import ArticleExtraction

# ---------------------------------------------------------------------------
# _extract_json helper
# ---------------------------------------------------------------------------

class TestExtractJson:
    def test_plain_json(self):
        raw = '{"title": "Test"}'
        assert _extract_json(raw) == {"title": "Test"}

    def test_json_with_markdown_fences(self):
        raw = '```json\n{"title": "Test"}\n```'
        assert _extract_json(raw) == {"title": "Test"}

    def test_json_with_bare_fences(self):
        raw = '```\n{"title": "Test"}\n```'
        assert _extract_json(raw) == {"title": "Test"}

    def test_invalid_json_raises(self):
        with pytest.raises(json.JSONDecodeError):
            _extract_json("not json at all")


# ---------------------------------------------------------------------------
# extract_fields (mocked HTTP)
# ---------------------------------------------------------------------------

GOOD_LLM_RESPONSE = {
    "choices": [
        {
            "message": {
                "content": json.dumps(
                    {
                        "title": "Effect of Drug X",
                        "authors": ["Alice"],
                        "study_question": "Does X work?",
                        "population": "Adults",
                        "intervention": "Drug X",
                        "comparator": "Placebo",
                        "outcomes": "BP reduction",
                        "results": "Significant",
                        "conclusion": "X is effective",
                    }
                )
            }
        }
    ]
}


def _mock_settings(**overrides):
    """Return a mock Settings object."""
    from app.llm_client import Settings
    defaults = {
        "google_api_key": "test-key",
        "google_model": "test-model",
        "google_api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _build_mock_response(*, status_code: int = 200, json_data: dict | None = None):
    """Create a mock httpx.Response-like object."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.text = json.dumps(json_data or {})
    resp.raise_for_status = MagicMock()
    return resp


class TestExtractFields:
    @pytest.mark.asyncio
    @patch("app.llm_client.get_settings", return_value=_mock_settings())
    @patch("httpx.AsyncClient.post", new_callable=AsyncMock)
    async def test_valid_response(self, mock_post, _mock_cfg):
        mock_post.return_value = _build_mock_response(json_data=GOOD_LLM_RESPONSE)

        result = await extract_fields("some article text here")
        assert isinstance(result, ArticleExtraction)
        assert result.title == "Effect of Drug X"
        assert result.authors == ["Alice"]

    @pytest.mark.asyncio
    @patch("app.llm_client.get_settings", return_value=_mock_settings())
    @patch("httpx.AsyncClient.post", new_callable=AsyncMock)
    async def test_malformed_json_raises(self, mock_post, _mock_cfg):
        mock_post.return_value = _build_mock_response(
            json_data={"choices": [{"message": {"content": "not valid json {"}}]}
        )

        with pytest.raises(LLMError, match="not valid JSON"):
            await extract_fields("some article text")

    @pytest.mark.asyncio
    @patch("app.llm_client.get_settings", return_value=_mock_settings())
    @patch("httpx.AsyncClient.post", new_callable=AsyncMock)
    async def test_http_error_raises(self, mock_post, _mock_cfg):
        error_response = httpx.Response(
            status_code=500,
            request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
            text="Internal Server Error",
        )
        mock_post.side_effect = httpx.HTTPStatusError(
            "Server error", request=error_response.request, response=error_response
        )

        with pytest.raises(LLMError, match="API Error: 500"):
            await extract_fields("some article text")

    @pytest.mark.asyncio
    @patch("app.llm_client.get_settings", return_value=_mock_settings(google_api_key=""))
    async def test_missing_api_key_raises(self, _mock_cfg):
        with pytest.raises(LLMError, match="API key for"):
            await extract_fields("some article text")
