"""Tests for the FastAPI endpoints."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ArticleExtraction

client = TestClient(app)

# A realistic sample input (>50 chars)
SAMPLE_TEXT = (
    "This randomized controlled trial investigates the effect of Drug X "
    "on systolic blood pressure in adults aged 40 to 60 with stage-1 "
    "hypertension. 200 participants were randomized to Drug X or placebo. "
    "After 12 weeks, the Drug X group showed a mean reduction of 10 mmHg "
    "in systolic BP compared to 2 mmHg in the placebo group (p < 0.001). "
    "The authors conclude that Drug X is effective for lowering blood pressure."
)

MOCK_EXTRACTION = ArticleExtraction(
    title="Effect of Drug X on Hypertension",
    authors=["John Doe", "Jane Smith"],
    study_question="Does Drug X reduce blood pressure?",
    population="Adults aged 40-60 with hypertension",
    intervention="Drug X",
    comparator="Placebo",
    outcomes="Systolic and diastolic blood pressure reduction",
    results="Significant reduction in systolic BP by 10 mmHg",
    conclusion="Drug X is effective in lowering blood pressure",
)


class TestHealthEndpoint:
    def test_health_returns_ok(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestExtractEndpoint:
    @patch("app.main.extract_fields", new_callable=AsyncMock, return_value=MOCK_EXTRACTION)
    def test_extract_success(self, mock_llm):
        response = client.post("/extract", json={"article_text": SAMPLE_TEXT})
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["data"]["title"] == "Effect of Drug X on Hypertension"
        assert "John Doe" in body["data"]["authors"]
        mock_llm.assert_called_once()

    def test_extract_empty_text_returns_422(self):
        response = client.post("/extract", json={"article_text": ""})
        assert response.status_code == 422

    def test_extract_short_text_returns_422(self):
        response = client.post("/extract", json={"article_text": "Too short"})
        assert response.status_code == 422

    def test_extract_missing_body_returns_422(self):
        response = client.post("/extract", json={})
        assert response.status_code == 422

    @patch("app.main.extract_fields", new_callable=AsyncMock, side_effect=Exception("LLM boom"))
    def test_extract_llm_error_returns_500(self, mock_llm):
        error_client = TestClient(app, raise_server_exceptions=False)
        response = error_client.post("/extract", json={"article_text": SAMPLE_TEXT})
        assert response.status_code == 500


class TestHomePage:
    def test_index_returns_html(self):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Journal Extractor" in response.text
