"""FastAPI application — Journal Article Field Extractor."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.llm_client import LLMError, extract_fields
from app.schemas import ArticleRequest, ExtractionResponse
from app.utils import clean_article_text, truncate_text

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Journal Extractor",
    description="Extract structured fields from scientific journal articles using an LLM.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Templates (HTML frontend)
BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the HTML frontend."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    """Simple health-check endpoint."""
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractionResponse)
async def extract(payload: ArticleRequest):
    """Accept raw article text, extract structured fields via LLM, return JSON."""
    logger.info("Received extraction request (%d chars)", len(payload.article_text))

    # Pre-process
    text = clean_article_text(payload.article_text)
    text = truncate_text(text)

    try:
        extraction = await extract_fields(text)
    except LLMError as exc:
        logger.warning("LLM extraction failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ExtractionResponse(success=True, data=extraction)


# ---------------------------------------------------------------------------
# Global exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(ValidationError)
async def validation_error_handler(_request: Request, exc: ValidationError):
    """Return 422 for Pydantic validation errors."""
    return ExtractionResponse(success=False, error=str(exc)).model_dump()


@app.exception_handler(Exception)
async def generic_error_handler(_request: Request, exc: Exception):
    """Catch-all so the client always gets a JSON response."""
    logger.exception("Unhandled exception")
    raise HTTPException(status_code=500, detail="Internal server error") from exc
