# 🧬 Journal Extractor

A production-ready **FastAPI** application that extracts structured fields from scientific journal articles using an LLM (Google Gemini API), validates the output with **Pydantic**, and returns clean JSON via a REST API.

---

## Features

- **POST /extract** — Submit raw article text, receive structured JSON with title, authors, study question, population, intervention, comparator, outcomes, results, and conclusion.
- **Async LLM calls** via `httpx` to the Google Gemini OpenAI-compatible API.
- **Pydantic v2** schema validation on both input and LLM output.
- **HTML frontend** — simple UI to paste articles and view results.
- **Dockerized** — ready to build and run in a container.
- **Comprehensive tests** with mocked LLM calls (no API key needed to test).

---

## Project Structure

```
Journal extractor/
├── app/
│   ├── main.py            # FastAPI entrypoint & routes
│   ├── schemas.py          # Pydantic models
│   ├── llm_client.py       # Async Groq LLM client
│   ├── utils.py            # Text preprocessing helpers
│   └── templates/
│       └── index.html      # HTML frontend
├── tests/
│   ├── test_main.py        # API endpoint tests
│   └── test_llm_client.py  # LLM client & schema tests
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
copy .env.example .env
# Edit .env and set your GOOGLE_API_KEY
```

### 4. Run the server

```bash
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser to use the HTML frontend,
or **http://127.0.0.1:8000/docs** for the interactive Swagger UI.

---

## API Usage

### Health Check

```bash
curl http://127.0.0.1:8000/health
# {"status": "ok"}
```

### Extract Fields

```bash
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{
    "article_text": "This randomized controlled trial investigates the effect of Drug X on systolic blood pressure in adults aged 40 to 60 with stage-1 hypertension..."
  }'
```

**Response:**

```json
{
  "success": true,
  "data": {
    "title": "Effect of Drug X on Hypertension",
    "authors": ["John Doe", "Jane Smith"],
    "study_question": "Does Drug X reduce blood pressure?",
    "population": "Adults aged 40-60 with hypertension",
    "intervention": "Drug X",
    "comparator": "Placebo",
    "outcomes": "Systolic and diastolic blood pressure reduction",
    "results": "Significant reduction in systolic BP by 10 mmHg",
    "conclusion": "Drug X is effective in lowering blood pressure"
  },
  "error": null
}
```

---

## Run Tests

```bash
python -m pytest tests/ -v
```

All tests mock the Groq API — no real API key is required.

---

## Docker

```bash
docker build -t journal-extractor .
docker run -p 8000:8000 --env-file .env journal-extractor
```

---

## Configuration

| Variable           | Description                     | Default                                                      |
| ------------------ | ------------------------------- | ------------------------------------------------------------ |
| `GOOGLE_API_KEY`   | Your Google Gemini API key      | *(required)*                                                 |
| `GOOGLE_MODEL`     | Model name                      | `gemini-2.0-flash`                                           |
| `GOOGLE_API_BASE`  | Google API base URL             | `https://generativelanguage.googleapis.com/v1beta/openai`    |
