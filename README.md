<div align="center">

# RoleRadar

### Talent Market Intelligence, Grounded in Evidence

A neuro-symbolic **Talent Market Scout Agent** built with **LangGraph** and **FastAPI**.
Turn a plain-English query like `"Data Analyst, Bangalore"` into an executive market brief where every number is computed in Python and every skill claim links back to a real job posting.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C)
![Gemini](https://img.shields.io/badge/LLM-Gemini%202.5%20Flash-4285F4)
![Deploy](https://img.shields.io/badge/deploy-Render-46E3B7)

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [API](#api-reference) · [Configuration](#configuration) · [Deployment](#deployment) · [Limitations](#limitations)

</div>

---

## Why RoleRadar

LLMs are good at reading text and bad at arithmetic. Most "AI job market" tools let the model estimate salaries, seniority and percentages, which produces confident but unverifiable numbers.

RoleRadar splits the work:

| Layer | Responsibility | Never does |
| :--- | :--- | :--- |
| **LLM workers** | Read job descriptions, extract canonical skills and the posting IDs that support them | Estimate salary, seniority or statistics |
| **Python analytics** | Compute medians, IQR, disclosure rates, annualization, confidence | Interpret free text |
| **Report synthesis** | Write the brief from validated data, with `[Evidence: ID]` citations | Introduce numbers that were not computed |

The result is a brief you can audit: click any citation and see the exact posting behind it.

---

## Features

**Evidence-backed analytics**
- Exact median and middle-50% range (IQR) for salary, plus annualization across pay periods.
- Salary disclosure rate and a `High` / `Medium` / `Low` confidence score per brief.
- Salaries with missing or ambiguous currency or pay period are **excluded**, never guessed from the selected currency or location.

**Multi-source job aggregation**
- **Jooble** for U.S. regional listings.
- **Himalayas** for worldwide remote listings, queried without a country filter. Selecting a U.S. state does **not** restrict Himalayas results.
- Deduplication by canonical URL and by `(company, title, location)`.
- Regional and currency caveats are surfaced in `run_notes`.

**Two-tier human-in-the-loop control**
- **Tier 1, clarification:** if the role or location is ambiguous (for example `"Engineer, Texas"`), the run pauses with tailored options.
- **Tier 2, plan approval:** you review and edit the search plan (role, location, title variants, result limit, date window, work mode, seniority, employment type) before any job API call is made.

**Command Center UI**
- Single-file, zero-build frontend served by FastAPI.
- Dark and light modes, live pipeline stepper, `[Evidence: ID]` drill-down drawer, one-click `.md` and `.json` export.

**Session handling**
- Paused runs stay resumable via LangGraph `MemorySaver`; the selected currency is remembered per user ID via LangGraph `Store`.
- Both are **in-process** (see [Limitations](#limitations)).

---

## Architecture

### System overview

```mermaid
flowchart LR
    UI["Command Center UI<br/>Tailwind, Alpine.js"] -->|REST / JSON| API["FastAPI<br/>src/app/main.py"]
    API --> G["LangGraph engine"]
    G --> LLM["Gemini<br/>skill extraction only"]
    G --> J["Jooble API<br/>US regional"]
    G --> H["Himalayas API<br/>worldwide remote"]
    G --> CP[("MemorySaver<br/>checkpoints")]
    G --> ST[("Store<br/>user preferences")]
```

### Pipeline

```mermaid
flowchart TD
    A["1. Parse query"] --> B{"Role and location<br/>clear?"}
    B -- No --> C["Tier 1 HITL<br/>clarification"]
    C --> D
    B -- Yes --> D["2. Build search plan"]
    D --> E["Tier 2 HITL<br/>approve or edit plan"]
    E --> F["3. Fetch and normalize<br/>Jooble + Himalayas, deduplicate"]
    F --> G{"4. Enough results?"}
    G -- "No, retries left (max 2)" --> H["Broaden query"]
    H --> F
    G -- "Yes, or retries exhausted" --> I["5. Extract skills<br/>parallel LLM workers via Send()"]
    I --> J["6. Compute analytics<br/>deterministic Python"]
    J --> K["7. Synthesize report<br/>validated Pydantic JSON + cited brief"]
```

### Stage reference

| # | Stage | Type | Input | Output |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Parse and clarify | LLM + rules | Raw query | Role, location, or a Tier 1 interrupt |
| 2 | Build search plan | Rules | Parsed query, saved preferences | Editable plan, Tier 2 interrupt |
| 3 | Unified fetch | Tools | Approved plan | Deduplicated, normalized postings |
| 4 | Sparse-result check | Rules | Postings | Continue, or broaden and re-fetch (max 2 retries) |
| 5 | Map-reduce extraction | LLM, parallel | One posting per worker | Skills with supporting posting IDs |
| 6 | Analytics | Python | Postings, extractions | Medians, IQR, disclosure rate, skill frequencies, confidence |
| 7 | Report synthesis | LLM + validation | Analytics output | Pydantic-validated JSON and evidence-cited brief |

### Design guarantees

1. **No LLM-generated statistics.** Stage 5 returns skills and IDs only; every number comes from stage 6.
2. **Every claim is traceable.** Skill insights reference posting IDs that exist in the fetched set.
3. **No silent guessing.** Ambiguous salary currency or period means the salary is excluded and counted against the disclosure rate.
4. **No spend before approval.** No job API call is made until the plan passes Tier 2.

---

## Quickstart

### Prerequisites

- Python 3.11+
- A Google AI Studio key (`GEMINI_API_KEY`)
- Optional: `JOOBLE_API_KEY` for U.S. regional listings. Himalayas remote search works without a key.

### Install

```bash
git clone https://github.com/<your-username>/roleradar.git
cd roleradar

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your keys
```

### Run

```bash
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000**.

### Verify

```bash
curl http://localhost:8000/api/health
pytest -v
```

---

## Configuration

| Variable | Required | Default | Description |
| :--- | :-: | :--- | :--- |
| `GEMINI_API_KEY` | Yes | none | Google AI Studio key used for skill extraction and synthesis |
| `GEMINI_MODEL` | No | `gemini-2.5-flash` | Gemini model name |
| `JOOBLE_API_KEY` | No | none | Enables U.S. regional listings. Without it, only Himalayas remote results are returned |
| `DEFAULT_CURRENCY` | No | `USD` | Fallback currency for display before a user preference is set |

```env
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-2.5-flash
JOOBLE_API_KEY=your_jooble_api_key
DEFAULT_CURRENCY=USD
```

Never commit `.env`. Keep it in `.gitignore`.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Command Center UI |
| `GET` | `/api/health` | Service and API-key readiness |
| `POST` | `/api/runs` | Start a run for a query |
| `POST` | `/api/runs/{thread_id}/resume` | Resume an interrupted run with a clarification or an edited plan |
| `GET` | `/api/runs/{thread_id}` | Current graph state, checkpoint status and final report |
| `GET` / `PUT` | `/api/preferences` | Read or update user defaults (in-memory) |

### Example flow

```bash
# 1. Start a run
curl -X POST http://localhost:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{"query": "Data Analyst, Bangalore"}'
# -> {"thread_id": "...", "status": "interrupted", "interrupt": {...}}

# 2. Resume with an answer or an edited plan
curl -X POST http://localhost:8000/api/runs/<thread_id>/resume \
  -H "Content-Type: application/json" \
  -d '{"resume": {"approved": true}}'

# 3. Fetch the result
curl http://localhost:8000/api/runs/<thread_id>
```

> Request and response shapes above are illustrative. See the Pydantic models in `src/app/` for the exact schema.

---

## Deployment

RoleRadar ships with a `render.yaml` for single-service deployment on Render's free tier.

1. Push the repository to GitHub.
2. In Render, choose **New + → Blueprint** and select the repo.
3. Set `GEMINI_API_KEY` (and optionally `JOOBLE_API_KEY`) when prompted.
4. Render builds the app and starts Uvicorn on `$PORT`.

```yaml
services:
  - type: web
    name: roleradar
    runtime: python
    plan: free
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn src.app.main:app --host 0.0.0.0 --port $PORT
    healthCheckPath: /api/health
    envVars:
      - key: GEMINI_API_KEY
        sync: false
      - key: JOOBLE_API_KEY
        sync: false
```

Free-tier instances sleep when idle, so the first request after a pause can be slow.

---

## Limitations

- **State is process-local.** Checkpoints and preferences live in memory, so a restart or redeploy clears paused runs and saved currency. Swap in a persistent LangGraph checkpointer and store (for example Postgres or Redis) for multi-instance or durable use.
- **Regional coverage.** Jooble is used for U.S. regional listings; Himalayas returns worldwide remote roles regardless of the selected state. Non-U.S. queries may rely mostly on remote listings, and `run_notes` will say so.
- **Salary data is sparse.** Many postings omit pay. Briefs report the disclosure rate and confidence so thin samples are visible rather than hidden.
- **Third-party API limits.** Jooble and Himalayas rate limits and terms apply.

---

## Roadmap

- [ ] Persistent checkpointer and preference store
- [ ] Additional job sources
- [ ] Multi-currency conversion with a dated exchange-rate source
- [ ] Scheduled runs and brief diffing over time

---

## Testing

```bash
pytest -v
```

---

## License

Add your license here (for example MIT) and include a `LICENSE` file.
