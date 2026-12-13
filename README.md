```text
 ____       _      ____           _
|  _ \ ___ | | ___|  _ \ __ _  __| | __ _ _ __
| |_) / _ \| |/ _ \ |_) / _` |/ _` |/ _` | '__|
|  _ < (_) | |  __/  _ < (_| | (_| | (_| | |
|_| \_\___/|_|\___|_| \_\__,_|\__,_|\__,_|_|
```

# RoleRadar — Talent Market Intelligence Command Center

**RoleRadar** is a production-grade, neuro-symbolic **Talent Market Scout Agent** built with **LangGraph** and **FastAPI**. It transforms natural-language hiring or job-search queries (e.g., `"Data Analyst, Bangalore"` or `"Senior Backend Engineer, Texas"`) into deterministic, evidence-backed executive market intelligence briefs.

By combining **hybrid multi-source job aggregation** (Jooble + Himalayas), **two-tier Human-in-the-Loop (HITL) control**, **parallel LLM map-reduce extraction**, and **deterministic Python statistics**, RoleRadar eliminates LLM math hallucinations and grounds every salary band and skill insight in verifiable job posting IDs.

---

## Key Capabilities

* **Neuro-Symbolic Architecture (Zero Math Hallucinations):**
  * **LLM Workers (`LangGraph Send()`):** Concurrently extract canonical skill mentions and supporting posting IDs from job descriptions; they do not estimate seniority, salary, or statistics.
  * **Deterministic Python Analytics:** Computes exact medians, middle-50% interquartile ranges (IQR), annualizations, salary disclosure rates, and confidence scores (`High` / `Medium` / `Low`). Salary currency and pay period must be available from the source; missing or ambiguous values are excluded, never guessed from the selected currency or location.
* **Unified Multi-Source Job Fetching (`Jooble` + `Himalayas`):**
  * Queries **Jooble** for U.S. regional listings and **Himalayas** for worldwide remote listings without a country filter; U.S. state selection does not restrict Himalayas results.
  * Applies canonical URL and `(company, title, location)` deduplication while surfacing regional/currency caveats in `run_notes`.
* **Two-Tier Human-in-the-Loop (HITL) Interrupts:**
  * **Tier 1 (Ambiguity Clarification):** Pauses execution via LangGraph `interrupt()` when a role or location is underspecified (e.g., `"Engineer, Texas"`), prompting the user with tailored options before resuming via `Command(resume=...)`.
  * **Tier 2 (Editable Search Plan Approval):** Presents role, location, title variants, result limit, date window, work mode, seniority, and employment type for inline user editing before API calls.
* **Cross-Session Memory (`LangGraph Store` + `MemorySaver`):**
  * Keeps paused runs resumable and remembers the selected currency by user ID in process-local memory; preferences are not durable across service restarts.
* **Executive Command Center UI:**
  * Single-file, zero-build frontend (`src/app/static/index.html`) served directly by FastAPI with dark/light modes, live pipeline progress stepper, interactive `[Evidence: ID]` drill-down drawer, and 1-click `.md` / `.json` exports.

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
|                         RoleRadar Command Center UI                         |
|     (Tailwind CSS • Alpine.js • Lucide Icons • Plus Jakarta Sans/Mono)      |
+--------------------------------------+--------------------------------------+
                                       | REST / JSON
                                       v
+-----------------------------------------------------------------------------+
|                            FastAPI Backend Server                           |
|   POST /api/runs   •   POST /api/runs/{thread_id}/resume   •   /api/health  |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                        LangGraph Orchestration Engine                       |
|                                                                             |
|  [1. Parse & Clarify] ──(Ambiguous?)──> (( Tier 1 HITL Interrupt ))         |
|          │                                                                  |
|          v                                                                  |
|  [2. Build Search Plan] ──────────────> (( Tier 2 HITL Plan Approval ))     |
|          │                                                                  |
|          v                                                                  |
|  [3. Unified Fetch Tool] ──> Jooble API (Regional) + Himalayas API (Remote) |
|          │                   └─> Canonical Deduplication & Normalization    |
|          v                                                                  |
|  [4. Sparse Results?] ───(Yes, <= 2 retries)──> [Broaden Query & Re-Fetch]  |
|          │ (No)                                                             |
|          v                                                                  |
|  [5. Map-Reduce Extraction] ──> LangGraph Send() Parallel LLM Workers       |
|          │                                                                  |
|          v                                                                  |
|  [6. Deterministic Analytics] ──> Python Medians, IQR, Disclosure & Signals |
|          │                                                                  |
|          v                                                                  |
|  [7. Report Synthesis] ──> Validated Pydantic JSON + Evidence-Cited Brief   |
+-----------------------------------------------------------------------------+
```

---

##  Quickstart (Local Development)

### 1. Prerequisites
* **Python 3.11+**
* Google AI Studio API key (`GEMINI_API_KEY`) for Gemini extraction
* Optional: `JOOBLE_API_KEY` for U.S. regional listings; Himalayas remote search works without a key

### 2. Installation
```bash
git clone https://github.com/<your-username>/roleradar.git
cd roleradar

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy the example environment file and add your keys:
```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-2.5-flash
JOOBLE_API_KEY=your_jooble_api_key
DEFAULT_CURRENCY=USD
```

### 4. Run the Server
```bash
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```
Open **`http://localhost:8000`** in your browser to launch the **RoleRadar Command Center**.

---

##  One-Click Cloud Deployment (Render Free Tier)

RoleRadar is configured for single-service deployment on **Render** using `render.yaml` (`plan: free`, no credit card required).

1. Push this repository to GitHub.
2. In your Render Dashboard, click **New + → Blueprint** and select your repository.
3. Render automatically reads `render.yaml`, builds dependencies, and starts Uvicorn bound to `$PORT`.
4. Paste your `OPENAI_API_KEY` (and optional `JOOBLE_API_KEY`) when prompted.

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
      - key: OPENAI_API_KEY
        sync: false
      - key: JOOBLE_API_KEY
        sync: false
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the single-file RoleRadar Command Center UI |
| `GET` | `/api/health` | Health check endpoint returning service & API readiness |
| `POST` | `/api/runs` | Starts a new LangGraph market scout run for a query |
| `POST` | `/api/runs/{thread_id}/resume` | Resumes an interrupted run (`Command(resume=...)`) with clarification or edited plan |
| `GET` | `/api/runs/{thread_id}` | Fetches current graph state, checkpoint status, and final report |
| `GET` / `PUT` | `/api/preferences` | Reads or updates persistent user defaults in `LangGraph Store` |



---

## Running Tests

```bash
pytest -v
```