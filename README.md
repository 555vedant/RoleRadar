# Talent Market Scout

Talent Market Scout turns a hiring request into a source-linked talent brief. It is a single-root deployment: one FastAPI process serves the LangGraph API and the self-contained Command Center at `/`. The workflow pauses for clarification when role/location scope is ambiguous and always asks for approval of the search plan before calling a job source.

## What makes the output evidence-backed

- Job listings are combined from U.S.-based Jooble regional searches and worldwide Himalayas remote coverage. The UI states this scope before search; remote searches use Himalayas without a country restriction, while on-site searches do not query the remote-only source.
- A selected seniority is checked against source level metadata, title markers, and explicit experience requirements after retrieval, including Jooble results that do not support a seniority query parameter. Postings without enough level evidence are excluded and noted; source-side filters are treated as hints, not proof.
- Demand summarizes observed posting count, source-provided posting-date recency, and top named employers, each linked to its supporting posting IDs.
- Every posting has a source URL and stable source ID. Unsafe or missing URLs are omitted with a run-note caveat. Skills and salary insights carry the posting IDs that support them; the UI opens the original HTTPS URLs. Source postings may expire when closed.
- LLMs, when enabled, extract skills from bounded posting batches and may format the approved search as a LangChain tool call. That call is validated against the human-approved plan before execution. A deterministic taxonomy fallback is used if no key is configured or extraction fails. The LLM is never asked to calculate statistics.
- Python/NumPy compute posting-level skill counts, salary disclosure, annualized pay, median, and linear-interpolated Q1/Q3/IQR. Each disclosed range is represented by its midpoint; a one-sided disclosure is treated as a point value. Hourly, daily, weekly, monthly, and annual ranges normalize to annual pay (2,080 hours, 260 days, 52 weeks, 12 months). These assumptions are included in run notes. Frankfurter supplies live FX rates when source and requested currencies differ; failed or missing rates exclude the observation and are noted.
- Confidence is based on distinct supporting postings: **High ≥20**, **Medium 8–19**, **Low 1–7**. The thresholds are evidence-volume indicators, not probability estimates.
- “Hiring outlook” is deliberately labeled as an observed-listing proxy. It is not a claim about the full market, candidate competition, or talent supply.

## Run locally

Requires Python 3.11 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn src.app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). API documentation is at `/docs`; liveness is at `/api/health`.

The UI submits to the same origin. The API also supports:

- `POST /api/runs` — JSON with `role`, `location`, optional `seniority`, `work_mode`, `employment_type`, `currency`, `target_postings` (1–500), and `user_id`. Alternatively submit `query: "Data Analyst, Bangalore"`.
- `GET /api/runs/{thread_id}` — run status, pause payload, or completed JSON brief.
- `POST /api/runs/{thread_id}/resume` — `{ "answers": ..., "role": "...", "location": "..." }` for clarification, or `{ "approved": true, "plan": { ... } }` for plan approval. Declining with `{ "approved": false }` cancels before retrieval.
- `GET /api/runs/{thread_id}/events?after=0` — ordered node-transition telemetry for polling clients.

The graph uses LangGraph `MemorySaver` for resumable thread checkpoints and an in-process `InMemoryStore` for cross-run currency preference by `user_id`. These are process-local: use a durable checkpointer/store and a shared run registry before horizontal scaling or restart-resilient production use.

## Providers and configuration

Copy `.env.example` to `.env`. No secrets are committed.

- **Job sources:** Set `JOOBLE_API_KEY` for U.S.-based Jooble regional results. This integration skips Jooble for non-U.S. locations and for remote searches; `JOOBLE_COUNTRY` can further restrict the configured account and a mismatch is noted. `JOOBLE_RADIUS` optionally supplies the search radius. Himalayas is queried keylessly for worldwide remote coverage without a country filter; on-site and hybrid searches do not query it. Supported seniority values are sent to Himalayas, then source metadata, explicit title/experience mismatches, and unverifiable postings are checked locally across both providers. Jooble does not consistently label work arrangement, so on-site results exclude explicitly remote/hybrid listings but may include unmarked regional listings. The approved plan's date window is applied locally using Jooble's last-updated date and Himalayas' publication date; dated postings outside it are excluded, and undated postings are retained with an explicit caveat. Set `HIMALAYAS_API_KEY` only when you have an optional Bearer key. Both sources use bounded timeouts/retries, and results are deduplicated by canonical URL and company/title/location.
- **Salary normalization:** Currency, range, and pay period are retained per posting. Himalayas values without an explicit period remain disclosed in the raw evidence but are excluded from annual statistics rather than assigned a guessed period. Unparseable Jooble salary text is likewise retained and excluded from computed bands.
- **LLM extraction:** Set `GEMINI_API_KEY` from Google AI Studio and optionally `GEMINI_MODEL` (default `gemini-2.5-flash`). Without a key, the deterministic skill alias taxonomy runs locally. No salary or percentage arithmetic is sent to or produced by an LLM.
- **Currency:** `DEFAULT_CURRENCY` is the fallback preference. Differing currencies use Frankfurter’s public FX endpoint. FX rates are cached per process for the life of the process.

Either provider can be rate-limited or unavailable; a failure from one source does not prevent using the other, and source/coverage caveats are included in run notes. Provider-reported totals remain separate from the deduplicated posting count. Search broadening is capped at two retries. There is no claim of complete job-market coverage.

## Deploy from repository root

The root `render.yaml` and `Procfile` both start the same service:

```sh
uvicorn src.app.main:app --host 0.0.0.0 --port $PORT
```

Set secrets as deployment environment variables, not in source control. The `MemorySaver`, `InMemoryStore`, telemetry, and API run registry are process-local and intended for a single instance/demo deployment. For multi-instance production, replace these with shared durable implementations and add authentication/rate limiting appropriate to the deployment.

## Tests

```powershell
python -m pytest -q
```

Focused tests cover salary normalization/quantiles, evidence-safe skill counts, confidence cutoffs, both human pauses, bounded retries, and `Send` batch partitioning over 200 postings. No live API or LLM credentials are needed.

## Sample runs

`samples/` contains JSON and Markdown no-result snapshots for the two assessment prompts. They demonstrate that the clear request bypasses clarification, the broad request asks targeted questions, and zero observations do not produce invented salary/skill claims. Himalayas can be queried keylessly, so these static snapshots do not imply that a live lookup will return no postings. Real results vary by provider and date; these artifacts are not presented as live market research.

## Demo walkthrough

The UI includes an interactive clarification card, editable search-plan approval card, evidence-linked confidence findings, hiring outlook and recommendations, a single provider-coverage notice, source drawers, and one-click JSON/Markdown exports. A short interview walkthrough can demonstrate:

1. `Data Analyst, Bangalore`: no ambiguity interruption; review/approve plan.
2. `Engineer, Texas`: answer role and geography questions; then review/approve plan.
3. Open an insight's evidence drawer and export the final brief.

No screen recording or hosted URL is included in this repository.
