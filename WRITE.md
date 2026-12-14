# RoleRadar

RoleRadar turns a job-market query into an evidence-linked brief showing observed postings, salary insights, in-demand skills, and hiring activity. The results describe the collected listings, not a complete census of the job market.

## How the pipeline works

1. FastAPI receives a search request in `src/app/main.py`; `start_run()` starts the LangGraph run.
2. The graph validates the role and location. If either is ambiguous, it pauses for clarification.
3. It drafts a search plan and waits for approval before fetching listings.
4. `fetch_postings()` calls the provider in `src/app/jobs.py`, which queries applicable sources, normalizes results, and removes duplicates.
5. Postings are split into batches. Gemini extracts skill mentions and supporting posting IDs; it does not calculate statistics. If Gemini is unavailable or extraction fails, deterministic taxonomy matching is used.
6. Python computes salary and demand statistics, then assembles the final brief with source postings and limitations.

## Design and trade-offs

- The frontend and backend live in one repository. FastAPI serves the single-file frontend at `/`, avoiding a separate frontend build and deployment.
- Job coverage depends on the sources: Jooble is used for U.S. regional listings; Himalayas provides worldwide remote listings. Results can be sparse and provider limitations are shown in the report.
- Gemini skill extraction is optional because a deterministic fallback is available. Salary data without a usable currency and pay period is excluded rather than guessed.
- Cross-session currency preferences are process-local and do not persist across service restarts.

## Setup for reviewers

- Requires Python 3.11 or newer.
- Install dependencies with `pip install -r requirements.txt`.
- Set `GEMINI_API_KEY` to enable Gemini skill extraction; without it, the deterministic fallback is used.
- `JOOBLE_API_KEY` is optional and enables Jooble listings. Himalayas remote search works without a key.
- Start locally with `uvicorn src.app.main:app --reload`, then open `http://localhost:8000`.
- Run tests with `pytest -v`.

## One-minute demo

Enter **Engineer, Texas** to show the clarification step. Specify **Software Engineer**, review and approve the proposed search plan, then show the results. Open an evidence link to trace a finding back to its supporting job postings.
