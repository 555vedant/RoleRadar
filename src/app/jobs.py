"""Public job-board adapters and the LangChain search tool."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from src.app.models import JobPosting, JobSearchResult, SearchPlan


class JobProviderError(RuntimeError):
    """A public job source failed or returned an unusable response."""


COUNTRY_CURRENCY = {
    "au": "AUD",
    "br": "BRL",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "za": "ZAR",
    "us": "USD",
}

LOCATION_COUNTRY_HINTS = {
    "au": ("australia", "sydney", "melbourne", "brisbane", "perth"),
    "ca": ("canada", "toronto", "vancouver", "montreal", "calgary"),
    "de": ("germany", "berlin", "munich", "hamburg"),
    "fr": ("france", "paris", "lyon"),
    "gb": ("united kingdom", "england", "london", "manchester", "scotland"),
    "in": (
        "india",
        "bangalore",
        "bengaluru",
        "mumbai",
        "new delhi",
        "hyderabad",
        "pune",
        "chennai",
    ),
    "it": ("italy", "rome", "milan"),
    "nl": ("netherlands", "amsterdam", "rotterdam"),
    "nz": ("new zealand", "auckland", "wellington"),
    "pl": ("poland", "warsaw", "krakow"),
    "sg": ("singapore",),
    "za": ("south africa", "johannesburg", "cape town"),
    "us": (
        "united states",
        "usa",
        "texas",
        "austin",
        "houston",
        "dallas",
        "san antonio",
        "california",
        "new york",
        "new york city",
        "florida",
        "chicago",
        "seattle",
        "boston",
        "denver",
        "phoenix",
        "philadelphia",
        "san francisco",
        "los angeles",
        "washington dc",
        "atlanta",
        "miami",
        "portland",
        "detroit",
        "minneapolis",
        "nashville",
        "charlotte",
        "raleigh",
        "pittsburgh",
        "san diego",
        "sacramento",
        "las vegas",
        "salt lake city",
        "new jersey",
        "illinois",
        "georgia",
        "arizona",
        "colorado",
        "ohio",
        "oregon",
        "virginia",
        "washington state",
        "massachusetts",
        "north carolina",
        "south carolina",
        "michigan",
        "minnesota",
        "tennessee",
        "missouri",
        "maryland",
        "wisconsin",
        "indiana",
        "utah",
        "nevada",
        "kentucky",
        "alabama",
        "louisiana",
        "oklahoma",
        "connecticut",
        "iowa",
        "arkansas",
        "kansas",
        "mississippi",
        "new mexico",
        "nebraska",
        "idaho",
        "west virginia",
        "hawaii",
        "new hampshire",
        "maine",
        "rhode island",
        "montana",
        "delaware",
        "south dakota",
        "north dakota",
        "alaska",
        "wyoming",
    ),
}

_US_STATE_CODES = (
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
)

_TRACKING_QUERY_KEYS = {
    "fbclid",
    "gclid",
    "ref",
    "referrer",
    "source",
}
_CURRENCY_CODES = {
    "AUD",
    "BRL",
    "CAD",
    "EUR",
    "GBP",
    "INR",
    "JPY",
    "CHF",
    "CNY",
    "HKD",
    "KRW",
    "MXN",
    "NZD",
    "NOK",
    "PLN",
    "SEK",
    "SGD",
    "THB",
    "TRY",
    "AED",
    "IDR",
    "PHP",
    "MYR",
    "ILS",
    "USD",
    "ZAR",
}
_CURRENCY_SYMBOLS = {
    "€": "EUR",
    "£": "GBP",
    "₹": "INR",
    "zł": "PLN",
}


def _positive_int(value: str) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _clean_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return ""


def _field_text(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("display_name", "name", "city", "region", "country", "value"):
            text = _clean_text(value.get(key))
            if text:
                return text
        return ""
    return _clean_text(value)


def _restriction_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        text = _field_text(value)
        if text:
            return text
        return ", ".join(
            part for part in (_restriction_text(item) for item in value.values()) if part
        )
    if isinstance(value, list):
        return ", ".join(
            text for text in (_restriction_text(item) for item in value) if text
        )
    return ""


def _safe_job_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError:
        return None
    if parsed.scheme.casefold() != "https" or not hostname:
        return None
    if parsed.username or parsed.password:
        return None
    return value


def _first_safe_job_url(*values: Any) -> str | None:
    for value in values:
        url = _safe_job_url(value)
        if url:
            return url
    return None


def canonical_job_url(value: str) -> str:
    """Drop URL fragments and common tracking parameters for stable deduplication."""
    parsed = urlsplit(str(value))
    host = (parsed.hostname or "").casefold()
    if host.startswith("www."):
        host = host[4:]
    port = parsed.port
    netloc = f"{host}:{port}" if port and port != 443 else host
    path = re.sub(r"/{2,}", "/", parsed.path).rstrip("/") or "/"
    query = [
        (key, val)
        for key, val in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.casefold().startswith("utm_")
        and key.casefold() not in _TRACKING_QUERY_KEYS
    ]
    return urlunsplit(
        (parsed.scheme.casefold(), netloc, path, urlencode(sorted(query)), "")
    )


def _normalized_key(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold()
    return " ".join(re.findall(r"\w+", text))


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Keep the first source record for a URL or matching employer/title/location tuple."""
    result: list[JobPosting] = []
    seen_urls: set[str] = set()
    seen_details: set[tuple[str, str, str]] = set()
    for posting in postings:
        url_key = canonical_job_url(posting.url.unicode_string())
        detail_key = (
            _normalized_key(posting.company),
            _normalized_key(posting.title),
            _normalized_key(posting.location),
        )
        has_detail_key = all(detail_key)
        if url_key in seen_urls or (has_detail_key and detail_key in seen_details):
            continue
        seen_urls.add(url_key)
        if has_detail_key:
            seen_details.add(detail_key)
        result.append(posting)
    return result


def _country_for_location(location: str) -> str | None:
    normalized = location.casefold()
    for country, hints in LOCATION_COUNTRY_HINTS.items():
        if any(hint in normalized for hint in hints):
            return country
    if re.search(r"(?<!\w)(?:u\.s\.a?\.?|usa|us)(?!\w)", normalized):
        return "us"
    if any(
        re.search(r"(?<!\w)" + code.casefold() + r"(?!\w)", normalized)
        for code in _US_STATE_CODES
    ):
        return "us"
    return None


def _configured_country(value: str) -> str | None:
    normalized = value.strip().casefold()
    aliases = {
        "australia": "au",
        "brazil": "br",
        "canada": "ca",
        "france": "fr",
        "germany": "de",
        "india": "in",
        "italy": "it",
        "netherlands": "nl",
        "new zealand": "nz",
        "poland": "pl",
        "singapore": "sg",
        "south africa": "za",
        "uk": "gb",
        "united kingdom": "gb",
        "united states": "us",
        "usa": "us",
    }
    if normalized in aliases:
        return aliases[normalized]
    return normalized if normalized in COUNTRY_CURRENCY else None


def _normalize_date(value: Any) -> str | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        timestamp = float(value)
        if timestamp > 10_000_000_000:
            timestamp /= 1000
        try:
            return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    text = _clean_text(value)
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return text


def _within_date_window(value: str | None, days: int) -> bool | None:
    if not value:
        return None
    try:
        posted_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if posted_at.tzinfo is None:
        posted_at = posted_at.replace(tzinfo=timezone.utc)
    posted_date = posted_at.astimezone(timezone.utc).date()
    today = datetime.now(timezone.utc).date()
    return today - timedelta(days=days) <= posted_date <= today


def _salary_period(value: Any) -> str | None:
    text = _clean_text(value).casefold().replace("_", " ")
    if not text:
        return None
    if re.search(r"\b(?:hour|hourly|hr)\b|per hour|per hr|/(?:hr|hour)\b", text):
        return "hour"
    if re.search(r"\b(?:day|daily)\b|per day|/day\b", text):
        return "day"
    if re.search(r"\b(?:week|weekly)\b|per week|/week\b", text):
        return "week"
    if re.search(r"\b(?:month|monthly)\b|per month|/month\b", text):
        return "month"
    if re.search(
        r"\b(?:year|annual|annually|yearly)\b|per year|per annum|/year\b",
        text,
    ):
        return "year"
    return None


def _parse_jooble_salary(
    value: Any, country: str | None
) -> tuple[float | None, float | None, str | None, str | None, str | None]:
    raw = _clean_text(value)
    if isinstance(value, dict):
        lower = _number(value.get("min") or value.get("minSalary"))
        upper = _number(value.get("max") or value.get("maxSalary"))
        currency = _currency_code(value.get("currency"))
        period = _salary_period(value.get("period") or value.get("salaryPeriod"))
        raw = " - ".join(str(item) for item in (lower, upper) if item is not None)
        if currency:
            raw = f"{raw} {currency}".strip()
        return lower, upper, currency or COUNTRY_CURRENCY.get(country or ""), period, raw or None

    text = raw
    period = _salary_period(text)
    currency = _currency_code(text)
    if currency is None:
        for symbol, code in _CURRENCY_SYMBOLS.items():
            if symbol in text:
                currency = code
                break
    if currency is None and "$" in text and country in {"au", "ca", "nz", "us"}:
        currency = COUNTRY_CURRENCY[country]

    matches = re.findall(
        r"(?<![\w])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*[kK]?",
        text,
    )
    values: list[float] = []
    for match in matches[:2]:
        multiplier = 1000 if match.casefold().rstrip().endswith("k") else 1
        numeric = re.sub(r"[,\s kK]", "", match)
        try:
            values.append(float(numeric) * multiplier)
        except ValueError:
            continue
    lower = min(values) if values else None
    upper = max(values) if values else None
    if not raw:
        raw = None
    return lower, upper, currency, period, raw


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").strip())
        except ValueError:
            return None
    return None


def _currency_code(value: Any) -> str | None:
    text = _clean_text(value).upper()
    if text in _CURRENCY_CODES:
        return text
    if re.fullmatch(r"[A-Z]{3}", text):
        return text
    match = re.search(
        r"\b(" + "|".join(sorted(_CURRENCY_CODES)) + r")\b",
        text,
    )
    return match.group(1) if match else None


def _payload_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows: Any = payload.get("jobs", payload.get("results"))
        if rows is None and isinstance(payload.get("data"), dict):
            rows = payload["data"].get("jobs", payload["data"].get("results"))
        if rows is None:
            return []
    else:
        raise JobProviderError("Job provider returned an unsupported JSON response.")
    if not isinstance(rows, list):
        raise JobProviderError("Job provider returned an invalid jobs collection.")
    return [row for row in rows if isinstance(row, dict)]


def _stable_id(source: str, raw_id: Any, url: str) -> str:
    source_id = _clean_text(raw_id)
    if not source_id:
        source_id = hashlib.sha256(canonical_job_url(url).encode("utf-8")).hexdigest()[:20]
    return f"{source.casefold()}:{source_id}"


def gemini_chat_model(*, temperature: float = 0, timeout: int = 20) -> Any:
    """Build the configured Google AI Studio chat model."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=api_key,
        temperature=temperature,
        timeout=timeout,
        max_retries=1,
    )


class JobProvider:
    """Combines regional Jooble results with Himalayas remote coverage."""

    def __init__(self) -> None:
        self.jooble_key = os.getenv("JOOBLE_API_KEY", "").strip()
        self.jooble_country = _configured_country(os.getenv("JOOBLE_COUNTRY", ""))
        self.jooble_radius = _positive_int(os.getenv("JOOBLE_RADIUS", ""))
        self.himalayas_key = os.getenv("HIMALAYAS_API_KEY", "").strip()
        self.name = "Jooble + Himalayas"

    def search(self, plan: SearchPlan) -> JobSearchResult:
        postings: list[JobPosting] = []
        sources_queried: list[str] = []
        totals: dict[str, int] = {}
        caveats = [
            "This integration uses Jooble for U.S.-based regional listings only; Jooble does not provide non-U.S. coverage here.",
            "Himalayas is searched worldwide for remote listings without a country filter; it does not represent local on-site openings.",
            "The date window uses Jooble's last-updated timestamps and Himalayas' publication dates.",
            "Merged postings are deduplicated by canonical URL and company/title/location; Jooble records take precedence on duplicates.",
            "Jooble totalCount is source-reported; Himalayas counts are fetched records, and provider counts are not additive after deduplication.",
            "Job links are carried through from the source and may expire when a posting closes or is removed.",
        ]
        target_country = _country_for_location(plan.location)
        work_mode = (plan.work_mode or "").strip().casefold().replace("_", "-")
        is_remote = work_mode == "remote"
        is_on_site = work_mode in {"on-site", "onsite"}
        is_hybrid = work_mode == "hybrid"
        requested_seniority = _requested_seniority(plan.seniority)
        if plan.seniority and requested_seniority is None:
            caveats.append(
                f"The requested seniority value {plan.seniority!r} is not recognized; no seniority filter was applied."
            )

        if is_remote:
            caveats.append(
                "Jooble was not queried because this is a remote search; Himalayas provides worldwide remote coverage."
            )
        elif target_country != "us":
            caveats.append(
                "Jooble was skipped because this integration only searches U.S. locations; the requested location was not identified as being in the United States."
            )
        elif not self.jooble_key:
            caveats.append("Jooble was skipped because JOOBLE_API_KEY is not configured.")
        elif (
            self.jooble_country
            and self.jooble_country != target_country
        ):
            caveats.append(
                f"Jooble was skipped because configured country {self.jooble_country.upper()} "
                f"does not match the requested location country {target_country.upper()}."
            )
        else:
            sources_queried.append("Jooble")
            try:
                jooble_postings, jooble_total, invalid_links = self._search_jooble(
                    plan, target_country
                )
                postings.extend(jooble_postings)
                if jooble_total is not None:
                    totals["Jooble"] = jooble_total
                if invalid_links:
                    caveats.append(
                        f"{invalid_links} Jooble listing(s) were omitted because the source did not provide a safe HTTPS job link."
                    )
            except JobProviderError as exc:
                caveats.append(str(exc))

        if is_hybrid:
            caveats.append(
                "Hybrid results include only Jooble listings that explicitly mention hybrid work; missing work-arrangement labels cannot be verified."
            )
        if is_on_site:
            caveats.append(
                "Jooble does not consistently label work arrangement; unmarked U.S. regional listings are included, while explicitly remote or hybrid listings are excluded."
            )
        if is_on_site or is_hybrid:
            caveats.append(
                "Himalayas was not queried because it supplies remote listings, not on-site or hybrid inventory."
            )
        else:
            sources_queried.append("Himalayas")
            if plan.seniority and requested_seniority == "lead":
                caveats.append(
                    "Himalayas has no exact Lead / Principal seniority filter; returned titles are checked locally."
                )
            try:
                (
                    remote_postings,
                    remote_total,
                    missing_salary_period,
                    invalid_links,
                ) = self._search_himalayas(plan)
                postings.extend(remote_postings)
                totals["Himalayas"] = remote_total
                if missing_salary_period:
                    caveats.append(
                        "Himalayas salary values without an explicit pay period are retained as disclosed "
                        "but excluded from annual salary statistics."
                    )
                if invalid_links:
                    caveats.append(
                        f"{invalid_links} Himalayas listing(s) were omitted because no safe HTTPS application or job link was available."
                    )
            except JobProviderError as exc:
                caveats.append(str(exc))

        unique = deduplicate_postings(postings)
        unique = [
            posting for posting in unique if _matches_work_mode(posting, plan.work_mode)
        ]
        if plan.posted_within_days is not None:
            dated: list[JobPosting] = []
            unknown_dates = 0
            excluded_dates = 0
            for posting in unique:
                within_window = _within_date_window(
                    posting.posted_at, plan.posted_within_days
                )
                if within_window is None:
                    unknown_dates += 1
                    dated.append(posting)
                elif within_window:
                    dated.append(posting)
                else:
                    excluded_dates += 1
            if unknown_dates:
                caveats.append(
                    f"{unknown_dates} postings without a usable date were retained but could not be verified against the {plan.posted_within_days}-day search window."
                )
            if excluded_dates:
                caveats.append(
                    f"{excluded_dates} postings outside the {plan.posted_within_days}-day search window were excluded."
                )
            unique = dated
        unique, seniority_excluded, unclassified_seniority = _filter_seniority(
            unique, plan.seniority
        )
        if seniority_excluded:
            caveats.append(
                f"{seniority_excluded} posting(s) with explicit title or experience seniority that did not match {plan.seniority!r} were excluded."
            )
        if unclassified_seniority and plan.seniority and requested_seniority:
            caveats.append(
                f"{unclassified_seniority} posting(s) without explicit seniority evidence in their title or description were excluded to avoid an unverified level match."
            )
        return JobSearchResult(
            postings=unique[: plan.target_postings],
            sources_queried=sources_queried,
            provider_totals=totals,
            source_caveats=caveats,
        )

    def _request_json(
        self,
        source: str,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        last_error: Exception | None = None
        request = httpx.get if method.upper() == "GET" else httpx.post
        for attempt in range(3):
            try:
                request_kwargs: dict[str, Any] = {
                    "params": params,
                    "timeout": httpx.Timeout(12.0, connect=4.0),
                    "headers": {
                        "User-Agent": "Joveo-Talent-Market-Scout/1.0",
                        **(headers or {}),
                    },
                }
                if body is not None:
                    request_kwargs["json"] = body
                response = request(url, **request_kwargs)
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < 2:
                        retry_after = response.headers.get("Retry-After")
                        try:
                            delay = min(max(float(retry_after or 0), 0), 5)
                        except ValueError:
                            delay = 0
                        time.sleep(max(delay, 0.4 * (2**attempt)))
                        continue
                response.raise_for_status()
                try:
                    return response.json()
                except ValueError:
                    raise JobProviderError(
                        f"{source} returned invalid JSON."
                    ) from None
            except httpx.TimeoutException as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.4 * (2**attempt))
            except httpx.HTTPStatusError as exc:
                raise JobProviderError(
                    f"{source} returned HTTP {exc.response.status_code}."
                ) from None
            except httpx.RequestError as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.4 * (2**attempt))
        error_type = type(last_error).__name__ if last_error else "UnknownError"
        raise JobProviderError(
            f"{source} request failed after 3 attempts ({error_type})."
        )

    def _search_jooble(
        self, plan: SearchPlan, country: str | None
    ) -> tuple[list[JobPosting], int | None, int]:
        if not self.jooble_key:
            return [], None, 0
        url = f"https://jooble.org/api/{quote(self.jooble_key, safe='')}"
        candidate_limit = plan.target_postings + (
            min(50, plan.target_postings) if plan.seniority else 0
        )
        page_size = min(50, candidate_limit)
        pages_needed = max(1, (candidate_limit + page_size - 1) // page_size)
        queries = list(dict.fromkeys(plan.title_variants or [plan.role]))[:3]
        results: list[JobPosting] = []
        total_count: int | None = None
        invalid_links = 0
        for query in queries:
            for page in range(1, pages_needed + 1):
                payload = self._request_json(
                    "Jooble",
                    "POST",
                    url,
                    body={
                        "keywords": query,
                        "location": plan.location,
                        "page": page,
                        "ResultOnPage": page_size,
                        **(
                            {"radius": self.jooble_radius}
                            if self.jooble_radius is not None
                            else {}
                        ),
                    },
                )
                if not isinstance(payload, dict):
                    raise JobProviderError("Jooble returned an invalid response object.")
                raw_total = payload.get("totalCount")
                if total_count is None:
                    try:
                        total_count = int(raw_total) if raw_total is not None else None
                    except (TypeError, ValueError):
                        total_count = None
                rows = payload.get("jobs", [])
                if not isinstance(rows, list):
                    raise JobProviderError("Jooble returned an invalid jobs collection.")
                if not rows:
                    break
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    url_value = _safe_job_url(row.get("link"))
                    if not url_value:
                        invalid_links += 1
                        continue
                    salary_min, salary_max, currency, period, salary_raw = (
                        _parse_jooble_salary(row.get("salary"), country)
                    )
                    results.append(
                        JobPosting(
                            id=_stable_id("jooble", row.get("id"), url_value),
                            title=_field_text(row.get("title")) or "Untitled role",
                            company=_field_text(row.get("company")) or None,
                            location=_field_text(row.get("location")) or plan.location,
                            employment_type=_field_text(row.get("type")) or None,
                            seniority=_field_text(row.get("seniority")) or None,
                            url=url_value,
                            description=_field_text(row.get("snippet"))[:12000],
                            posted_at=_normalize_date(row.get("updated")),
                            salary_min=salary_min,
                            salary_max=salary_max,
                            salary_currency=currency or COUNTRY_CURRENCY.get(country or ""),
                            salary_period=period,
                            salary_raw=salary_raw,
                            source="Jooble",
                        )
                    )
                    if len(results) >= candidate_limit:
                        return results[:candidate_limit], total_count, invalid_links
                if len(rows) < page_size:
                    break
        return results[:candidate_limit], total_count, invalid_links

    def _search_himalayas(
        self, plan: SearchPlan
    ) -> tuple[list[JobPosting], int, bool, int]:
        candidate_limit = plan.target_postings + (
            min(50, plan.target_postings) if plan.seniority else 0
        )
        limit = min(100, candidate_limit)
        pages_needed = max(1, (candidate_limit + limit - 1) // limit)
        params: dict[str, Any] = {
            "q": plan.role,
            "limit": limit,
        }
        api_seniority = _himalayas_seniority_filter(plan.seniority)
        if api_seniority:
            params["seniority"] = api_seniority
        if plan.employment_type:
            params["employment_type"] = plan.employment_type
        headers = (
            {"Authorization": f"Bearer {self.himalayas_key}"}
            if self.himalayas_key
            else {}
        )
        results: list[JobPosting] = []
        missing_salary_period = False
        invalid_links = 0
        endpoint = "https://himalayas.app/jobs/api/search"
        for page in range(pages_needed):
            params["offset"] = page * limit
            payload = self._request_json(
                "Himalayas", "GET", endpoint, params=params, headers=headers
            )
            rows = _payload_rows(payload)
            if not rows:
                break
            for row in rows:
                url_value = _first_safe_job_url(
                    row.get("applicationLink"),
                    row.get("guid"),
                    row.get("url"),
                )
                if not url_value:
                    invalid_links += 1
                    continue
                restrictions = _restriction_text(row.get("locationRestrictions"))
                if not restrictions:
                    restrictions = _restriction_text(row.get("timezoneRestrictions"))
                location = f"Remote: {restrictions}" if restrictions else "Remote"
                raw_min = row.get("minSalary")
                raw_max = row.get("maxSalary")
                salary_min = _number(raw_min)
                salary_max = _number(raw_max)
                salary_currency = _currency_code(row.get("currency"))
                raw_period = row.get("salaryPeriod") or row.get("salary_period")
                salary_period = _salary_period(raw_period)
                salary_raw = None
                if raw_min is not None or raw_max is not None:
                    salary_raw = (
                        f"{_clean_text(raw_min)}-{_clean_text(raw_max)} "
                        f"{salary_currency or _clean_text(row.get('currency'))}"
                    ).strip()
                    if not salary_period:
                        missing_salary_period = True
                results.append(
                    JobPosting(
                        id=_stable_id(
                            "himalayas",
                            row.get("id") or row.get("guid"),
                            url_value,
                        ),
                        title=_field_text(row.get("title")) or "Untitled role",
                        company=_field_text(row.get("companyName")) or None,
                        location=location,
                        employment_type=_field_text(row.get("employmentType")) or None,
                        seniority=_field_text(row.get("seniority")) or None,
                        url=url_value,
                        description=_field_text(
                            row.get("excerpt") or row.get("description")
                        )[:12000],
                        posted_at=_normalize_date(row.get("pubDate")),
                        salary_min=salary_min,
                        salary_max=salary_max,
                        salary_currency=salary_currency,
                        salary_period=salary_period,
                        salary_raw=salary_raw,
                        source="Himalayas",
                    )
                )
                if len(results) >= candidate_limit:
                    return (
                        results[:candidate_limit],
                        len(results),
                        missing_salary_period,
                        invalid_links,
                    )
            if len(rows) < limit:
                break
        return results[:candidate_limit], len(results), missing_salary_period, invalid_links


def _matches_work_mode(job: JobPosting, work_mode: str | None) -> bool:
    if not work_mode:
        return True
    mode = work_mode.strip().casefold().replace("_", "-")
    if mode in {"any", "any arrangement"}:
        return True
    text = f"{job.title} {job.location or ''} {job.description}".casefold()
    if mode == "remote":
        return job.source.casefold() == "himalayas" or bool(
            re.search(r"\b(?:remote(?:ly)?|work\s+from\s+home|wfh)\b", text)
        )
    if mode in {"on-site", "onsite"}:
        return job.source.casefold() == "jooble" and not re.search(
            r"\b(?:remote(?:ly)?|work\s+from\s+home|wfh|hybrid)\b", text
        )
    if mode == "hybrid":
        return job.source.casefold() == "jooble" and bool(
            re.search(r"\bhybrid\b", text)
        )
    return mode in text


def _requested_seniority(value: str | None) -> str | None:
    if not value:
        return None
    text = re.sub(r"[\W_]+", " ", value.casefold()).strip()
    if re.search(r"\b(?:director|executive|chief|vice president|vp|head of)\b", text):
        return "executive"
    if re.search(r"\b(?:lead|principal|staff|distinguished)\b", text):
        return "lead"
    if re.search(r"\b(?:senior|sr)\b", text):
        return "senior"
    if re.search(r"\b(?:mid level|intermediate)\b", text):
        return "mid"
    if re.search(
        r"\b(?:entry level|junior|jr|intern|internship|new grad|new graduate|recent graduate|early career)\b",
        text,
    ):
        return "entry"
    return None


def _posting_seniority(
    title: str, description: str, source_seniority: str | None
) -> str | None:
    text = title.casefold()
    title_level = None
    for level, pattern in (
        (
            "executive",
            r"\b(?:director|executive|chief|vice president|vp|head of)\b",
        ),
        (
            "lead",
            r"\b(?:lead|principal|staff\s+(?:engineer|developer|scientist|analyst|architect|designer)|distinguished)\b",
        ),
        ("senior", r"\b(?:senior|sr\.?(?=\s|$))"),
        ("mid", r"\b(?:mid[\s-]+level|intermediate)\b"),
        (
            "entry",
            r"\b(?:entry[\s-]+level|junior|jr\.?(?=\s|$)|intern(?:ship)?|graduate|new[\s-]+grad(?:uate)?|recent[\s-]+grad(?:uate)?|early[\s-]+career)\b",
        ),
    ):
        if re.search(pattern, text):
            title_level = level
            break

    experience_levels: list[str] = []
    description_text = description.casefold()
    experience_patterns = (
        (r"\b(\d{1,2})\s*(?:-|to)\s*(\d{1,2})\s*(?:years?|yrs?)\b", 1),
        (
            r"\b(?:minimum(?: of)?|at least|requires?|required|must have)\s*(\d{1,2})\s*(?:\+|plus)?\s*(?:years?|yrs?)\b",
            1,
        ),
        (
            r"\b(\d{1,2})\s*\+\s*(?:years?|yrs?)\s+(?:of\s+)?(?:(?:relevant|professional)\s+)?experience\b",
            1,
        ),
        (
            r"\b(\d{1,2})\s*(?:years?|yrs?)\s+(?:of\s+)?(?:(?:relevant|professional)\s+)?experience\s+(?:required|minimum)\b",
            1,
        ),
    )
    for pattern, year_group in experience_patterns:
        for match in re.finditer(pattern, description_text):
            years = int(match.group(year_group))
            experience_levels.append(
                "entry" if years <= 2 else "mid" if years <= 4 else "senior"
            )
    level_order = {"entry": 0, "mid": 1, "senior": 2, "lead": 3, "executive": 4}
    source_level = _requested_seniority(source_seniority)
    levels = [
        level
        for level in (source_level, title_level, *experience_levels)
        if level
    ]
    return max(levels, key=level_order.__getitem__) if levels else None


def _filter_seniority(
    postings: list[JobPosting], requested: str | None
) -> tuple[list[JobPosting], int, int]:
    """Keep only postings with explicit seniority evidence matching the request."""
    expected = _requested_seniority(requested)
    if expected is None:
        return postings, 0, 0
    accepted: list[JobPosting] = []
    excluded = 0
    unclassified = 0
    for posting in postings:
        level = _posting_seniority(
            posting.title,
            posting.description,
            posting.seniority,
        )
        if level is None:
            unclassified += 1
        elif level == expected:
            accepted.append(posting)
        else:
            excluded += 1
    return accepted, excluded, unclassified


def _himalayas_seniority_filter(value: str | None) -> str | None:
    """Use only the exact seniority values supported by the Himalayas API."""
    return {
        "entry": "Entry-level",
        "mid": "Mid-level",
        "senior": "Senior",
        "executive": "Executive",
    }.get(_requested_seniority(value))


@tool
def search_jobs(
    role: str,
    location: str,
    title_variants: list[str],
    target_postings: int = 100,
    posted_within_days: int | None = 30,
    broadened: bool = False,
    work_mode: str | None = None,
    seniority: str | None = None,
    employment_type: str | None = None,
) -> str:
    """Search Jooble and Himalayas, returning normalized source-linked postings as JSON."""
    plan = SearchPlan(
        role=role,
        location=location,
        title_variants=title_variants or [role],
        target_postings=target_postings,
        posted_within_days=posted_within_days,
        broadened=broadened,
        work_mode=work_mode,
        seniority=seniority,
        employment_type=employment_type,
    )
    result = JobProvider().search(plan)
    if not isinstance(result, JobSearchResult):
        result = JobSearchResult(postings=result)
    return result.model_dump_json()


def bind_jobs_tool(model: Any, tool_choice: str | None = None) -> Any:
    """Expose the real search tool to a LangChain chat model when an agent needs it."""
    return model.bind_tools([search_jobs], tool_choice=tool_choice)


def invoke_approved_search(
    plan: SearchPlan,
) -> tuple[JobSearchResult, str | None]:
    """Use a bound Gemini tool call when configured, executing only the approved plan."""
    arguments = {
        "role": plan.role,
        "location": plan.location,
        "title_variants": plan.title_variants,
        "target_postings": plan.target_postings,
        "posted_within_days": plan.posted_within_days,
        "broadened": plan.broadened,
        "work_mode": plan.work_mode,
        "seniority": plan.seniority,
        "employment_type": plan.employment_type,
    }
    warning = None
    if os.getenv("GEMINI_API_KEY"):
        try:
            model = bind_jobs_tool(
                gemini_chat_model(temperature=0, timeout=20),
                tool_choice=search_jobs.name,
            )
            response = model.invoke(
                [
                    SystemMessage(
                        content=(
                            "Call the search_jobs tool exactly once using the supplied approved "
                            "arguments without changing them."
                        )
                    ),
                    HumanMessage(content=json.dumps(arguments)),
                ]
            )
            tool_calls = response.tool_calls
            if len(tool_calls) != 1 or tool_calls[0].get("name") != search_jobs.name:
                raise ValueError("The model did not return exactly one approved search tool call.")
            proposed = search_jobs.args_schema.model_validate(
                tool_calls[0]["args"]
            ).model_dump()
            if any(proposed.get(key) != value for key, value in arguments.items()):
                raise ValueError("The model changed one or more approved search arguments.")
            arguments = proposed
        except Exception as exc:
            warning = (
                "Gemini did not reproduce the approved search arguments; "
                f"the exact approved arguments were used instead ({type(exc).__name__})."
            )
    serialized = search_jobs.invoke(arguments)
    try:
        if not isinstance(serialized, str):
            raise TypeError("Search tool returned a non-string result.")
        result = JobSearchResult.model_validate_json(serialized)
    except (TypeError, ValueError) as exc:
        raise JobProviderError("Search tool returned an invalid result collection.") from exc
    if not result.sources_queried and result.postings:
        result = result.model_copy(
            update={
                "sources_queried": sorted({posting.source for posting in result.postings})
            }
        )
    return result, warning
