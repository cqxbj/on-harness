"""Web search adapter: ddgs metasearch with normalized, deduplicated results.

``ddgs`` queries public search engines directly (no API key), so results are
best-effort and may be rate-limited. This module is the only place that imports
``ddgs``; the model-facing tool sees only ``SearchResult``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

SEARCH_TIMEOUT_SECONDS = 10
MAX_QUERY_CHARS = 500
MIN_RESULTS = 1
MAX_RESULTS = 10
SNIPPET_MAX_CHARS = 300

# ddgs raises a plain DDGSException carrying this message when the search ran
# but matched nothing. That is an empty result set, not a failure; real errors
# (rate limit, timeout, engine failures) must still surface as tool errors.
_NO_RESULTS_MARKER = "no results found"


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One normalized, citeable search hit."""

    title: str
    url: str
    snippet: str


def _is_http_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in {"http", "https"} and bool(parts.netloc)


def _canonical_url(url: str) -> str:
    """Dedup key: lowercase scheme/host, no fragment, no trailing slash."""
    parts = urlsplit(url)
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path.rstrip('/')}"


def _clean_snippet(text: str) -> str:
    snippet = re.sub(r"\s+", " ", text).strip()
    if len(snippet) > SNIPPET_MAX_CHARS:
        snippet = snippet[: SNIPPET_MAX_CHARS - 1].rstrip() + "…"
    return snippet


def search(query: str, max_results: int) -> list[SearchResult]:
    """Run a metasearch and return normalized results (empty list if none).

    Validation errors raise ``ValueError``; rate-limit/timeout/engine failures
    propagate so the ToolManager reports them as recoverable tool errors.
    """
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    query = query.strip()
    if not query:
        raise ValueError("query must not be empty")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query must be at most {MAX_QUERY_CHARS} characters")
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ValueError("max_results must be an integer")
    max_results = max(MIN_RESULTS, min(MAX_RESULTS, max_results))

    try:
        with DDGS(timeout=SEARCH_TIMEOUT_SECONDS) as ddgs:
            raw = ddgs.text(query, max_results=max_results, backend="auto")
    except (RatelimitException, TimeoutException):
        # Real failures: let the ToolManager turn them into Error text.
        raise
    except DDGSException as exc:
        if _NO_RESULTS_MARKER in str(exc).lower():
            return []
        raise

    results: list[SearchResult] = []
    seen: set[str] = set()
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        url = item.get("href") or item.get("url") or ""
        if not isinstance(url, str) or not _is_http_url(url):
            continue
        key = _canonical_url(url)
        if key in seen:
            continue
        seen.add(key)
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            title = urlsplit(url).hostname or urlsplit(url).netloc
        snippet = item.get("body") or item.get("snippet") or ""
        if not isinstance(snippet, str):
            snippet = ""
        results.append(
            SearchResult(
                title=title.strip(),
                url=url,
                snippet=_clean_snippet(snippet),
            )
        )
    return results
