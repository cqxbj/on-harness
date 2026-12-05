"""HTML -> Markdown extraction via trafilatura (no network, no LLM summary).

Only the extraction functions are used here; transport lives in ``fetch.py``.
trafilatura also ships a synchronous downloader, but we deliberately keep
transport separate so cancellation, headers, and size limits stay under our
control.
"""

from __future__ import annotations

import trafilatura

# Below this many extracted characters we treat the main-content extraction as
# having failed (e.g. a JS shell or an unusual layout) and fall back to
# whole-page text rather than handing the model an empty or near-empty result.
MIN_EXTRACTED_CHARS = 200


def html_to_markdown(html: str, url: str) -> str:
    """Extract readable Markdown from HTML, falling back to whole-page text.

    Never returns raw HTML and never includes script/style content: both the
    main extractor and the ``html2txt`` fallback drop non-content elements.
    """
    extracted = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_links=True,
        include_tables=True,
        include_formatting=True,
        favor_recall=True,
    )
    if extracted and len(extracted.strip()) >= MIN_EXTRACTED_CHARS:
        return extracted
    # Little or nothing extracted: fall back to whole-page text (clean=True
    # still strips scripts/styles/footers) instead of raw HTML or an empty body.
    fallback = trafilatura.html2txt(html)
    if fallback and fallback.strip():
        return fallback
    return extracted or ""
