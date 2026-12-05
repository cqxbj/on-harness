"""Web access machinery behind the web_search / web_fetch tools.

Third-party libraries (``ddgs`` for search, ``httpx`` for transport,
``trafilatura`` for extraction) are confined to this package. The model-facing
tool modules only see the normalized dataclasses and functions exported here;
the tool schemas never expose provider-specific concepts.
"""
