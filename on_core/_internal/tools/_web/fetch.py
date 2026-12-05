"""Bounded public-web fetch: URL safety, httpx transport, redirects, size caps.

This module owns transport only; HTML -> Markdown lives in ``extract.py``.
``httpx`` is imported here and nowhere else in the tool layer. The fetch is
best-effort SSRF protection (reject local/private targets, re-validate every
redirect hop); it does not pin resolved IPs against DNS rebinding.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from urllib.parse import SplitResult, urldefrag, urljoin, urlsplit

import httpx

from .extract import html_to_markdown

CONNECT_TIMEOUT_SECONDS = 5.0
READ_TIMEOUT_SECONDS = 20.0
TOTAL_TIMEOUT_SECONDS = 30.0
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MiB

REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
TEXT_TYPES = frozenset(
    {
        "text/markdown",
        "text/x-markdown",
        "text/plain",
        "application/json",
        "text/json",
        "application/xml",
        "text/xml",
    }
)
_LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".localdomain")

_HEADERS = {
    "User-Agent": "OnHarness/0.1",
    "Accept": (
        "text/markdown;q=1.0, text/html;q=0.9, application/xhtml+xml;q=0.8, "
        "text/plain;q=0.7, application/json;q=0.5, */*;q=0.1"
    ),
}

# A resolver maps (host, port) to the list of IP addresses it resolves to.
# Injectable so tests never touch real DNS.
Resolver = Callable[[str, int], Awaitable[Sequence[str]]]


@dataclass(frozen=True, slots=True)
class FetchResult:
    """One fetched page, already rendered to bounded text."""

    final_url: str
    content_type: str
    text: str
    total_chars: int


async def _default_resolver(host: str, port: int) -> list[str]:
    infos = await asyncio.to_thread(
        socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM
    )
    # getaddrinfo's sockaddr element is typed str | int; only IP families
    # yield string addresses, so filter to keep the list[str] contract.
    addresses: list[str] = []
    for info in infos:
        address = info[4][0]
        if isinstance(address, str):
            addresses.append(address)
    return addresses


def _validate_url(url: str) -> SplitResult:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise ValueError("URL must use http:// or https://")
    if parts.username or parts.password:
        raise ValueError("URL must not include credentials")
    if not parts.hostname:
        raise ValueError("URL must include a host")
    return parts


def _is_public_address(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    # IPv4-mapped IPv6 (::ffff:a.b.c.d) must be judged by its IPv4 target.
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        return mapped.is_global
    return ip.is_global


async def _assert_public_host(parts: SplitResult, resolver: Resolver) -> None:
    host = (parts.hostname or "").lower().rstrip(".")
    if host == "localhost" or host.endswith(_LOCAL_SUFFIXES):
        raise ValueError(f"refusing to fetch local host: {host}")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not _is_public_address(host):
            raise ValueError(f"refusing to fetch private/reserved address: {host}")
        return
    try:
        addresses = await resolver(host, port)
    except (socket.gaierror, OSError) as exc:
        raise RuntimeError(f"DNS resolution failed for {host}") from exc
    if not addresses:
        raise RuntimeError(f"DNS resolution returned no addresses for {host}")
    for address in addresses:
        if not _is_public_address(address):
            raise ValueError(
                f"refusing to fetch {host}: resolves to private/reserved "
                f"address {address}"
            )


async def _read_capped(response: httpx.Response) -> bytes:
    declared = response.headers.get("content-length")
    if declared is not None:
        try:
            length = int(declared)
        except ValueError:
            length = -1
        if length > MAX_RESPONSE_BYTES:
            raise RuntimeError(
                f"response too large (exceeds {MAX_RESPONSE_BYTES} bytes)"
            )
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise RuntimeError(
                f"response too large (exceeds {MAX_RESPONSE_BYTES} bytes)"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _render(response: httpx.Response, data: bytes, url: str) -> str:
    content_type = response.headers.get("content-type", "")
    mime = content_type.split(";", 1)[0].strip().lower()
    decoded = data.decode(response.charset_encoding or "utf-8", errors="replace")
    if mime in HTML_TYPES:
        return html_to_markdown(decoded, url)
    if (
        mime.startswith("text/")
        or mime in TEXT_TYPES
        or mime.endswith("+json")
        or mime.endswith("+xml")
    ):
        return decoded
    if not mime:
        head = decoded.lstrip()[:200].lower()
        if head.startswith("<!doctype html") or head.startswith("<html"):
            return html_to_markdown(decoded, url)
        return decoded
    raise RuntimeError(f"unsupported content type: {mime}")


async def _fetch(
    url: str, *, transport: httpx.AsyncBaseTransport | None, resolver: Resolver
) -> FetchResult:
    current = urldefrag(url)[0]
    parts = _validate_url(current)
    await _assert_public_host(parts, resolver)
    timeout = httpx.Timeout(
        connect=CONNECT_TIMEOUT_SECONDS,
        read=READ_TIMEOUT_SECONDS,
        write=READ_TIMEOUT_SECONDS,
        pool=CONNECT_TIMEOUT_SECONDS,
    )
    async with httpx.AsyncClient(
        transport=transport,
        timeout=timeout,
        follow_redirects=False,
        trust_env=True,
        headers=_HEADERS,
    ) as client:
        redirects = 0
        while True:
            async with client.stream("GET", current) as response:
                if response.status_code in REDIRECT_STATUSES:
                    if redirects >= MAX_REDIRECTS:
                        raise RuntimeError(
                            f"too many redirects (more than {MAX_REDIRECTS})"
                        )
                    location = response.headers.get("location")
                    if not location:
                        raise RuntimeError(
                            f"redirect (HTTP {response.status_code}) without "
                            "a Location header"
                        )
                    next_url = urldefrag(urljoin(current, location))[0]
                    next_parts = _validate_url(next_url)
                    if parts.scheme == "https" and next_parts.scheme == "http":
                        raise ValueError(
                            "refusing HTTPS to HTTP redirect downgrade"
                        )
                    await _assert_public_host(next_parts, resolver)
                    current, parts = next_url, next_parts
                    redirects += 1
                    continue
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"HTTP {response.status_code} fetching {current}"
                    )
                data = await _read_capped(response)
                text = _render(response, data, current)
                return FetchResult(
                    final_url=current,
                    content_type=response.headers.get("content-type", ""),
                    text=text,
                    total_chars=len(text),
                )


async def fetch_page(
    url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    resolver: Resolver | None = None,
) -> FetchResult:
    """Fetch one public http(s) URL and render it to bounded text.

    ``transport`` and ``resolver`` are test injection points only; they never
    appear in the model-facing tool schema. User cancellation propagates as
    ``CancelledError``; timeouts and network failures become readable errors.
    """
    resolve = resolver or _default_resolver
    try:
        async with asyncio.timeout(TOTAL_TIMEOUT_SECONDS):
            return await _fetch(url, transport=transport, resolver=resolve)
    except TimeoutError as exc:
        raise RuntimeError(
            f"web fetch timed out after {TOTAL_TIMEOUT_SECONDS:.0f}s: {url}"
        ) from exc
    except httpx.TimeoutException as exc:
        raise RuntimeError(f"web fetch timed out: {url}") from exc
    except httpx.NetworkError as exc:
        raise RuntimeError(f"web fetch network error: {exc}") from exc
