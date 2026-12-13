"""Search an operator-configured SearXNG JSON endpoint.

The endpoint is fixed by the operator in ``[search_providers.<name>]`` and can
never be overridden per call.  Requests go directly to that endpoint (no proxy
environment, no redirects, no credentials), the response body is read under a
hard byte cap, and every failure surfaces as a typed
:class:`~llmcore.exceptions.SearchProviderError` whose message never contains
the query, the endpoint, or the response body.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from datetime import datetime, timezone
from typing import Any
from urllib.parse import SplitResult, urlsplit

from ...exceptions import ConfigError, SearchProviderError
from ..base import BaseSearchProvider, SearchCapability
from ..models import SearchItem, WebSearchResult

try:
    import httpx
except ImportError:
    httpx = None

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 20
DEFAULT_MAX_RESPONSE_BYTES = 1_048_576
_CHUNK_SIZE = 16_384
_ALLOWED_OPTIONS = frozenset({"categories", "pageno", "time_range", "safesearch"})


def _http_url(value: Any) -> SplitResult | None:
    """Return the parsed URL if *value* is a credential-free absolute HTTP(S) URL."""
    if not isinstance(value, str) or not value or value != value.strip():
        return None
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F or ch == "\\" for ch in value):
        return None
    try:
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or "@" in url.netloc:
            return None
        _ = url.port  # raises ValueError for malformed/out-of-range ports
    except ValueError:
        return None
    return url


def _option_value(value: Any) -> bool:
    return (isinstance(value, str) and bool(value)) or (type(value) is int and value >= 0)


class SearxngSearchProvider(BaseSearchProvider):
    """Use the configured search service through a host-originated HTTP request.

    Config keys: ``endpoint`` (required), ``timeout`` (seconds, default 20),
    ``max_response_bytes`` (default 1 MiB), ``retain_raw`` (default false).
    SearXNG needs no credentials; any ``api_key`` resolved by the manager is
    ignored and never transmitted.
    """

    def __init__(self, config: dict[str, Any], log_raw_payloads: bool = False) -> None:
        super().__init__(config, log_raw_payloads)
        if httpx is None:
            raise ConfigError("Install namandu-llmcore[searxng] to enable the SearXNG search provider.")
        url = _http_url(config.get("endpoint"))
        if url is None or url.query or url.fragment:
            raise ConfigError(
                "SearXNG requires an HTTP(S) endpoint without credentials, query or fragment."
            )
        self._endpoint = url.geturl()
        self._timeout = config.get("timeout", DEFAULT_TIMEOUT)
        self._max_response_bytes = config.get("max_response_bytes", DEFAULT_MAX_RESPONSE_BYTES)
        self._retain_raw = config.get("retain_raw", False)
        if (
            type(self._timeout) not in (int, float)
            or not math.isfinite(self._timeout)
            or self._timeout <= 0
        ):
            raise ConfigError("SearXNG timeout must be a positive finite number.")
        if type(self._max_response_bytes) is not int or self._max_response_bytes < 1:
            raise ConfigError("SearXNG max_response_bytes must be a positive integer.")
        if type(self._retain_raw) is not bool:
            raise ConfigError("SearXNG retain_raw must be boolean.")

    def get_name(self) -> str:
        return "searxng"

    @property
    def endpoint_fingerprint(self) -> str:
        return hashlib.sha256(self._endpoint.encode()).hexdigest()

    @property
    def disclosure_origin(self) -> str:
        endpoint = urlsplit(self._endpoint)
        return f"{endpoint.scheme}://{endpoint.netloc}"

    def get_capabilities(self) -> set[str]:
        return {SearchCapability.WEB_SEARCH.value}

    async def web_search(
        self,
        query: str,
        *,
        count: int = 10,
        country: str | None = None,
        language: str = "en",
        device: str = "desktop",
        engine: str | None = None,
        mode: str = "sync",
        **kwargs: Any,
    ) -> WebSearchResult:
        provider = self._provider_instance_name or self.get_name()
        if not isinstance(query, str) or not query.strip() or type(count) is not int or count < 1:
            raise ValueError("Supply a nonempty search query and a positive result count.")
        if country is not None or device != "desktop" or mode != "sync":
            raise SearchProviderError(
                provider,
                "SearXNG supports synchronous search without a country or device override.",
            )
        if kwargs.keys() - _ALLOWED_OPTIONS:
            raise SearchProviderError(
                provider, "Use SearXNG options categories, pageno, time_range or safesearch."
            )
        if not all(_option_value(v) for v in kwargs.values()):
            raise SearchProviderError(
                provider, "SearXNG options must be nonempty strings or non-negative integers."
            )
        if not isinstance(language, str) or not language:
            raise SearchProviderError(provider, "SearXNG language must be a nonempty string.")
        if engine is not None and (not isinstance(engine, str) or not engine):
            raise SearchProviderError(provider, "SearXNG engine must be a nonempty string.")

        query = query.strip()
        params: dict[str, Any] = {**kwargs, "q": query, "format": "json", "language": language}
        if engine is not None:
            params["engines"] = engine

        start = datetime.now(timezone.utc)
        with self._span("web_search", **{"search.count": count}):
            body = await self._fetch(provider, params)
        data = self._decode(provider, body)
        items = self._normalize(data, count)
        if not items and data.get("unresponsive_engines"):
            raise SearchProviderError(
                provider, "SearXNG returned no items and reported unresponsive engines."
            )
        total = data.get("number_of_results")
        logger.debug("SearXNG provider '%s' returned %d item(s).", provider, len(items))
        return WebSearchResult(
            provider=provider,
            query=query,
            engine=engine or "searxng",
            items=items,
            total_results=total if type(total) is int and total >= len(items) else None,
            raw=data if self._retain_raw else None,
            trigger_sent_at=start,
            data_fetched_at=datetime.now(timezone.utc),
        )

    async def _fetch(self, provider: str, params: dict[str, Any]) -> bytes:
        """GET the fixed endpoint and return at most ``max_response_bytes`` of body."""
        limit = self._max_response_bytes
        try:
            async with (
                asyncio.timeout(self._timeout),
                httpx.AsyncClient(
                    timeout=self._timeout, trust_env=False, follow_redirects=False
                ) as client,
                client.stream(
                    "GET",
                    self._endpoint,
                    params=params,
                    headers={"Accept": "application/json", "Accept-Encoding": "identity"},
                ) as response,
            ):
                if not response.is_success:
                    raise SearchProviderError(
                        provider, "SearXNG rejected the JSON search request.", response.status_code
                    )
                encoding = response.headers.get("content-encoding", "identity").strip().lower()
                if encoding != "identity":
                    raise SearchProviderError(
                        provider, "SearXNG returned an unsupported content encoding."
                    )
                declared = response.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > limit:
                    raise SearchProviderError(
                        provider, "SearXNG response exceeds max_response_bytes."
                    )
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=_CHUNK_SIZE):
                    if len(body) + len(chunk) > limit:
                        raise SearchProviderError(
                            provider, "SearXNG response exceeds max_response_bytes."
                        )
                    body.extend(chunk)
        except (TimeoutError, httpx.TimeoutException):
            raise SearchProviderError(provider, "SearXNG search deadline expired.") from None
        except httpx.HTTPError:
            # Suppress the cause: httpx errors embed the request URL (with the query).
            raise SearchProviderError(provider, "SearXNG search transport failed.") from None
        return bytes(body)

    @staticmethod
    def _decode(provider: str, body: bytes) -> dict[str, Any]:
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise SearchProviderError(
                provider, "SearXNG returned invalid JSON. Enable the JSON output format."
            ) from None
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise SearchProviderError(provider, "SearXNG returned an invalid search result.")
        return data

    @staticmethod
    def _normalize(data: dict[str, Any], count: int) -> list[SearchItem]:
        items: list[SearchItem] = []
        seen: set[str] = set()
        for row in data["results"]:
            if not isinstance(row, dict):
                continue
            address = row.get("url")
            if isinstance(address, str):
                address = address.strip()
            url = _http_url(address)
            if url is None:
                continue
            key = url._replace(fragment="").geturl()
            if key in seen:
                continue
            seen.add(key)
            title, snippet = row.get("title"), row.get("content")
            items.append(
                SearchItem(
                    position=len(items) + 1,
                    url=address,
                    title=title.strip() if isinstance(title, str) else "",
                    description=snippet.strip() if isinstance(snippet, str) else "",
                )
            )
            if len(items) == count:
                break
        return items
