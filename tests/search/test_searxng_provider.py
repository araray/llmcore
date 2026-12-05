# tests/search/test_searxng_provider.py
"""Tests for :mod:`llmcore.search.providers.searxng_provider`.

All HTTP is intercepted with ``respx`` (no network).
"""

from __future__ import annotations

import logging

import httpx
import pytest
import respx
from confy.loader import Config

from llmcore.exceptions import ConfigError, SearchProviderError
from llmcore.search.manager import SearchProviderManager
from llmcore.search.models import WebSearchResult
from llmcore.search.providers.searxng_provider import SearxngSearchProvider

ENDPOINT = "http://searx.test:8080/search"
SECRET = "s3cr3t-query-token"

SEARXNG_RESPONSE = {
    "query": "llmcore",
    "number_of_results": 42,
    "results": [
        {"url": "https://example.org/a", "title": " A ", "content": " first ", "engine": "ddg"},
        {"url": "https://example.org/a#frag", "title": "dup", "content": "dup"},
        {"url": "https://example.org/a", "title": "dup2", "content": "dup2"},
        {"url": "javascript:alert(1)", "title": "bad"},
        {"url": "https://user:pw@evil.test/", "title": "creds"},
        {"title": "no url"},
        "not-a-dict",
        {"url": "http://example.net/b", "title": 5, "content": None},
        {"url": "https://example.com/c", "title": "C", "content": "third"},
    ],
    "unresponsive_engines": [],
}


def _route():
    return respx.route(method="GET", host="searx.test", port=8080, path="/search")


@pytest.fixture
def provider():
    return SearxngSearchProvider(
        {"endpoint": ENDPOINT, "_instance_name": "local_search", "timeout": 5}
    )


# ---------------------------------------------------------------------------
# Construction / config
# ---------------------------------------------------------------------------
def test_identity_capabilities_and_defaults(provider):
    assert provider.get_name() == "searxng"
    assert provider.get_capabilities() == {"web_search"}
    assert provider.supports("web_search") and not provider.supports("scrape")
    assert provider._endpoint == ENDPOINT
    p = SearxngSearchProvider({"endpoint": ENDPOINT})
    assert (p._timeout, p._max_response_bytes, p._retain_raw) == (20, 1_048_576, False)


def test_custom_settings_respected():
    p = SearxngSearchProvider(
        {"endpoint": ENDPOINT, "timeout": 2.5, "max_response_bytes": 10, "retain_raw": True}
    )
    assert (p._timeout, p._max_response_bytes, p._retain_raw) == (2.5, 10, True)


@pytest.mark.parametrize(
    "endpoint",
    [
        None,
        "",
        "searx.test/search",
        "ftp://searx.test/search",
        "http://user:pw@searx.test/search",
        "http://user@searx.test/search",
        "http://:pw@searx.test/search",
        "http://@searx.test/search",
        "http://searx.test/search?token=x",
        "http://searx.test/search#frag",
        "http://searx.test:99999/search",
        " http://searx.test/search",
        "http://searx.test/se arch",
        "http://searx.test\\@evil/search",
    ],
)
def test_rejects_bad_endpoint(endpoint):
    with pytest.raises(ConfigError) as exc:
        SearxngSearchProvider({"endpoint": endpoint})
    assert "pw" not in str(exc.value)


@pytest.mark.parametrize(
    "extra",
    [
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": float("inf")},
        {"timeout": True},
        {"timeout": "5"},
        {"max_response_bytes": 0},
        {"max_response_bytes": 1.5},
        {"retain_raw": "yes"},
    ],
)
def test_rejects_bad_settings(extra):
    with pytest.raises(ConfigError):
        SearxngSearchProvider({"endpoint": ENDPOINT, **extra})


# ---------------------------------------------------------------------------
# web_search
# ---------------------------------------------------------------------------
@respx.mock
async def test_web_search_normalizes_and_dedupes(provider):
    route = _route().mock(return_value=httpx.Response(200, json=SEARXNG_RESPONSE))
    res = await provider.web_search("  llmcore  ", engine="duckduckgo", categories="general")
    assert isinstance(res, WebSearchResult)
    assert res.provider == "local_search" and res.engine == "duckduckgo"
    assert res.query == "llmcore"
    assert [i.url for i in res.items] == [
        "https://example.org/a",
        "http://example.net/b",
        "https://example.com/c",
    ]
    assert [i.position for i in res.items] == [1, 2, 3]
    assert res.items[0].title == "A" and res.items[0].description == "first"
    assert res.items[1].title == "" and res.items[1].description == ""
    assert res.total_results == 42 and res.raw is None

    req = route.calls.last.request
    assert dict(req.url.params) == {
        "q": "llmcore",
        "format": "json",
        "language": "en",
        "engines": "duckduckgo",
        "categories": "general",
    }
    assert req.url.host == "searx.test" and req.url.path == "/search"
    assert "authorization" not in req.headers


@respx.mock
async def test_count_limits_items_and_retain_raw():
    p = SearxngSearchProvider({"endpoint": ENDPOINT, "retain_raw": True})
    _route().mock(return_value=httpx.Response(200, json=SEARXNG_RESPONSE))
    res = await p.web_search("q", count=1)
    assert len(res.items) == 1 and res.raw == SEARXNG_RESPONSE


@respx.mock
async def test_options_cannot_override_fixed_params(provider):
    _route().mock(return_value=httpx.Response(200, json=SEARXNG_RESPONSE))
    for bad in ({"q": "x"}, {"format": "html"}, {"endpoint": "http://evil"}, {"api_key": "k"}):
        with pytest.raises(SearchProviderError):
            await provider.web_search("q", **bad)
    with pytest.raises(SearchProviderError):
        await provider.web_search("q", pageno=["1"])
    with pytest.raises(SearchProviderError):
        await provider.web_search("q", country="us")
    with pytest.raises(SearchProviderError):
        await provider.web_search("q", mode="async")
    with pytest.raises(ValueError):
        await provider.web_search("   ")
    with pytest.raises(ValueError):
        await provider.web_search("q", count=0)


@respx.mock
@pytest.mark.parametrize("status", [302, 401, 403, 429, 500])
async def test_http_status_is_typed_error(provider, status):
    _route().mock(
        return_value=httpx.Response(status, headers={"location": "http://evil.test/"}, text=SECRET)
    )
    with pytest.raises(SearchProviderError) as exc:
        await provider.web_search(SECRET)
    assert exc.value.status_code == status
    assert SECRET not in str(exc.value)
    assert len(respx.calls) == 1  # redirect not followed


@respx.mock
async def test_timeout_is_typed_error(provider):
    _route().mock(side_effect=httpx.ReadTimeout("timed out"))
    with pytest.raises(SearchProviderError, match="deadline expired") as exc:
        await provider.web_search(SECRET)
    assert exc.value.__cause__ is None and SECRET not in str(exc.value)


@respx.mock
async def test_transport_error_hides_query(provider, caplog):
    _route().mock(side_effect=httpx.ConnectError(f"boom {SECRET}"))
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(SearchProviderError, match="transport failed") as exc:
            await provider.web_search(SECRET)
    assert exc.value.__cause__ is None
    assert SECRET not in str(exc.value) and SECRET not in caplog.text


@respx.mock
@pytest.mark.parametrize("body", [b"<html>nope</html>", b"\xff\xfe", b"[]", b'{"results": {}}'])
async def test_invalid_payload_is_typed_error(provider, body):
    _route().mock(return_value=httpx.Response(200, content=body))
    with pytest.raises(SearchProviderError):
        await provider.web_search("q")


@respx.mock
async def test_response_size_bounded_by_content_length():
    p = SearxngSearchProvider({"endpoint": ENDPOINT, "max_response_bytes": 64})
    _route().mock(return_value=httpx.Response(200, content=b"x" * 65))
    with pytest.raises(SearchProviderError, match="max_response_bytes"):
        await p.web_search("q")


@respx.mock
async def test_unexpected_content_encoding_is_refused_before_streaming(provider):
    async def chunks():
        pytest.fail("Search read an encoded body despite its identity policy")
        yield b"unexpected"

    route = _route().mock(
        return_value=httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=chunks())
    )
    with pytest.raises(SearchProviderError, match="content encoding"):
        await provider.web_search("q")
    assert route.calls.last.request.headers["accept-encoding"] == "identity"


@respx.mock
async def test_response_size_bounded_while_streaming():
    p = SearxngSearchProvider({"endpoint": ENDPOINT, "max_response_bytes": 64})

    async def chunks():
        for _ in range(10):
            yield b"x" * 16

    _route().mock(return_value=httpx.Response(200, content=chunks()))
    with pytest.raises(SearchProviderError, match="max_response_bytes"):
        await p.web_search("q")


@respx.mock
async def test_empty_with_unresponsive_engines_errors(provider):
    _route().mock(
        return_value=httpx.Response(
            200, json={"results": [], "unresponsive_engines": [["google", "timeout"]]}
        )
    )
    with pytest.raises(SearchProviderError, match="unresponsive"):
        await provider.web_search("q")


@respx.mock
async def test_empty_results_ok(provider):
    _route().mock(return_value=httpx.Response(200, json={"results": [], "number_of_results": 0}))
    res = await provider.web_search("q")
    assert res.items == [] and res.total_results == 0


# ---------------------------------------------------------------------------
# manager wiring (no credentials required)
# ---------------------------------------------------------------------------
def test_manager_loads_without_credentials(monkeypatch):
    monkeypatch.delenv("LOCAL_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("SEARXNG_API_KEY", raising=False)
    cfg = Config(
        defaults={"search_providers": {"local_search": {"type": "searxng", "endpoint": ENDPOINT}}}
    )
    m = SearchProviderManager(cfg)
    p = m.get_search_provider("local_search")
    assert p.get_name() == "searxng" and p.supports("web_search")


@respx.mock
async def test_manager_injected_api_key_never_sent(monkeypatch):
    monkeypatch.setenv("LOCAL_SEARCH_API_KEY", SECRET)
    monkeypatch.setenv("SEARXNG_API_KEY", SECRET)
    cfg = Config(
        defaults={"search_providers": {"local_search": {"type": "searxng", "endpoint": ENDPOINT}}}
    )
    p = SearchProviderManager(cfg).get_search_provider("local_search")
    route = _route().mock(return_value=httpx.Response(200, json=SEARXNG_RESPONSE))
    await p.web_search("q")
    req = route.calls.last.request
    assert SECRET not in str(req.url)
    assert all(SECRET not in v for v in req.headers.values())


def test_manager_skips_credentialed_endpoint():
    cfg = Config(
        defaults={
            "search_providers": {
                "local_search": {"type": "searxng", "endpoint": "http://u:pw@searx.test/search"}
            }
        }
    )
    assert "local_search" not in SearchProviderManager(cfg).get_available_search_providers()
