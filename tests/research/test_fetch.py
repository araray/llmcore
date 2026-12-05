"""Offline qualification for policy, transport, and snapshot integrity."""

import asyncio
import gzip
import socket
import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from yarl import URL

from llmcore.research.errors import (
    DeadlineExceeded,
    ResearchIntegrityError,
    RetrievalError,
    RobotsDisallowed,
    URLNotPermitted,
)
from llmcore.research.fetch import FetchBroker
from llmcore.research.policy import FetchPolicy
from llmcore.research.store import SnapshotStore
from llmcore.research.transport import (
    TransportRequest,
    TransportResponse,
    _PinnedResolver,
    _read_body,
)
from llmcore.research.types import FetchRequest

_HOST = "public.example"
_SITE = f"https://{_HOST}"
_IP = "93.184.216.34"


class FixtureTransport:
    def __init__(
        self,
        exchanges: dict[str, TransportResponse],
        dns: dict[str, list[tuple[str, ...]]] | None = None,
    ):
        self.exchanges = exchanges
        self.dns = dns if dns is not None else {_HOST: [(_IP,)] * 10}
        self.lookups: list[str] = []
        self.requests: list[TransportRequest] = []

    async def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        self.lookups.append(hostname)
        return self.dns[hostname].pop(0)

    async def request(self, request: TransportRequest) -> TransportResponse:
        self.requests.append(request)
        response = self.exchanges[str(request.url)]
        if len(response.body) > request.max_bytes:
            return TransportResponse(
                response.status,
                response.headers,
                response.body[: request.max_bytes],
                True,
            )
        return response


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("The research fixture attempted a network connection")

    monkeypatch.setattr(socket, "getaddrinfo", reject)
    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [
        "http://public.example",
        "https://127.0.0.1",
        "https://2130706433",
        "https://0x7f.0.0.0x1",
        "https://[::ffff:127.0.0.1]",
        "https://user@public.example",
        "https://public.example:8443",
        "https://public.example\\@other.example",
        "https://public.exa\nmple",
    ],
)
async def test_denied_urls_do_not_resolve(value):
    transport = FixtureTransport({})
    with pytest.raises(URLNotPermitted):
        await FetchBroker(transport=transport).fetch(FetchRequest(value))
    assert transport.lookups == []
    assert transport.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked", ["127.0.0.1", "169.254.169.254", "100.64.1.1", "100::1", "ff01::1"]
)
async def test_a_mixed_dns_answer_is_rejected_before_transport(blocked):
    transport = FixtureTransport({}, {_HOST: [(_IP, blocked)]})
    with pytest.raises(URLNotPermitted):
        await FetchBroker(transport=transport).fetch(FetchRequest(_SITE))
    assert transport.lookups == [_HOST]
    assert transport.requests == []


@pytest.mark.asyncio
async def test_rebinding_and_downgrade_do_not_reach_destination():
    transport = FixtureTransport(
        {_SITE + "/robots.txt": TransportResponse(404, ())},
        {_HOST: [(_IP,), ("10.0.0.2",)]},
    )
    with pytest.raises(URLNotPermitted):
        await FetchBroker(FetchPolicy(min_origin_interval_s=0), transport=transport).fetch(
            FetchRequest(_SITE + "/work"),
        )
    assert [str(request.url) for request in transport.requests] == [_SITE + "/robots.txt"]
    assert transport.requests[0].addresses == (_IP,)
    assert transport.lookups == [_HOST, _HOST]

    transport = FixtureTransport(
        {
            _SITE + "/work": TransportResponse(
                302,
                (("Location", "http://public.example/target"),),
            )
        }
    )
    policy = FetchPolicy(allow_http=True, robots_overrides=(_HOST,), min_origin_interval_s=0)
    with pytest.raises(URLNotPermitted, match="downgrade"):
        await FetchBroker(policy, transport=transport).fetch(FetchRequest(_SITE + "/work"))
    assert len(transport.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location", ["https://169.254.169.254/metadata", "https://outside.example/"]
)
async def test_cross_scope_redirect_is_rejected_before_dns(location):
    transport = FixtureTransport(
        {_SITE + "/start": TransportResponse(307, (("Location", location),))}
    )
    policy = FetchPolicy(allowed_hosts=(_HOST,), robots_overrides=(_HOST,), min_origin_interval_s=0)
    with pytest.raises(URLNotPermitted):
        await FetchBroker(policy, transport=transport).fetch(FetchRequest(_SITE + "/start"))
    assert transport.lookups == [_HOST]


@pytest.mark.asyncio
async def test_pinned_resolver_has_no_fallback_dns():
    resolver = _PinnedResolver(TransportRequest(URL(_SITE), (_IP, "2606:4700::1111"), 10))
    rows = await resolver.resolve(_HOST, 443)
    assert [(row["host"], row["family"]) for row in rows] == [
        (_IP, socket.AF_INET),
        ("2606:4700::1111", socket.AF_INET6),
    ]
    with pytest.raises(OSError):
        await resolver.resolve("another.example", 443)


@pytest.mark.asyncio
async def test_robots_override_precedence_and_cache():
    body = b"User-agent: *\nDisallow: /\n\nUser-agent: llmcore-research\nDisallow: /private/*\nAllow: /private/public$"
    transport = FixtureTransport(
        {
            _SITE + "/robots.txt": TransportResponse(200, (), body),
            _SITE + "/private/public": TransportResponse(200, (), b"public"),
        }
    )
    broker = FetchBroker(FetchPolicy(min_origin_interval_s=0), transport=transport)
    with pytest.raises(RobotsDisallowed):
        await broker.fetch(FetchRequest(_SITE + "/private/report"))
    assert (
        await broker.fetch(FetchRequest(_SITE + "/private/public"))
    ).snapshot.robots == "allowed"
    with pytest.raises(RobotsDisallowed):
        await broker.fetch(FetchRequest(_SITE + "/private/public?next=private"))
    assert [request.url.path for request in transport.requests] == [
        "/robots.txt",
        "/private/public",
    ]


@pytest.mark.asyncio
async def test_deadline_and_request_overrides_can_only_tighten_policy():
    class SlowFixture(FixtureTransport):
        async def request(self, request):
            await asyncio.sleep(1)
            return await super().request(request)

    policy = FetchPolicy(robots_overrides=(_HOST,), deadline_s=0.1, min_origin_interval_s=0)
    transport = SlowFixture({})
    broker = FetchBroker(policy, transport=transport)
    with pytest.raises(ValueError, match="within"):
        await broker.fetch(FetchRequest(_SITE, max_bytes=policy.max_bytes + 1))
    with pytest.raises(ValueError, match="within"):
        await broker.fetch(FetchRequest(_SITE, deadline_s=0.2))
    assert transport.lookups == []
    with pytest.raises(DeadlineExceeded):
        await broker.fetch(FetchRequest(_SITE, deadline_s=0.01))


@pytest.mark.asyncio
async def test_snapshot_redirect_deduplication_and_corruption(tmp_path):
    transport = FixtureTransport(
        {
            _SITE + "/robots.txt": TransportResponse(404, ()),
            _SITE + "/first": TransportResponse(302, (("Location", "/asset?stable=1#section"),)),
            _SITE + "/asset?stable=1": TransportResponse(
                200,
                (("Content-Type", "Text/Plain; charset=utf-8"), ("ETag", '"v1"')),
                b"abcdef",
            ),
        }
    )
    store = SnapshotStore(tmp_path / "store")
    broker = FetchBroker(
        FetchPolicy(min_origin_interval_s=0),
        transport=transport,
        store=store,
        clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )
    from_redirect = await broker.fetch(FetchRequest(_SITE + "/first#where", max_bytes=5))
    direct = await broker.fetch(FetchRequest(_SITE + "/asset?stable=1", max_bytes=5))
    assert from_redirect.body == direct.body == b"abcde"
    snapshot = from_redirect.snapshot
    assert snapshot.truncated
    assert snapshot.snapshot_id != direct.snapshot.snapshot_id
    assert snapshot.requested_url == _SITE + "/first"
    assert snapshot.final_url == _SITE + "/asset?stable=1"
    assert snapshot.redirect_chain == (snapshot.final_url,)
    assert (snapshot.content_type, snapshot.declared_charset, snapshot.etag) == (
        "text/plain",
        "utf-8",
        '"v1"',
    )
    assert snapshot.robots == "no_robots"
    assert snapshot.retention == "durable"
    reopened = SnapshotStore(tmp_path / "store")
    assert await reopened.get(snapshot.snapshot_id) == from_redirect
    await asyncio.gather(*(reopened.put(direct) for _ in range(4)))
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM research_body").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM research_snapshot").fetchone() == (2,)
        db.execute("UPDATE research_body SET body = ?", (b"abcde" + b"!",))
    with pytest.raises(ResearchIntegrityError, match="body"):
        await reopened.get(snapshot.snapshot_id)


@pytest.mark.asyncio
async def test_gzip_decode_is_bounded_and_requires_a_complete_stream():
    class Chunks:
        def __init__(self, data):
            self.data = data

        async def iter_chunked(self, size) -> AsyncIterator[bytes]:
            for offset in range(0, len(self.data), 20):
                yield self.data[offset : offset + 20]

    data = gzip.compress(b"x" * 100_000)
    assert await _read_body(Chunks(data), "gzip", 500, 500) == (b"x" * 500, True)
    assert await _read_body(Chunks(data), "gzip", 100_000, 500) == (b"x" * 100_000, False)
    with pytest.raises(RetrievalError, match="incomplete"):
        await _read_body(Chunks(data[:-5]), "gzip", 100_000, 500)
    with pytest.raises(RetrievalError, match="Encoded"):
        await _read_body(Chunks(data), "gzip", 100_000, 20)
