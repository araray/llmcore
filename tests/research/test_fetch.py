"""Offline qualification for policy, transport, and snapshot integrity."""

import asyncio
import gzip
import socket
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import UTC, datetime

import pytest
from yarl import URL

from llmcore.research import store as snapshot_storage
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


@pytest.mark.parametrize("mode", ["deadline", "byte_limit", "disabled"])
async def test_concurrent_fetches_keep_caller_limits_and_allow_independent_transfers(mode):
    target = _SITE + "/guide"
    started, released, joining = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class HeldTransport(FixtureTransport):
        async def request(self, request):
            if str(request.url) == target:
                started.set()
                await released.wait()
            return await super().request(request)

    transport = HeldTransport({
        _SITE + "/robots.txt": TransportResponse(404, ()),
        target: TransportResponse(200, (), b"original body"),
    })
    broker = FetchBroker(
        FetchPolicy(min_origin_interval_s=0), transport=transport, coalesce_fetches=mode != "disabled",
    )

    async def follow():
        joining.set()
        return await broker.fetch(FetchRequest(target))

    first = asyncio.create_task(broker.fetch(FetchRequest(
        target, max_bytes=4 if mode == "byte_limit" else None,
        deadline_s=0.15 if mode == "deadline" else None,
    )))
    second = None
    try:
        await asyncio.wait_for(started.wait(), 5)
        second = asyncio.create_task(follow())
        await asyncio.wait_for(joining.wait(), 5)
        if mode == "deadline":
            with pytest.raises(DeadlineExceeded):
                await asyncio.wait_for(first, 5)
            assert not second.done()
        released.set()
        assert (await asyncio.wait_for(second, 5)).body == b"original body"
        requests = [request for request in transport.requests if str(request.url) == target]
        if mode == "deadline":
            assert len(requests) == 1
        else:
            retained = await asyncio.wait_for(first, 5)
            assert len(requests) == 2
            assert retained.body == (b"orig" if mode == "byte_limit" else b"original body")
            assert retained.snapshot.truncated is (mode == "byte_limit")
    finally:
        released.set()
        await asyncio.gather(first, *((second,) if second is not None else ()), return_exceptions=True)


@pytest.mark.asyncio
async def test_revalidation_scopes_validator_to_the_archived_final_url(tmp_path):
    start, target, moved = (_SITE + path for path in ("/guide", "/current", "/moved"))
    transport = FixtureTransport({
        _SITE + "/robots.txt": TransportResponse(404, ()),
        start: TransportResponse(302, (("Location", target),)),
        target: TransportResponse(200, (("ETag", '"edition-1"'),), b"old"),
        moved: TransportResponse(304, ()),
    })
    store = SnapshotStore(tmp_path)
    broker = FetchBroker(FetchPolicy(min_origin_interval_s=0), transport=transport, store=store)
    original = await broker.fetch(FetchRequest(start))
    transport.exchanges[target] = TransportResponse(304, (("ETag", '"edition-1"'),))
    checked = await broker.revalidate(original.snapshot.snapshot_id)
    assert checked.outcome == "not_modified" and checked.new_snapshot_id is None
    assert [r.validator for r in transport.requests] == [None, None, None, None, ("If-None-Match", '"edition-1"')]
    assert await SnapshotStore(tmp_path).latest_revalidation(checked.snapshot_id) == checked
    assert await store.get(checked.snapshot_id) == original

    transport.exchanges[start] = TransportResponse(302, (("Location", moved),))
    with pytest.raises(RetrievalError, match="invalid conditional"):
        await broker.revalidate(checked.snapshot_id)
    assert all(r.validator is None for r in transport.requests[-2:])
    assert await store.latest_revalidation(checked.snapshot_id) == checked


@pytest.mark.asyncio
@pytest.mark.parametrize("last_status", [404, 410])
async def test_revalidation_retains_changed_and_gone_evidence(tmp_path, last_status):
    target = _SITE + "/guide"
    transport = FixtureTransport({
        _SITE + "/robots.txt": TransportResponse(404, ()),
        target: TransportResponse(200, (("Last-Modified", "Wed, 01 Jan 2025 00:00:00 GMT"),), b"old"),
    })
    store = SnapshotStore(tmp_path)
    broker = FetchBroker(FetchPolicy(min_origin_interval_s=0), transport=transport, store=store)
    original = await broker.fetch(FetchRequest(target))
    snapshot_id = original.snapshot.snapshot_id
    transport.exchanges[target] = TransportResponse(200, (), b"new")
    changed = await broker.revalidate(snapshot_id)
    assert changed.outcome == "changed" and changed.new_snapshot_id != snapshot_id
    assert transport.requests[-1].validator == ("If-Modified-Since", "Wed, 01 Jan 2025 00:00:00 GMT")
    assert (await store.get(changed.new_snapshot_id)).body == b"new"
    transport.exchanges[target] = TransportResponse(last_status, ())
    gone = await broker.revalidate(snapshot_id)
    assert (gone.outcome, gone.http_status, gone.new_snapshot_id) == ("gone", last_status, None)
    assert await SnapshotStore(tmp_path).latest_revalidation(snapshot_id) == gone
    assert await store.get(snapshot_id) == original


@pytest.mark.asyncio
async def test_truncated_source_cannot_use_its_old_validator(tmp_path):
    target = _SITE + "/guide"
    transport = FixtureTransport({
        _SITE + "/robots.txt": TransportResponse(404, ()),
        target: TransportResponse(200, (("ETag", '"edition-1"'),), b"truncated", True),
    })
    broker = FetchBroker(FetchPolicy(min_origin_interval_s=0), transport=transport, store=SnapshotStore(tmp_path))
    original = await broker.fetch(FetchRequest(target))
    checked = await broker.revalidate(original.snapshot.snapshot_id)
    assert checked.outcome == "incomplete"
    assert all(r.validator is None for r in transport.requests)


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
async def test_snapshot_schema_rolls_back_and_retries_after_a_failed_initialization(tmp_path, monkeypatch):
    store = SnapshotStore(tmp_path)
    broken_schema = snapshot_storage._SCHEMA.replace(
        "CREATE INDEX IF NOT EXISTS research_source_revalidation_time",
        "SELECT * FROM missing_table;\nCREATE INDEX IF NOT EXISTS research_source_revalidation_time",
    )
    with monkeypatch.context() as patch:
        patch.setattr(snapshot_storage, "_SCHEMA", broken_schema)
        with pytest.raises(sqlite3.OperationalError, match="no such table: missing_table"):
            await store.get_fetch_effect("missing")
    with closing(sqlite3.connect(store.path)) as connection:
        assert not connection.execute("SELECT name FROM sqlite_master").fetchall()

    assert await store.get_fetch_effect("missing") is None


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
