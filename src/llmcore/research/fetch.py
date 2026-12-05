"""Broker anonymous GET requests and bind their bytes to provenance."""

import asyncio
import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.message import Message
from typing import Literal

from yarl import URL

from .errors import (
    AccessGated,
    DeadlineExceeded,
    ResearchIntegrityError,
    RetrievalError,
    RobotsDisallowed,
    URLNotPermitted,
)
from .policy import FetchPolicy, public_addresses, public_url, validate_url_text
from .robots import RobotsRules
from .store import SnapshotStore, StoredSnapshot, identify_snapshot
from .transport import AiohttpTransport, Transport, TransportRequest, TransportResponse
from .types import FetchRequest, Snapshot

_REDIRECTS = {301, 302, 303, 307, 308}


@dataclass
class _Origin:
    network: asyncio.Lock = field(default_factory=asyncio.Lock)
    robots: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_request_at: float = 0.0
    rules: dict[str, tuple[float, RobotsRules | None]] = field(default_factory=dict)


class FetchBroker:
    """Retrieve evidence through one operator policy and shared concurrency limit."""

    def __init__(
        self,
        policy: FetchPolicy | None = None,
        *,
        transport: Transport | None = None,
        store: SnapshotStore | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        self._policy = policy if policy is not None else FetchPolicy()
        self._transport = transport if transport is not None else AiohttpTransport(self._policy)
        self._store = store
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._slots = asyncio.Semaphore(self._policy.global_concurrency)
        self._origins: dict[str, _Origin] = {}

    async def fetch(self, request: FetchRequest, *, effect_id: str | None = None) -> StoredSnapshot:
        policy = self._policy
        url = public_url(request.url, policy)
        max_bytes = policy.max_bytes if request.max_bytes is None else request.max_bytes
        deadline = policy.deadline_s if request.deadline_s is None else request.deadline_s
        if type(max_bytes) is not int or not 0 < max_bytes <= policy.max_bytes:
            raise ValueError("Request size must be positive and within the fetch policy limit")
        if not math.isfinite(deadline) or not 0 < deadline <= policy.deadline_s:
            raise ValueError("Request deadline must be positive and within the fetch policy limit")
        if effect_id is not None:
            if self._store is None:
                raise ValueError("A durable fetch effect requires a snapshot store")
            previous = await self._store.get_fetch_effect(effect_id)
            if previous is not None:
                return self._check_effect(previous, url, max_bytes)
        try:
            async with asyncio.timeout(deadline):
                record = await self._fetch(url, max_bytes)
        except TimeoutError:
            raise DeadlineExceeded("Public fetch reached its deadline") from None
        if self._store is not None:
            record = await self._store.put(record, effect_id=effect_id)
            if effect_id is not None:
                self._check_effect(record, url, max_bytes)
        return record

    def _check_effect(self, record: StoredSnapshot, url: URL, max_bytes: int) -> StoredSnapshot:
        if record.snapshot.requested_url != str(url):
            raise ResearchIntegrityError("Fetch effect belongs to a different requested URL")
        if record.snapshot.body_len > max_bytes:
            raise RetrievalError("Stored fetch effect exceeds the current size limit")
        for hop in record.snapshot.redirect_chain:
            public_url(hop, self._policy)
        return record

    async def _fetch(self, url: URL, max_bytes: int) -> StoredSnapshot:
        requested_url = str(url)
        chain: list[str] = []
        robots: Literal["allowed", "no_robots", "override"] = "no_robots"
        while True:
            decision = await self._robots_access(url)
            if decision == "override" or robots == "no_robots":
                robots = decision
            response = await self._request(url, max_bytes)
            if response.status not in _REDIRECTS:
                break
            url = self._redirect(url, response, chain)
            if str(url) == requested_url:
                raise RetrievalError("Origin redirect loop detected")
        if response.status in {401, 403, 407, 451}:
            raise AccessGated(f"Origin withheld access (HTTP {response.status})")
        if response.status != 200:
            raise RetrievalError(
                f"Origin did not return a complete representation (HTTP {response.status})"
            )

        content_type = Message()
        content_type["Content-Type"] = response.header("Content-Type") or "application/octet-stream"
        fetched_at = self._clock()
        if fetched_at.utcoffset() is None:
            raise ValueError("Fetch clock must return timezone-aware datetimes")
        body = response.body
        snapshot = identify_snapshot(
            Snapshot(
                snapshot_id="",
                requested_url=requested_url,
                final_url=str(url),
                redirect_chain=tuple(chain),
                status=response.status,
                fetched_at=fetched_at.astimezone(UTC),
                content_type=content_type.get_content_type(),
                declared_charset=content_type.get_content_charset(),
                etag=response.header("ETag"),
                last_modified=response.header("Last-Modified"),
                body_sha256=hashlib.sha256(body).hexdigest(),
                body_len=len(body),
                truncated=response.truncated,
                tier="T1_host_bytes",
                fetcher_id="host_direct",
                robots=robots,
                retention="ephemeral" if self._store is None else "durable",
            )
        )
        return StoredSnapshot(snapshot, body)

    async def _request(self, url: URL, max_bytes: int) -> TransportResponse:
        origin = self._origin(url)
        async with origin.network:
            if origin.next_request_at > time.monotonic():
                await asyncio.sleep(max(0.0, origin.next_request_at - time.monotonic()))
            async with self._slots:
                addresses = public_addresses(await self._transport.resolve(url.raw_host, url.port))
                origin.next_request_at = time.monotonic() + self._policy.min_origin_interval_s
                response = await self._transport.request(
                    TransportRequest(url, addresses, max_bytes)
                )
        if len(response.body) > max_bytes:
            raise RetrievalError("Transport returned a response larger than its admitted size")
        return response

    def _redirect(self, url: URL, response: TransportResponse, chain: list[str]) -> URL:
        if len(chain) >= self._policy.max_redirects:
            raise RetrievalError("Origin redirect limit reached")
        location = response.header("Location")
        if not location:
            raise RetrievalError("Redirect did not include a destination")
        validate_url_text(location)
        try:
            target = url.join(URL(location, encoded=True))
        except (ValueError, UnicodeError):
            raise URLNotPermitted("Invalid redirect destination") from None
        target = public_url(str(target), self._policy)
        if url.scheme == "https" and target.scheme == "http":
            raise URLNotPermitted("Redirect would downgrade the connection")
        if target == url or str(target) in chain:
            raise RetrievalError("Origin redirect loop detected")
        chain.append(str(target))
        return target

    def _origin(self, url: URL) -> _Origin:
        key = url.raw_host
        state = self._origins.get(key)
        if state is None:
            state = self._origins[key] = _Origin()
        return state

    async def _robots_access(self, url: URL) -> Literal["allowed", "no_robots", "override"]:
        policy = self._policy
        if url.raw_host in policy.robots_overrides:
            return "override"
        origin = self._origin(url)
        async with origin.robots:
            expiry, rules = origin.rules.get(url.scheme, (0.0, None))
            if expiry <= time.monotonic():
                target = url.origin().join(URL("/robots.txt"))
                chain: list[str] = []
                while True:
                    response = await self._request(target, policy.robots_max_bytes)
                    if response.status not in _REDIRECTS:
                        break
                    target = self._redirect(target, response, chain)
                if response.status == 200 and not response.truncated:
                    rules = RobotsRules.parse(response.body, policy.user_agent)
                elif response.status in {404, 410}:
                    rules = None
                else:
                    raise RobotsDisallowed("Origin robots policy is unavailable or denied")
                origin.rules[url.scheme] = (time.monotonic() + policy.robots_ttl_s, rules)
            if rules is None:
                return "no_robots"
            if not rules.allows(url.raw_path_qs):
                raise RobotsDisallowed("Origin robots policy disallows this path")
            return "allowed"
