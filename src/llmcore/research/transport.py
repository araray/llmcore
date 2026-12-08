"""DNS-pinned transport for anonymous public web retrieval."""

import asyncio
import socket
import ssl
import zlib
from dataclasses import dataclass
from typing import Protocol

import aiohttp
from aiohttp.abc import AbstractResolver, ResolveResult
from yarl import URL

from .errors import DeadlineExceeded, RetrievalError
from .policy import FetchPolicy


@dataclass(frozen=True, slots=True)
class TransportRequest:
    url: URL
    addresses: tuple[str, ...]
    max_bytes: int
    validator: tuple[str, str] | None = None


@dataclass(frozen=True, slots=True)
class TransportResponse:
    status: int
    headers: tuple[tuple[str, str], ...]
    body: bytes = b""
    truncated: bool = False

    def header(self, name: str) -> str | None:
        values = [value for key, value in self.headers if key.lower() == name.lower()]
        if len(values) > 1:
            raise RetrievalError(f"Origin returned duplicate {name} headers")
        return values[0] if values else None


class Transport(Protocol):
    async def resolve(self, hostname: str, port: int) -> tuple[str, ...]: ...

    async def request(self, request: TransportRequest) -> TransportResponse: ...


class _PinnedResolver(AbstractResolver):
    def __init__(self, request: TransportRequest):
        self._request = request

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_UNSPEC):
        if host != self._request.url.raw_host or port != self._request.url.port:
            raise OSError("Request attempted an unpinned DNS lookup")
        return [
            ResolveResult(
                hostname=host,
                host=address,
                port=port,
                family=socket.AF_INET6 if ":" in address else socket.AF_INET,
                proto=socket.IPPROTO_TCP,
                flags=socket.AI_NUMERICHOST,
            )
            for address in self._request.addresses
        ]

    async def close(self) -> None:
        pass


class AiohttpTransport:
    """Connect to the broker-approved addresses with the original Host and TLS name."""

    def __init__(self, policy: FetchPolicy):
        self._policy = policy
        self._tls = ssl.create_default_context()

    async def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        try:
            async with asyncio.timeout(self._policy.connect_timeout_s):
                rows = await asyncio.get_running_loop().getaddrinfo(
                    hostname + ".",
                    port,
                    type=socket.SOCK_STREAM,
                )
        except TimeoutError:
            raise DeadlineExceeded("Public DNS lookup reached its deadline") from None
        except OSError:
            raise RetrievalError("Public DNS lookup failed") from None
        return tuple(dict.fromkeys(row[4][0] for row in rows))

    async def request(self, request: TransportRequest) -> TransportResponse:
        policy = self._policy
        connector = aiohttp.TCPConnector(
            resolver=_PinnedResolver(request),
            use_dns_cache=False,
            force_close=True,
            ssl=self._tls,
        )
        try:
            async with aiohttp.ClientSession(
                connector=connector,
                trust_env=False,
                cookie_jar=aiohttp.DummyCookieJar(),
                auto_decompress=False,
                timeout=aiohttp.ClientTimeout(
                    total=None,
                    connect=policy.connect_timeout_s,
                    sock_read=policy.read_timeout_s,
                ),
                max_line_size=policy.max_header_bytes,
                max_field_size=policy.max_header_bytes,
                headers={"User-Agent": policy.user_agent, "Accept-Encoding": "identity"},
            ) as session:
                headers = dict((request.validator,)) if request.validator is not None else None
                async with session.get(request.url, allow_redirects=False, headers=headers) as response:
                    header_bytes = sum(len(k) + len(v) + 4 for k, v in response.raw_headers)
                    if header_bytes > policy.max_header_bytes:
                        raise RetrievalError("Response headers exceed the configured limit")
                    # Authentication and tracking headers are deliberately not retained.
                    headers = tuple(
                        (name, value)
                        for name, value in response.headers.items()
                        if name.lower()
                        in {
                            "location",
                            "content-type",
                            "content-encoding",
                            "etag",
                            "last-modified",
                            "retry-after",
                        }
                    )
                    result = TransportResponse(response.status, headers)
                    if response.status != 200:
                        return result
                    body, truncated = await _read_body(
                        response.content,
                        result.header("Content-Encoding"),
                        request.max_bytes,
                        policy.max_wire_bytes,
                    )
                    return TransportResponse(result.status, result.headers, body, truncated)
        except TimeoutError:
            raise DeadlineExceeded("Origin connection or response reached its deadline") from None
        except (aiohttp.ClientError, OSError, zlib.error):
            raise RetrievalError("Origin connection or response failed") from None


async def _read_body(
    content: aiohttp.StreamReader,
    encoding: str | None,
    max_bytes: int,
    max_wire_bytes: int,
) -> tuple[bytes, bool]:
    encoding = (encoding or "identity").strip().lower()
    if encoding not in {"identity", "gzip"}:
        raise RetrievalError("Origin returned an unsupported content encoding")
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
    body = bytearray()
    wire_bytes = 0
    async for chunk in content.iter_chunked(64 * 1024):
        wire_bytes += len(chunk)
        if wire_bytes > max_wire_bytes:
            raise RetrievalError("Encoded response exceeds the configured limit")
        remaining = max_bytes - len(body)
        decoded = decoder.decompress(chunk, remaining + 1) if decoder else chunk
        body.extend(decoded[:remaining])
        if len(decoded) > remaining:
            return bytes(body), True
        if decoder and decoder.unused_data:
            raise RetrievalError("Origin returned trailing data after the gzip stream")
    if decoder and not decoder.eof:
        raise RetrievalError("Origin returned an incomplete gzip stream")
    return bytes(body), False
