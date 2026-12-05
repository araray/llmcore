"""Operator policy for anonymous retrieval of public web resources."""

import ipaddress
import math
import re
import socket
from dataclasses import dataclass

from yarl import URL

from .errors import URLNotPermitted

_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
_UNSAFE_URL_CHAR = re.compile(r"[\x00-\x20\x7f\\]")


@dataclass(frozen=True, slots=True)
class FetchPolicy:
    allow_http: bool = False
    allowed_hosts: tuple[str, ...] = ()
    max_bytes: int = 5 * 2**20
    max_wire_bytes: int = 25 * 2**20
    max_header_bytes: int = 64 * 1024
    max_redirects: int = 5
    deadline_s: float = 30.0
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 10.0
    global_concurrency: int = 8
    min_origin_interval_s: float = 1.0
    robots_ttl_s: float = 86400.0
    robots_max_bytes: int = 512 * 1024
    robots_overrides: tuple[str, ...] = ()
    user_agent: str = "llmcore-research/1.0"

    def __post_init__(self) -> None:
        positive_counts = (
            self.max_bytes,
            self.max_wire_bytes,
            self.max_header_bytes,
            self.global_concurrency,
            self.robots_max_bytes,
        )
        if any(type(value) is not int or value < 1 for value in positive_counts):
            raise ValueError("Fetch byte and concurrency limits must be positive integers")
        if type(self.max_redirects) is not int or self.max_redirects < 0:
            raise ValueError("The redirect limit must be a nonnegative integer")
        positive_seconds = (self.deadline_s, self.connect_timeout_s, self.read_timeout_s)
        if any(not math.isfinite(value) or value <= 0 for value in positive_seconds):
            raise ValueError("Fetch deadlines must be positive and finite")
        nonnegative_seconds = (self.min_origin_interval_s, self.robots_ttl_s)
        if any(not math.isfinite(value) or value < 0 for value in nonnegative_seconds):
            raise ValueError("Fetch intervals must be nonnegative and finite")
        if not re.fullmatch(r"[A-Za-z_-]+(?:/[!-~]+)?(?: [ -~]+)?", self.user_agent):
            raise ValueError(
                "User-Agent must begin with a robots product token and use printable ASCII"
            )
        for name in ("allowed_hosts", "robots_overrides"):
            hosts = tuple(_config_hostname(host, self) for host in getattr(self, name))
            object.__setattr__(self, name, hosts)


def _config_hostname(host: str, policy: FetchPolicy) -> str:
    if not isinstance(host, str) or any(char in host for char in "/:#?@"):
        raise ValueError("Fetch host rules must contain only hostnames")
    return public_url(f"https://{host}/", policy, check_scope=False).host


def public_url(value: str, policy: FetchPolicy, *, check_scope: bool = True) -> URL:
    validate_url_text(value)
    try:
        url = URL(value)
        host = url.raw_host
        port = url.port
        user = url.raw_user
        password = url.raw_password
    except (ValueError, UnicodeError):
        raise URLNotPermitted("Invalid public URL") from None

    if url.scheme != "https" and not (url.scheme == "http" and policy.allow_http):
        raise URLNotPermitted("URL scheme is not enabled")
    if user is not None or password is not None or "@" in url.raw_authority:
        raise URLNotPermitted("URL credentials are prohibited")
    if port != (443 if url.scheme == "https" else 80):
        raise URLNotPermitted("URL port is not enabled")
    labels = host.removesuffix(".").split(".") if host else []
    # A nonnumeric final DNS label excludes literal and legacy numerical IP forms.
    if (
        len(labels) < 2
        or len(host or "") > 254
        or not any("a" <= char <= "z" for char in labels[-1])
        or any(not _DNS_LABEL.fullmatch(label) for label in labels)
    ):
        raise URLNotPermitted("URL must use a DNS hostname")
    hostname = ".".join(labels)
    try:
        socket.inet_aton(hostname)
    except OSError:
        pass
    else:
        raise URLNotPermitted("URL must use a DNS hostname")
    if check_scope and policy.allowed_hosts and hostname not in policy.allowed_hosts:
        raise URLNotPermitted("URL hostname is outside the configured scope")
    return url.with_host(hostname).with_fragment(None)


def validate_url_text(value: str) -> None:
    if not isinstance(value, str) or _UNSAFE_URL_CHAR.search(value):
        raise URLNotPermitted("URL contains whitespace, a control character or a backslash")


def public_addresses(addresses: tuple[str, ...]) -> tuple[str, ...]:
    if not addresses:
        raise URLNotPermitted("DNS returned no addresses")
    validated: list[str] = []
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            raise URLNotPermitted("DNS returned an invalid address") from None
        if (
            not ip.is_global
            or ip.is_multicast
            or ip.is_reserved
            or (
                isinstance(ip, ipaddress.IPv6Address)
                and (ip.ipv4_mapped or ip.scope_id or ip.is_site_local or ip.sixtofour or ip.teredo)
            )
        ):
            raise URLNotPermitted("DNS returned a nonpublic address")
        validated.append(str(ip))
    return tuple(dict.fromkeys(validated))
