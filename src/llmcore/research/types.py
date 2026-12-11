"""Provenance and request records shared by research components."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal


@dataclass(frozen=True, slots=True)
class FetchRequest:
    url: str
    max_bytes: int | None = None
    deadline_s: float | None = None


@dataclass(frozen=True, slots=True)
class Snapshot:
    snapshot_id: str
    requested_url: str
    final_url: str
    redirect_chain: tuple[str, ...]
    status: int
    fetched_at: datetime
    content_type: str
    declared_charset: str | None
    etag: str | None
    last_modified: str | None
    body_sha256: str
    body_len: int
    truncated: bool
    tier: Literal["T1_host_bytes", "T2_provider_mediated", "T3_model_reported"]
    fetcher_id: str
    robots: Literal["allowed", "no_robots", "override"]
    retention: Literal["durable", "ephemeral"]


@dataclass(frozen=True, slots=True)
class SourceRevalidation:
    revalidation_id: str
    snapshot_id: str
    checked_at: datetime
    outcome: Literal["not_modified", "same_representation", "changed", "gone", "incomplete"]
    http_status: int
    final_url: str
    redirect_chain: tuple[str, ...]
    validator: Literal["If-None-Match", "If-Modified-Since"] | None
    new_snapshot_id: str | None


@dataclass(frozen=True, slots=True)
class Extraction:
    extraction_id: str
    snapshot_id: str
    extractor: str
    extractor_version: str
    text_sha256: str
    text_len: int
    byte_mapping: Literal["utf8_identity", "utf8_segments", "unavailable"]


@dataclass(frozen=True, slots=True)
class PassageAnchor:
    snapshot_id: str
    extraction_id: str
    text_start: int
    text_end: int
    byte_spans: tuple[tuple[int, int], ...]
    exact: str
    prefix: str
    suffix: str
    quote_sha256: str

    @classmethod
    def from_dict(cls, value: dict) -> "PassageAnchor":
        return cls(**{**value, "byte_spans": tuple(tuple(span) for span in value["byte_spans"])})


@dataclass(frozen=True, slots=True)
class PassagePage:
    """A verified, bounded page within one immutable extraction."""

    anchor: PassageAnchor
    text_chars: int
    text_sha256: str
    body_sha256: str
    source_truncated: bool

    @property
    def next_start(self) -> int | None:
        return self.anchor.text_end if self.anchor.text_end < self.text_chars else None
