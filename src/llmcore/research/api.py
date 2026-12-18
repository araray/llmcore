"""Run source collection jobs through the native search and fetch paths."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import sqlite3
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from llmcore.exceptions import ConfigError, SearchProviderError
from llmcore.search.manager import SearchProviderManager
from llmcore.search.providers.searxng_provider import SearxngSearchProvider
from llmcore.search.providers.serper_provider import SerperSearchProvider

from .claims import (
    DEFAULT_MAX_QUOTE_CHARS,
    HOST_DIRECT,
    ClaimCheck,
    ClaimDraft,
    ClaimEvidence,
    EntityBinding,
    IssueCode,
    check_claim,
    source_freshness,
)
from .errors import (
    DeadlineExceeded,
    ResearchError,
    ResearchIntegrityError,
    SearchRouteNotPermitted,
    UnsupportedContentError,
    URLNotPermitted,
)
from .evidence import (
    MAX_FIND_RESULTS,
    ExtractedPage,
    extract_document,
    find_in_page,
    make_anchor,
    verify_anchor,
    verify_anchors,
)
from .fetch import FetchBroker
from .ledger import (
    JobProgress,
    JobStateError,
    JobStatus,
    LeaseLostError,
    LedgerEvent,
    ResearchLedger,
    SearchBinding,
    TaskLease,
    TaskSpec,
    report_digest,
)
from .policy import FetchPolicy, public_url
from .store import SnapshotStore, StoredSnapshot
from .transport import Transport
from .types import FetchRequest, PassageAnchor, PassagePage, Snapshot, SourceRevalidation


def _is_sqlite_contention(error: sqlite3.OperationalError) -> bool:
    code = getattr(error, "sqlite_errorcode", 0) & 0xFF
    return code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _verified_passage_page(record: StoredSnapshot, page: ExtractedPage, start: int, limit: int) -> PassagePage:
    end = min(start + limit, len(page.text))
    anchor = make_anchor(page, start, end, context_chars=0)
    if not verify_anchor(record.snapshot, record.body, page, anchor):
        raise ResearchIntegrityError("Passage does not match its retained source")
    return PassagePage(
        anchor=anchor,
        text_chars=len(page.text),
        text_sha256=page.extraction.text_sha256,
        body_sha256=record.snapshot.body_sha256,
        source_truncated=record.snapshot.truncated,
    )


@dataclass(frozen=True, slots=True)
class SourceEvidence:
    snapshot: Snapshot
    extraction: ExtractedPage | None
    extraction_issue: str | None = None


@dataclass(frozen=True, slots=True)
class RevalidatedSource:
    receipt: SourceRevalidation
    current: SourceEvidence | None


@dataclass(frozen=True, slots=True)
class CitationRecheck:
    """The result of comparing one exact historical quote to one source observation."""

    revalidation_id: str
    original: PassageAnchor
    outcome: Literal["still_present", "moved", "gone", "ambiguous", "unconfirmed"]
    citation: PassageAnchor | None = None
    reason: str = ""


ReportSection = Literal["sources", "leads", "claims", "failures", "disclosures"]
REPORT_SECTIONS: tuple[ReportSection, ...] = ("sources", "leads", "claims", "failures", "disclosures")


@dataclass(frozen=True, slots=True)
class ReportPage:
    """One section of a verified research job revision."""

    job_id: str
    job_status: JobStatus
    revision: str
    section: ReportSection
    start: int
    total: int
    items: tuple[dict, ...]

    @property
    def next_start(self) -> int | None:
        end = self.start + len(self.items)
        return end if end < self.total else None


@dataclass(frozen=True, slots=True)
class ReportApproval:
    """An operator's explicit approval of the exact validated report digest."""

    report_sha256: str
    approved_by: str

    def __post_init__(self) -> None:
        if not isinstance(self.report_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.report_sha256):
            raise ValueError("Supply the saved research report's SHA-256 digest")
        name = self.approved_by.strip() if isinstance(self.approved_by, str) else ""
        if not name or not name.isprintable():
            raise ValueError("Supply a printable operator name")
        object.__setattr__(self, "approved_by", name)


def _admitted_source(event: LedgerEvent) -> dict | None:
    if event.kind == "fetch.result" and event.payload["status"] == "succeeded":
        return event.payload["outcome"]
    if event.kind == "source.readmitted":
        return event.payload
    return None


def _request_digest(request_id: str) -> str:
    if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", request_id):
        raise ValueError("Use a research request id of 1 to 128 letters, digits, dots, underscores or hyphens")
    return hashlib.sha256(request_id.encode()).hexdigest()


def _claim_source_ids(payload: dict) -> frozenset[str]:
    draft = payload["draft"]
    evidence = [item.get("anchor", item) for item in draft["evidence"]]
    binding = (payload["entity"] or {}).get("anchors", ())
    return frozenset(draft.get("examined_source_ids", ())) | frozenset(
        anchor["snapshot_id"] for anchor in (*evidence, *binding)
        if isinstance(anchor["snapshot_id"], str)
    )


def _submitted_claim(
    events: tuple[LedgerEvent, ...], key: str, intent: str | None = None,
) -> tuple[str, ClaimCheck] | None:
    receipt = next(
        (event.payload for event in events
         if event.kind == "claim.submitted" and event.payload["key_sha256"] == key),
        None,
    )
    if receipt is None:
        return None
    if intent is not None and receipt["input_sha256"] != intent:
        raise JobStateError("This claim request id is already bound to different inputs")
    claim_id = receipt["claim_id"]
    claim = next(
        (event.payload for event in events if event.kind == "claim.checked" and event.payload["claim_id"] == claim_id),
        None,
    )
    if claim is None or report_digest({key: claim[key] for key in ("draft", "entity")}) != receipt["input_sha256"]:
        raise ResearchIntegrityError("The claim submission does not match its saved evidence check")
    return claim_id, ClaimCheck.from_dict(claim["check"])


def _report_projection(events: tuple[LedgerEvent, ...]) -> tuple[dict[ReportSection, list[dict]], dict]:
    """Group the verified ledger before loading any stored bodies or claims."""
    sections: dict[ReportSection, list[dict]] = {section: [] for section in REPORT_SECTIONS}
    leads: dict[str, dict] = {}
    reported_credits: list[int | float] = []
    reserved, assumed = 0, 0
    for event in events:
        payload = event.payload
        if source := _admitted_source(event):
            sections["sources"].append(source)
        elif event.kind == "search.result" and payload["status"] == "succeeded":
            outcome = payload["outcome"]
            for hit in outcome["hits"]:
                leads.setdefault(hit["url"], {**hit, "provider": outcome["provider"], "provenance": "search_lead"})
        elif event.kind == "claim.checked":
            sections["claims"].append(payload)
        elif event.kind == "disclosure.recorded":
            sections["disclosures"].append(payload)
        elif event.kind == "budget.reserved":
            reserved += 1
        elif event.kind == "budget.assumed_billed":
            assumed += 1
            sections["failures"].append({"operation": event.kind, **payload})
        elif event.kind == "budget.settled":
            if (cost := payload["reported_credits"]) is not None:
                reported_credits.append(cost)
        elif event.kind in {"search.result", "fetch.result", "search.not_admitted"}:
            if payload.get("status") == "failed" or event.kind == "search.not_admitted":
                sections["failures"].append({"operation": event.kind, **payload})
    sections["leads"] = list(leads.values())
    return sections, {"metered_attempts": reserved, "reported_credits": reported_credits, "assumed_billed": assumed}


def _intersection(bound: FetchPolicy, current: FetchPolicy) -> FetchPolicy:
    hosts = current.allowed_hosts or bound.allowed_hosts
    if current.allowed_hosts and bound.allowed_hosts:
        hosts = tuple(host for host in bound.allowed_hosts if host in current.allowed_hosts)
        if not hosts:
            raise JobStateError("The frozen and current research host scopes do not overlap")
    return replace(
        current,
        allow_http=bound.allow_http and current.allow_http,
        allowed_hosts=hosts,
        max_bytes=min(bound.max_bytes, current.max_bytes),
        max_wire_bytes=min(bound.max_wire_bytes, current.max_wire_bytes),
        max_header_bytes=min(bound.max_header_bytes, current.max_header_bytes),
        max_redirects=min(bound.max_redirects, current.max_redirects),
        deadline_s=min(bound.deadline_s, current.deadline_s),
        connect_timeout_s=min(bound.connect_timeout_s, current.connect_timeout_s),
        read_timeout_s=min(bound.read_timeout_s, current.read_timeout_s),
        global_concurrency=min(bound.global_concurrency, current.global_concurrency),
        min_origin_interval_s=max(bound.min_origin_interval_s, current.min_origin_interval_s),
        robots_ttl_s=min(bound.robots_ttl_s, current.robots_ttl_s),
        robots_max_bytes=min(bound.robots_max_bytes, current.robots_max_bytes),
        robots_overrides=tuple(
            host for host in bound.robots_overrides if host in current.robots_overrides
        ),
    )


class ResearchClient:
    """Select one explicit discovery route, verify sources, and resume collection jobs."""

    def __init__(
        self,
        directory: Path,
        *,
        fetch_policy: FetchPolicy | None = None,
        search_manager: SearchProviderManager | None = None,
        search: SearchBinding | None = None,
        transport: Transport | None = None,
        task_limit: int = 40,
        parallelism: int = 4,
        passage_limit: int = 8_000,
        lease_s: float = 120.0,
        cancel_poll_s: float = 0.5,
        max_quote_chars: int = DEFAULT_MAX_QUOTE_CHARS,
        max_source_age_s: float = 0.0,
        store_metered_limit: int | None = None,
        sqlite_timeout_s: float = 10.0,
        coalesce_fetches: bool = True,
    ):
        limits = task_limit, parallelism, passage_limit, max_quote_chars
        if any(type(value) is not int or value < 1 for value in limits):
            raise ValueError("Research task, passage and concurrency limits must be positive")
        if not math.isfinite(cancel_poll_s) or cancel_poll_s <= 0:
            raise ValueError("Research cancellation poll interval must be positive and finite")
        if not math.isfinite(max_source_age_s) or max_source_age_s < 0:
            raise ValueError("Research maximum source age must be nonnegative and finite")
        if store_metered_limit is not None and (
            type(store_metered_limit) is not int or store_metered_limit < 0
        ):
            raise ValueError("Research store metered attempt limit must be a nonnegative integer")
        self.fetch_policy = fetch_policy if fetch_policy is not None else FetchPolicy()
        self.ledger = ResearchLedger(directory, lease_s=lease_s, sqlite_timeout_s=sqlite_timeout_s)
        self.store = SnapshotStore(directory, sqlite_timeout_s=sqlite_timeout_s)
        self._search_manager = search_manager
        self._search = search
        self._task_limit = task_limit
        self._parallelism = parallelism
        self._passage_limit = passage_limit
        self._cancel_poll_s = cancel_poll_s
        self._max_quote_chars = max_quote_chars
        self._max_source_age = timedelta(seconds=max_source_age_s) if max_source_age_s else None
        self._store_metered_limit = store_metered_limit
        self._transport = transport
        self._coalesce_fetches = coalesce_fetches
        self._broker = self._make_broker(self.fetch_policy)
        self._active: dict[str, dict[asyncio.Task[bool], int]] = {}
        self._running_requests = asyncio.Semaphore(self.fetch_policy.global_concurrency)

    @classmethod
    def from_config(
        cls,
        directory: Path,
        config: Any,
        *,
        transport: Transport | None = None,
    ) -> ResearchClient:
        """Load typed research settings from Confy without changing legacy search defaults."""
        settings = dict(config.get("research", {}))
        fetch_policy = FetchPolicy(**settings.pop("fetch", {}))
        provider = settings.pop("search_provider", "")
        count = settings.pop("search_result_limit", 10)
        attempts = settings.pop("search_max_metered_attempts", 0)
        search = SearchBinding(provider, count, max_metered_attempts=attempts) if provider else None
        manager = (
            SearchProviderManager(config, only=(search.provider,)) if search is not None else None
        )
        return cls(
            directory,
            fetch_policy=fetch_policy,
            search_manager=manager,
            search=search,
            transport=transport,
            **settings,
        )

    def _make_broker(self, policy: FetchPolicy) -> FetchBroker:
        return FetchBroker(
            policy, transport=self._transport, store=self.store, coalesce_fetches=self._coalesce_fetches,
        )

    def admission_fingerprint(self) -> str:
        """Bind a consumer's tool grant to this store, policy and disclosure route."""
        search = None
        if self._search is not None:
            provider = self._search_provider(self._search)
            search = {
                **asdict(self._search),
                "provider_type": provider.get_name(),
                "endpoint_fingerprint": provider.endpoint_fingerprint,
            }
        data = {
            "store": str(self.store.path.resolve()),
            "fetch": asdict(self.fetch_policy),
            "search": search,
            "task_limit": self._task_limit,
            "parallelism": self._parallelism,
            "passage_limit": self._passage_limit,
            "max_quote_chars": self._max_quote_chars,
            "max_source_age_s": self._max_source_age.total_seconds()
            if self._max_source_age
            else None,
            "store_metered_limit": self._store_metered_limit,
        }
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def _search_provider(
        self,
        binding: SearchBinding | None,
    ) -> SearxngSearchProvider | SerperSearchProvider:
        if (
            binding is None
            or self._search is None
            or self._search_manager is None
            or binding.provider != self._search.provider
        ):
            raise SearchRouteNotPermitted("Configure and admit a named research search provider")
        provider = self._search_manager.get_search_provider(binding.provider)
        if isinstance(provider, SerperSearchProvider):
            if not (binding.max_metered_attempts and self._search.max_metered_attempts):
                raise SearchRouteNotPermitted("Serper needs explicit admission of metered attempts")
            if not provider.research_admissible:
                raise SearchRouteNotPermitted(
                    "Research Serper requires the standard HTTPS route, trusted TLS, one attempt, "
                    "a response byte limit, disabled environment proxies and disabled raw payload logging"
                )
        elif not isinstance(provider, SearxngSearchProvider):
            raise SearchRouteNotPermitted(
                "The native research route currently admits configured SearXNG and explicitly metered Serper"
            )
        if binding.fingerprint and provider.endpoint_fingerprint != binding.fingerprint:
            raise SearchRouteNotPermitted(
                "The configured search endpoint differs from the job admission"
            )
        return provider

    def create_job(
        self,
        tasks: tuple[TaskSpec, ...],
        *,
        task_limit: int | None = None,
        search_result_limit: int | None = None,
        request_id: str | None = None,
    ) -> str:
        """Create a durable job. Search tasks can admit validated source URLs."""
        submission = None
        if request_id is not None:
            intent = json.dumps(
                [1, [[task.kind, task.input] for task in tasks], task_limit, search_result_limit],
                separators=(",", ":"), allow_nan=False,
            )
            submission = (
                _request_digest(request_id),
                hashlib.sha256(intent.encode()).hexdigest(),
            )
            existing = self.ledger.submitted_job(*submission)
            if existing is not None:
                return existing
        limit = self._task_limit if task_limit is None else task_limit
        if type(limit) is not int or not 0 < limit <= self._task_limit:
            raise ValueError("Task limit must be within the configured limit")
        search = None
        if any(task.kind == "search" for task in tasks):
            provider = self._search_provider(self._search)
            assert self._search is not None
            hit_limit = (
                self._search.result_limit if search_result_limit is None else search_result_limit
            )
            if type(hit_limit) is not int or not 0 < hit_limit <= self._search.result_limit:
                raise ValueError("Search result limit must be within the configured limit")
            search = replace(
                self._search,
                result_limit=hit_limit,
                fingerprint=provider.endpoint_fingerprint,
                disclosure_origin=provider.disclosure_origin,
                metered=isinstance(provider, SerperSearchProvider),
            )
        admitted = tuple(
            dict.fromkeys(
                TaskSpec("fetch", str(public_url(task.input, self.fetch_policy)))
                if task.kind == "fetch"
                else task
                for task in tasks
            )
        )
        return self.ledger.create(
            admitted,
            policy=self.fetch_policy,
            search=search,
            task_limit=limit,
            submission=submission,
        )

    async def job_progress(self, job_id: str) -> JobProgress:
        """Inspect a saved job without claiming tasks or disclosing its inputs."""
        return await asyncio.to_thread(self.ledger.progress, job_id)

    async def search(self, query: str, *, result_limit: int | None = None) -> dict:
        """Run one search and retain its disclosure, usage and unverified leads."""
        job_id = await asyncio.to_thread(
            self.create_job,
            (TaskSpec("search", query),),
            task_limit=1,
            search_result_limit=result_limit,
        )
        status = await self.run(job_id)
        events = await asyncio.to_thread(self.ledger.events, job_id)
        outcome = next((e.payload["outcome"] for e in events if e.kind == "search.result"), {})
        if not outcome and any(e.kind == "search.not_admitted" for e in events):
            outcome = {
                "error": "budget_exhausted",
                "message": "The configured search attempt limit was reached",
            }
        return {"job_id": job_id, "job_status": status, **outcome}

    async def fetch(self, request: FetchRequest) -> SourceEvidence:
        async with self._running_requests:
            return await self._collect(self._broker, request)

    async def revalidate_source(self, snapshot_id: str) -> RevalidatedSource:
        """Check a retained source without changing the original citation coordinates."""
        async with self._running_requests:
            receipt = await self._broker.revalidate(snapshot_id)
            current = None
            if receipt.new_snapshot_id:
                record = await self.store.get(receipt.new_snapshot_id)
                if record is None:
                    raise ResearchIntegrityError("The revalidated source is missing its new snapshot")
                current = await self._extract(record)
            return RevalidatedSource(receipt, current)

    async def _collect(
        self,
        broker: FetchBroker,
        request: FetchRequest,
        *,
        effect_id: str | None = None,
    ) -> SourceEvidence:
        return await self._extract(await broker.fetch(request, effect_id=effect_id))

    async def _extract(self, record: StoredSnapshot) -> SourceEvidence:
        try:
            page = await asyncio.to_thread(extract_document, record.snapshot, record.body)
        except UnsupportedContentError as error:
            return SourceEvidence(record.snapshot, None, str(error))
        await self.store.put_extraction(page)
        return SourceEvidence(record.snapshot, page)

    async def read_passage(
        self,
        snapshot_id: str,
        extraction_id: str,
        start: int,
        end: int,
    ) -> PassageAnchor:
        if end - start > self._passage_limit:
            raise ValueError("Passage exceeds the configured character limit")
        return make_anchor(await self._page(snapshot_id, extraction_id), start, end)

    async def read_verified_passage(
        self,
        snapshot_id: str,
        extraction_id: str,
        *,
        start: int = 0,
        limit: int | None = None,
    ) -> PassagePage:
        """Read through retained text with exact Unicode offsets and a verified citation.

        The requested length is capped by this client's passage limit.
        The final page ends at the last retained code point. This reads local
        evidence only, including when the snapshot originally ended early.
        """
        if type(start) is not int or start < 0:
            raise ValueError("Passage start must be a nonnegative integer")
        if limit is None:
            limit = self._passage_limit
        if type(limit) is not int or limit <= 0:
            raise ValueError("Passage limit must be a positive integer")
        async with self._running_requests:
            record = await self.store.get(snapshot_id)
            if record is None:
                raise JobStateError("The requested snapshot was not found")
            page = await self._page(snapshot_id, extraction_id)
            return await asyncio.to_thread(
                _verified_passage_page, record, page, start, min(limit, self._passage_limit)
            )

    async def reopen_citation(
        self, snapshot_id: str, extraction_id: str, *, start: int, end: int, quote_sha256: str,
    ) -> PassageAnchor:
        """Resolve a compact citation reference to the exact archived quote."""
        if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in (snapshot_id, extraction_id, quote_sha256)):
            raise ValueError("Supply the snapshot, extraction and quote digests from a citation")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("Supply the start and end from a citation")
        if end - start > self._passage_limit:
            raise ValueError("Citation exceeds the configured passage limit")
        page = await self.read_verified_passage(snapshot_id, extraction_id, start=start, limit=end - start)
        if page.anchor.text_end != end or page.anchor.quote_sha256 != quote_sha256:
            raise ValueError("Citation digest or offsets do not match the archived quote")
        return page.anchor

    async def find_in_snapshot(
        self, snapshot_id: str, extraction_id: str, quote: str
    ) -> list[PassageAnchor]:
        if len(quote) > self._passage_limit:
            raise ValueError("Quote exceeds the configured character limit")
        return find_in_page(await self._page(snapshot_id, extraction_id), quote)

    async def verify_citation(self, anchor: PassageAnchor) -> bool:
        record = await self.store.get(anchor.snapshot_id)
        if record is None:
            return False
        page = await self.store.get_extraction(anchor.snapshot_id, anchor.extraction_id)
        if page is None:
            return False
        return await asyncio.to_thread(verify_anchor, record.snapshot, record.body, page, anchor)

    async def recheck_citation(
        self, snapshot_id: str, extraction_id: str, start: int, end: int,
        quote_sha256: str, revalidation_id: str,
    ) -> CitationRecheck:
        """Compare a verified quote with the exact archived successor, without fetching again."""
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("Supply valid offsets for the original citation")
        if end - start > min(self._max_quote_chars, self._passage_limit):
            raise ValueError("The citation exceeds the configured quote limit")
        receipt = await self.store.get_revalidation(snapshot_id, revalidation_id)
        if receipt is None:
            raise JobStateError("No matching revalidation for the original snapshot")
        original = (await self.read_verified_passage(snapshot_id, extraction_id, start=start, limit=end - start)).anchor
        if original.text_end != end or original.quote_sha256 != quote_sha256:
            raise ValueError("The original offsets and quote digest do not match")
        if receipt.outcome in {"not_modified", "same_representation"}:
            return CitationRecheck(revalidation_id, original, "still_present", original)
        if receipt.outcome == "gone":
            return CitationRecheck(revalidation_id, original, "gone", reason="source_unavailable")
        if receipt.outcome == "incomplete":
            return CitationRecheck(revalidation_id, original, "unconfirmed", reason="incomplete_snapshot")
        async with self._running_requests:
            record = await self.store.get(receipt.new_snapshot_id) if receipt.new_snapshot_id else None
            if record is None:
                raise ResearchIntegrityError("The revalidation's successor snapshot is missing")
            page = (await self._extract(record)).extraction
            if page is None:
                return CitationRecheck(revalidation_id, original, "unconfirmed", reason="no_extractable_text")
            matches = await asyncio.to_thread(find_in_page, page, original.exact, limit=2)
        if not matches:
            return CitationRecheck(revalidation_id, original, "gone", reason="quote_absent")
        if len(matches) != 1:
            return CitationRecheck(revalidation_id, original, "ambiguous", reason="multiple_exact_matches")
        current = matches[0]
        outcome = "still_present" if current.text_start == original.text_start else "moved"
        return CitationRecheck(revalidation_id, original, outcome, current)

    async def find_verified_citations(
        self,
        snapshot_id: str,
        extraction_id: str,
        quote: str,
        *,
        limit: int = MAX_FIND_RESULTS,
    ) -> list[PassageAnchor]:
        """Load and verify a source once when looking for multiple occurrences."""
        if len(quote) > self._passage_limit:
            raise ValueError("Quote exceeds the configured character limit")
        record = await self.store.get(snapshot_id)
        if record is None:
            raise JobStateError("The requested snapshot was not found")
        page = await self._page(snapshot_id, extraction_id)
        matches = await asyncio.to_thread(find_in_page, page, quote, limit=limit)
        checks = await asyncio.to_thread(
            verify_anchors, record.snapshot, record.body, page, matches
        )
        return [anchor for anchor, valid in zip(matches, checks, strict=True) if valid]

    async def propose_claim(
        self,
        job_id: str,
        draft: ClaimDraft,
        entity: EntityBinding | None,
        *,
        request_id: str | None = None,
    ) -> tuple[str, ClaimCheck]:
        """Check a proposed claim against sources that this job actually collected."""
        events = await asyncio.to_thread(self.ledger.events, job_id)
        intent = {"draft": asdict(draft), "entity": asdict(entity) if entity else None}
        submission = None
        if request_id is not None:
            submission = (_request_digest(request_id), report_digest(intent))
            if saved := _submitted_claim(events, *submission):
                return saved
        check = await self._check_claim(self._admitted_sources(events), draft, entity)
        claim_id = await asyncio.to_thread(
            self.ledger.record_claim,
            job_id,
            {**intent, "check": asdict(check)},
            submission=submission,
        )
        if request_id is not None:
            saved = await self.claim_submission(job_id, request_id)
            if saved is None or saved[0] != claim_id:
                raise ResearchIntegrityError("The saved claim submission is unavailable")
            return saved
        return claim_id, check

    async def claim_submission(self, job_id: str, request_id: str) -> tuple[str, ClaimCheck] | None:
        """Read the original verdict for an admitted claim request."""
        key = _request_digest(request_id)
        events = await asyncio.to_thread(self.ledger.events, job_id)
        return _submitted_claim(events, key)

    async def admit_revalidated_source(self, job_id: str, snapshot_id: str, revalidation_id: str) -> dict:
        """Explicitly add a changed source to a job's evidence without revising existing claims."""
        events = await asyncio.to_thread(self.ledger.events, job_id)
        admitted = self._admitted_sources(events)
        if snapshot_id not in admitted:
            raise JobStateError("The original snapshot was not admitted by this job")
        latest = await self.store.latest_revalidation(snapshot_id)
        if (latest is None or latest.revalidation_id != revalidation_id
                or latest.outcome != "changed" or not latest.new_snapshot_id):
            raise JobStateError("Choose the latest complete revalidation that changed this source")
        record = await self.store.get(latest.new_snapshot_id)
        if record is None:
            raise ResearchIntegrityError("The revalidation's successor snapshot is missing")
        snapshot = record.snapshot
        policy = _intersection(await asyncio.to_thread(self.ledger.policy, job_id), self.fetch_policy)
        hops = (snapshot.requested_url, *snapshot.redirect_chain, snapshot.final_url)
        hosts = {public_url(url, policy).raw_host for url in hops}
        if (snapshot.tier != "T1_host_bytes" or snapshot.fetcher_id != "host_direct"
                or snapshot.truncated or snapshot.body_len > policy.max_bytes
                or len(snapshot.redirect_chain) > policy.max_redirects
                or (snapshot.robots == "override" and not hosts.issubset(policy.robots_overrides))):
            raise JobStateError("The revalidated source exceeds the job's current fetch policy")
        async with self._running_requests:
            evidence = await self._extract(record)
        page = evidence.extraction
        if page is None:
            raise JobStateError("The revalidated source has no extractable text")
        payload = {
            "url": snapshot.final_url, "snapshot_id": snapshot.snapshot_id, "truncated": False,
            "extraction_id": page.extraction.extraction_id, "extraction_issue": None,
            "revalidated_from": snapshot_id, "revalidation_id": revalidation_id,
        }
        if snapshot.snapshot_id not in admitted:
            await asyncio.to_thread(self.ledger.record_source_admission, job_id, payload)
        return payload

    @staticmethod
    def _admitted_sources(events: tuple[LedgerEvent, ...]) -> frozenset[str]:
        return frozenset(
            source["snapshot_id"] for event in events if (source := _admitted_source(event))
        )

    async def _check_claim(
        self,
        snapshot_ids: frozenset[str],
        draft: ClaimDraft,
        entity: EntityBinding | None,
        *,
        now: datetime | None = None,
    ) -> ClaimCheck:
        return await check_claim(
            self.store,
            draft,
            entity,
            admitted_snapshot_ids=snapshot_ids,
            now=datetime.now(UTC) if now is None else now,
            max_age=self._max_source_age,
            max_quote_chars=self._max_quote_chars,
        )

    async def report(self, job_id: str) -> dict:
        """Project the verified ledger into a local draft with provenance and usage."""
        report, _ = await self._draft_report(job_id)
        return {**report, "report_sha256": report_digest(report)}

    async def validate_report(self, job_id: str, *, draft_sha256: str) -> dict:
        """Recheck and retain the exact reviewed draft locally."""
        if not re.fullmatch(r"[0-9a-f]{64}", draft_sha256):
            raise ValueError("Supply the report_sha256 from the research draft")
        report, ledger_digest = await self._draft_report(job_id)
        if report_digest(report) != draft_sha256:
            raise JobStateError("Research report changed. Review the latest draft before validating it")
        if report["job_status"] != "completed":
            raise JobStateError("Only a completed research job can have a validated report")
        if any(
            source["tier"] != "T1_host_bytes" or source["fetcher_id"] != HOST_DIRECT
            for source in report["sources"]
        ):
            raise JobStateError("A validated report requires admitted public host-direct sources")
        if any(
            issue["code"] == IssueCode.INTEGRITY
            for claim in report["claims"] for issue in claim["issues"]
        ):
            raise ResearchIntegrityError("A claim references a damaged evidence record")
        return await asyncio.to_thread(self.ledger.save_report_validation, job_id, ledger_digest, report)

    async def read_validated_report(self, job_id: str, digest: str) -> dict:
        """Read the exact locally retained report and check its content digest."""
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Supply the saved research report's SHA-256 digest")
        return await asyncio.to_thread(self.ledger.read_report_validation, job_id, digest)

    async def publish_report(self, job_id: str, *, approval: ReportApproval) -> dict:
        """Record approval and return the published artifact from local state."""
        if not isinstance(approval, ReportApproval):
            raise TypeError("Publishing a research report requires an explicit ReportApproval")
        digest = approval.report_sha256
        existing = await asyncio.to_thread(self.ledger.find_report_publication, job_id, digest)
        if existing is not None:
            return existing
        await self.read_validated_report(job_id, digest)
        report, ledger_digest = await self._draft_report(job_id)
        if report_digest(report) != digest:
            raise JobStateError("Research report changed. Review and validate the latest draft before publishing")
        return await asyncio.to_thread(
            self.ledger.save_report_publication, job_id, ledger_digest, digest, approval.approved_by,
        )

    async def read_published_report(self, job_id: str, digest: str) -> dict:
        """Retrieve an approved artifact and verify the report and approval digests."""
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Supply the published research report's SHA-256 digest")
        publication = await asyncio.to_thread(self.ledger.find_report_publication, job_id, digest)
        if publication is None:
            raise JobStateError("Published research report does not exist for this job")
        return publication

    async def _draft_report(self, job_id: str) -> tuple[dict, str]:
        state, events = await asyncio.to_thread(self.ledger.snapshot, job_id)
        sections, usage = _report_projection(events)
        snapshot_ids = frozenset(row["snapshot_id"] for row in sections["sources"])
        now = datetime.now(UTC)
        ledger_digest = events[-1].digest
        current = await self._report_revision(ledger_digest, snapshot_ids, now)
        materialized = {
            section: await self._materialize_report_rows(section, rows, snapshot_ids, now)
            for section, rows in sections.items()
        }
        if current != await self._report_revision(ledger_digest, snapshot_ids, datetime.now(UTC)):
            raise JobStateError("Research report changed while reading. Reopen the draft")
        return {
            "job_id": job_id,
            "job_status": state,
            "report_status": "draft",
            "revision": current,
            **materialized,
            "usage": usage,
            "disclosure_summary": {
                "search_providers": sorted({row["provider"] for row in sections["disclosures"]}),
                "source_fetchers": sorted({row["fetcher_id"] for row in materialized["sources"]}),
                "unresolved_entities": sorted({
                    claim["entity_id"] for claim in materialized["claims"]
                    if any(
                        issue["subject"] == "binding" or issue["code"] == "entity_unbound"
                        for issue in claim["issues"]
                    )
                }),
            },
        }, ledger_digest

    async def read_report_page(
        self, job_id: str, section: ReportSection, *, limit: int, start: int = 0, revision: str | None = None,
    ) -> ReportPage:
        """Read a section from the pinned job ledger and source freshness records."""
        if section not in REPORT_SECTIONS:
            raise ValueError("Unknown research report section")
        if type(start) is not int or start < 0 or type(limit) is not int or limit < 1:
            raise ValueError("Report start must be nonnegative and limit must be positive, both integers")
        if start and not revision:
            raise ValueError("A report continuation requires the previous page's revision")
        async with self._running_requests:
            state, events = await asyncio.to_thread(self.ledger.snapshot, job_id)
            sections, _ = _report_projection(events)
            rows = sections[section]
            if start and start >= len(rows):
                raise ValueError("Report start is outside the section")
            snapshot_ids = frozenset(row["snapshot_id"] for row in sections["sources"])
            now = datetime.now(UTC)
            current = await self._report_revision(events[-1].digest, snapshot_ids, now)
            if revision is not None and revision != current:
                raise JobStateError("Research report changed. Start the section again at offset zero")
            selected = await self._materialize_report_rows(section, rows[start:start + limit], snapshot_ids, now)
            if current != await self._report_revision(events[-1].digest, snapshot_ids, datetime.now(UTC)):
                raise JobStateError("Research report changed. Start the section again at offset zero")
            return ReportPage(job_id, state, current, section, start, len(rows), tuple(selected))

    async def read_claim(self, job_id: str, claim_id: str) -> dict:
        """Reopen one recorded finding and recheck its cited evidence offline."""
        if not isinstance(claim_id, str) or not re.fullmatch(r"[0-9a-f]{64}", claim_id):
            raise ValueError("Supply the recorded research claim id")
        async with self._running_requests:
            state, events = await asyncio.to_thread(self.ledger.snapshot, job_id)
            payload = next(
                (event.payload for event in events
                 if event.kind == "claim.checked" and event.payload["claim_id"] == claim_id),
                None,
            )
            if payload is None:
                raise JobStateError("Research claim does not exist for this job")
            admitted = self._admitted_sources(events)
            referenced = admitted & _claim_source_ids(payload)
            now = datetime.now(UTC)
            revision = await self._report_revision(claim_id, referenced, now)
            claim = await self._report_claim(payload, admitted, now)
            if revision != await self._report_revision(claim_id, referenced, datetime.now(UTC)):
                raise JobStateError("Research claim evidence changed while reading. Reopen the claim")
        return {"job_id": job_id, "job_status": state, "claim": claim}

    async def _report_revision(self, ledger_digest: str, snapshot_ids: frozenset[str], now: datetime) -> str:
        sources = []
        for snapshot_id, snapshot, checked in await self.store.report_source_versions(snapshot_ids):
            freshness = (
                source_freshness(snapshot, checked, now, self._max_source_age)
                if snapshot is not None else "missing"
            )
            sources.append((snapshot_id, checked.revalidation_id if checked else None, freshness))
        fingerprint = ("report-v3", ledger_digest, self._max_quote_chars, str(self._max_source_age), sources)
        return hashlib.sha256(json.dumps(fingerprint, separators=(",", ":")).encode()).hexdigest()

    async def _materialize_report_rows(
        self, section: ReportSection, rows: list[dict], snapshot_ids: frozenset[str], now: datetime,
    ) -> list[dict]:
        if section == "sources":
            return [await self._report_source(row) for row in rows]
        if section == "claims":
            return [await self._report_claim(row, snapshot_ids, now) for row in rows]
        return rows

    async def _report_source(self, outcome: dict) -> dict:
        record = await self.store.get(outcome["snapshot_id"])
        if record is None:
            raise ResearchIntegrityError("Report source is missing its snapshot")
        snapshot = record.snapshot
        checked = await self.store.latest_revalidation(snapshot.snapshot_id)
        return {
            **outcome,
            "fetched_at": snapshot.fetched_at.isoformat(),
            "body_sha256": snapshot.body_sha256,
            "tier": snapshot.tier,
            "fetcher_id": snapshot.fetcher_id,
            **({"revalidation": asdict(checked) | {"checked_at": checked.checked_at.isoformat()}}
               if checked is not None else {}),
        }

    async def _report_claim(self, payload: dict, snapshot_ids: frozenset[str], now: datetime) -> dict:
        draft = ClaimDraft.from_dict(payload["draft"])
        entity = EntityBinding.from_dict(payload["entity"]) if payload["entity"] else None
        check = payload["check"]
        if draft.status != "unverified":
            check = asdict(await self._check_claim(snapshot_ids, draft, entity, now=now))
        return {
            "claim_id": payload["claim_id"],
            "entity_id": draft.entity_id,
            "feature_key": draft.feature_key,
            "statement": draft.statement,
            "requested_status": draft.status,
            "evidence": (
                [self._report_evidence(item) for item in draft.evidence]
                if check["status"] in {"supported", "contested"} else []
            ),
            **check,
        }

    def _report_evidence(self, item: PassageAnchor | ClaimEvidence) -> dict:
        if isinstance(item, ClaimEvidence):
            return {"stance": item.stance, "anchor": asdict(self._report_anchor(item.anchor))}
        return asdict(self._report_anchor(item))

    def _report_anchor(self, anchor: PassageAnchor) -> PassageAnchor:
        """Keep the exact quote and fit adjoining text in the report's quote cap."""
        room = self._max_quote_chars - len(anchor.exact)
        prefix_chars = min(len(anchor.prefix), room // 2)
        suffix_chars = min(len(anchor.suffix), room - prefix_chars)
        prefix_chars = min(len(anchor.prefix), room - suffix_chars)
        return replace(
            anchor,
            prefix=anchor.prefix[len(anchor.prefix) - prefix_chars:],
            suffix=anchor.suffix[:suffix_chars],
        )

    async def _page(self, snapshot_id: str, extraction_id: str) -> ExtractedPage:
        page = await self.store.get_extraction(snapshot_id, extraction_id)
        if page is None:
            raise JobStateError("The requested extraction was not found")
        return page

    async def run(self, job_id: str, *, resume_paused: bool = False) -> JobStatus:
        """Run available tasks, including deduplicated sources discovered by search."""
        if job_id in self._active:
            raise JobStateError("This research job already has active workers")
        workers: dict[asyncio.Task[bool], int] = {}
        self._active[job_id] = workers
        try:
            status = await asyncio.to_thread(self.ledger.status, job_id)
            if status != "running" and not (resume_paused and status == "paused"):
                return status
            bound = await asyncio.to_thread(self.ledger.policy, job_id)
            policy = _intersection(bound, self.fetch_policy)
            binding = await asyncio.to_thread(self.ledger.search_binding, job_id)
            if binding is not None:
                self._search_provider(binding)
            broker = self._broker if policy == self.fetch_policy else self._make_broker(policy)
            if resume_paused:
                await asyncio.to_thread(self.ledger.resume, job_id, allow_terminal=True)
            free = set(range(min(self._parallelism, policy.global_concurrency)))
            async with asyncio.TaskGroup() as group:
                while True:
                    if free:
                        runnable = await asyncio.to_thread(self.ledger.runnable_count, job_id)
                        for slot in sorted(free)[:runnable]:
                            task = group.create_task(self._worker(job_id, slot, broker, policy, binding))
                            workers[task] = slot
                            free.remove(slot)
                    if not workers:
                        break
                    done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
                    free.update(workers.pop(task) for task in done)
                    if not workers and not any(
                        task.result() for task in done if not task.cancelled() and task.exception() is None
                    ):
                        break
            return await asyncio.to_thread(self.ledger.status, job_id)
        finally:
            del self._active[job_id]

    async def pause(self, job_id: str) -> None:
        await asyncio.to_thread(self.ledger.pause, job_id)

    async def resume(self, job_id: str) -> JobProgress:
        """Unpause a job and run available work, or reopen its terminal status."""
        if job_id not in self._active:
            await self.run(job_id, resume_paused=True)
        return await self.job_progress(job_id)

    async def cancel(self, job_id: str) -> None:
        await asyncio.to_thread(self.ledger.cancel, job_id)
        workers = tuple(self._active.get(job_id, ()))
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    async def _worker(
        self,
        job_id: str,
        slot: int,
        broker: FetchBroker,
        policy: FetchPolicy,
        binding: SearchBinding | None,
    ) -> bool:
        async with self._running_requests:
            lease = await asyncio.to_thread(self.ledger.claim, job_id, f"worker-{slot}")
            if lease is None:
                return False
            disclosure = None
            if lease.task.kind == "search" and binding:
                disclosure = {
                    "provider": binding.provider,
                    "origin": binding.disclosure_origin,
                    "operation": "query",
                    "route": "metered_serper" if binding.metered else "operator_configured_searxng",
                }
            try:
                admitted = await asyncio.to_thread(
                    self.ledger.begin,
                    lease,
                    disclosure=disclosure,
                    metered_ceiling=self._search.max_metered_attempts if self._search else None,
                    store_metered_ceiling=self._store_metered_limit,
                )
                if not admitted:
                    return True
                await self._execute_owned(lease, broker, policy, binding)
            except LeaseLostError:
                return False
            except JobStateError:
                if await asyncio.to_thread(self.ledger.status, job_id) != "running":
                    return False
                raise
            return True

    async def _execute_owned(
        self,
        lease: TaskLease,
        broker: FetchBroker,
        policy: FetchPolicy,
        binding: SearchBinding | None,
    ) -> None:
        """Run one admitted attempt and settle its result under the same lease."""
        expires_at = lease.expires_at

        async def watch_lease() -> None:
            nonlocal expires_at
            interval = self.ledger.lease_s / 3
            loop = asyncio.get_running_loop()
            renew_at = loop.time() + interval
            delay = min(interval, self._cancel_poll_s)
            while True:
                await asyncio.sleep(min(delay, self.ledger._lease_time_left(expires_at)))
                if not self.ledger._lease_time_left(expires_at):
                    raise LeaseLostError("Research lease expired before its next observation")
                try:
                    if loop.time() >= renew_at:
                        expires_at = await asyncio.to_thread(self.ledger.heartbeat, lease)
                        renew_at = loop.time() + interval
                    else:
                        await asyncio.to_thread(self.ledger.check_lease, lease)
                except sqlite3.OperationalError as exc:
                    if not _is_sqlite_contention(exc):
                        raise
                    # A failed read or heartbeat leaves the last confirmed
                    # expiry in force. An overdue heartbeat retries at poll speed.
                    delay = self._cancel_poll_s
                else:
                    delay = max(0.0, min(renew_at - loop.time(), self._cancel_poll_s))

        operation = asyncio.create_task(self._execute(lease, broker, policy, binding))
        watcher = asyncio.create_task(watch_lease())
        success = True
        try:
            done, _ = await asyncio.wait((operation, watcher), return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                watcher.result()
            result, followups = operation.result()
        except JobStateError:
            raise
        except (ConfigError, SearchProviderError, ResearchError) as error:
            success = False
            followups = ()
            result = {
                "error": type(error).__name__,
                "message": "Search provider request failed"
                if isinstance(error, SearchProviderError)
                else str(error),
            }
        finally:
            operation.cancel()
            watcher.cancel()
            await asyncio.gather(operation, watcher, return_exceptions=True)

        while True:
            try:
                await asyncio.to_thread(
                    self.ledger.finish, lease, result, success=success, followups=followups,
                )
                return
            except sqlite3.OperationalError as exc:
                if not _is_sqlite_contention(exc):
                    raise
            # The failed transaction rolled back. Retry only its buffered outcome.
            await asyncio.sleep(min(self._cancel_poll_s, self.ledger._lease_time_left(expires_at)))
            if not self.ledger._lease_time_left(expires_at):
                raise LeaseLostError("Research lease expired before result settlement")
            # A WAL reader can see a committed cancellation or a replacement
            # lease while another writer still blocks the settlement transaction.
            try:
                await asyncio.to_thread(self.ledger.check_lease, lease)
            except sqlite3.OperationalError as exc:
                if not _is_sqlite_contention(exc):
                    raise

    async def _execute(
        self,
        lease: TaskLease,
        broker: FetchBroker,
        policy: FetchPolicy,
        binding: SearchBinding | None,
    ) -> tuple[dict, tuple[TaskSpec, ...]]:
        if lease.task.kind == "fetch":
            evidence = await self._collect(
                broker,
                FetchRequest(lease.task.input),
                effect_id=f"{lease.job_id}:{lease.ordinal}",
            )
            snapshot, page = evidence.snapshot, evidence.extraction
            return {
                "url": snapshot.final_url,
                "snapshot_id": snapshot.snapshot_id,
                "extraction_id": page.extraction.extraction_id if page else None,
                "extraction_issue": evidence.extraction_issue,
                "truncated": snapshot.truncated,
            }, ()
        provider = self._search_provider(binding)
        assert binding is not None and self._search is not None
        count = min(binding.result_limit, self._search.result_limit)
        try:
            async with asyncio.timeout(policy.deadline_s):
                options = {"search_type": "search"} if binding.metered else {}
                result = await provider.web_search(lease.task.input, count=count, **options)
        except TimeoutError:
            raise DeadlineExceeded("Search reached the research deadline") from None
        if not result.success:
            raise SearchProviderError(
                binding.provider, "Search provider did not return a successful result"
            )
        sources: list[TaskSpec] = []
        hits: list[dict[str, str]] = []
        for item in result.items[:count]:
            try:
                url = str(public_url(item.url, policy))
            except URLNotPermitted:
                continue
            sources.append(TaskSpec("fetch", url))
            hits.append({"url": url, "title": item.title, "snippet": item.description})
        receipt = {"provider": result.provider, "hits": hits, "provenance": "search_leads"}
        if binding.metered:
            # Preserve a provider-reported credit count. Missing cost stays unknown.
            receipt["reported_credits"] = (
                result.cost
                if type(result.cost) in {int, float}
                and math.isfinite(result.cost)
                and result.cost >= 0
                else None
            )
        return receipt, tuple(sources)

    async def aclose(self) -> None:
        if self._search_manager is not None:
            await self._search_manager.close_all()
