"""Deterministic claim validation against stored snapshots (spec §10).

Gating here is exact and offline: stored bytes, stored extractions and exact
anchors via :func:`llmcore.research.evidence.verify_anchor`. Nothing is
relocated, nothing is model-judged, and entailment is always recorded as
``not_checked``.

Rules applied to every cited anchor:

* its snapshot is in the caller's set admitted for this job;
* the snapshot and extraction load intact from the :class:`SnapshotStore`
  and the anchor verifies exactly against them;
* the source is public host-direct T1 (``fetcher_id == "host_direct"``) or
  T2 from a fetcher the caller explicitly admits as provider-mediated;
  T3 (model-reported) is never admissible;
* the snapshot is bound to the claim's entity: an :class:`EntityBinding` for
  the same entity has a verified anchor in the same snapshot;
* the snapshot is within ``max_age`` of ``now`` when a maximum age is given;
* the quote is at most ``max_quote_chars`` code points.

A claim with anchors on opposing sides is ``contested`` when both sides
pass the checks. ``context`` anchors give background. A draft with any
issue becomes ``unverified``. Explicit
``unverified`` and ``not_observed`` drafts keep their status when well formed;
``not_observed`` records observation scope (the examined sources), never proof
of absence.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal

from .errors import ResearchIntegrityError, UnsupportedContentError
from .evidence import ExtractedPage, verify_anchor
from .store import SnapshotStore, StoredSnapshot
from .types import PassageAnchor, Snapshot, SourceRevalidation

ClaimStatus = Literal["supported", "contested", "unverified", "not_observed"]
EvidenceStance = Literal["supports", "contradicts", "context"]
_STATUSES = frozenset({"supported", "contested", "unverified", "not_observed"})
_STANCES = frozenset({"supports", "contradicts", "context"})
HOST_DIRECT = "host_direct"
DEFAULT_MAX_QUOTE_CHARS = 300


class IssueCode(StrEnum):
    NO_EVIDENCE = "no_evidence"
    NO_SUPPORTING_EVIDENCE = "no_supporting_evidence"
    NO_CONTRADICTING_EVIDENCE = "no_contradicting_evidence"
    CONFLICTING_STANCE = "conflicting_stance"
    EVIDENCE_ON_NOT_OBSERVED = "evidence_on_not_observed"
    NO_EXAMINED_SOURCES = "no_examined_sources"
    SOURCE_NOT_ADMITTED = "source_not_admitted"
    SOURCE_MISSING = "source_missing"
    EXTRACTION_MISSING = "extraction_missing"
    INTEGRITY = "integrity"
    UNSUPPORTED_CONTENT = "unsupported_content"
    ANCHOR_MISMATCH = "anchor_mismatch"
    MODEL_REPORTED = "model_reported"
    TIER_NOT_ADMITTED = "tier_not_admitted"
    STALE_SOURCE = "stale_source"
    FETCHED_IN_FUTURE = "fetched_in_future"
    QUOTE_TOO_LONG = "quote_too_long"
    ENTITY_MISMATCH = "entity_mismatch"
    ENTITY_UNBOUND = "entity_unbound"
    ENTITY_NAME_NOT_CITED = "entity_name_not_cited"


IssueSubject = Literal["claim", "evidence", "binding", "examined"]


@dataclass(frozen=True, slots=True)
class ClaimIssue:
    code: IssueCode
    subject: IssueSubject
    snapshot_id: str | None = None


def _anchors(value: object, name: str) -> tuple[PassageAnchor, ...]:
    items = tuple(value)  # type: ignore[arg-type]
    if not all(isinstance(item, PassageAnchor) for item in items):
        raise TypeError(f"{name} must contain only PassageAnchor values")
    return items


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _normalized_name(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


@dataclass(frozen=True, slots=True)
class EntityBinding:
    """Anchors showing that specific sources are about ``entity_id``."""

    entity_id: str
    anchors: tuple[PassageAnchor, ...]
    aliases: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict) -> "EntityBinding":
        return cls(
            **{
                **value,
                "anchors": tuple(PassageAnchor.from_dict(item) for item in value["anchors"]),
            }
        )

    def __post_init__(self) -> None:
        _text(self.entity_id, "entity_id")
        object.__setattr__(self, "anchors", _anchors(self.anchors, "anchors"))
        if not self.anchors:
            raise ValueError("an entity binding needs at least one anchor")
        if not all(isinstance(alias, str) and _normalized_name(alias) for alias in self.aliases):
            raise ValueError("entity aliases must contain names")
        object.__setattr__(self, "aliases", tuple(self.aliases))


@dataclass(frozen=True, slots=True)
class ClaimEvidence:
    """An anchor with the submitter's stated relationship to the claim."""

    anchor: PassageAnchor
    stance: EvidenceStance

    def __post_init__(self) -> None:
        if not isinstance(self.anchor, PassageAnchor):
            raise TypeError("Evidence requires a PassageAnchor")
        if not isinstance(self.stance, str) or self.stance not in _STANCES:
            raise ValueError(f"stance must be one of {sorted(_STANCES)}")

    @classmethod
    def from_dict(cls, value: dict) -> "ClaimEvidence":
        return cls(PassageAnchor.from_dict(value["anchor"]), value["stance"])


@dataclass(frozen=True, slots=True)
class ClaimDraft:
    entity_id: str
    feature_key: str
    statement: str
    evidence: tuple[PassageAnchor | ClaimEvidence, ...]
    status: ClaimStatus = "supported"
    examined_source_ids: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict) -> "ClaimDraft":
        return cls(
            **{
                **value,
                "evidence": tuple(
                    ClaimEvidence.from_dict(item) if "anchor" in item else PassageAnchor.from_dict(item)
                    for item in value["evidence"]
                ),
            }
        )

    def __post_init__(self) -> None:
        _text(self.entity_id, "entity_id")
        _text(self.feature_key, "feature_key")
        _text(self.statement, "statement")
        if self.status not in _STATUSES:
            raise ValueError(f"status must be one of {sorted(_STATUSES)}")
        evidence = tuple(self.evidence)
        if not all(isinstance(item, (PassageAnchor, ClaimEvidence)) for item in evidence):
            raise TypeError("evidence must contain PassageAnchor or ClaimEvidence values")
        object.__setattr__(self, "evidence", evidence)
        examined = tuple(self.examined_source_ids)
        if not all(isinstance(item, str) and item for item in examined):
            raise ValueError("examined_source_ids must be non-empty strings")
        object.__setattr__(self, "examined_source_ids", examined)


@dataclass(frozen=True, slots=True)
class ClaimCheck:
    """Outcome of :func:`check_claim`. ``status`` is the effective status."""

    status: ClaimStatus
    issues: tuple[ClaimIssue, ...]
    examined_source_ids: tuple[str, ...] = ()
    entailment: Literal["not_checked"] = "not_checked"

    @classmethod
    def from_dict(cls, value: dict) -> "ClaimCheck":
        return cls(
            status=value["status"],
            issues=tuple(
                ClaimIssue(IssueCode(row["code"]), row["subject"], row.get("snapshot_id"))
                for row in value["issues"]
            ),
            examined_source_ids=tuple(value["examined_source_ids"]),
            entailment=value["entailment"],
        )

    @property
    def verified(self) -> bool:
        """Whether the claim cleared the checks as an affirmative supported finding."""
        return self.status == "supported" and not self.issues

    @property
    def codes(self) -> frozenset[IssueCode]:
        return frozenset(issue.code for issue in self.issues)


@dataclass
class _Checker:
    store: SnapshotStore
    admitted: frozenset[str]
    provider_mediated: frozenset[str]
    now: datetime | None
    max_age: timedelta | None
    _snapshots: dict[str, StoredSnapshot | IssueCode] = field(default_factory=dict)
    _freshness: dict[str, IssueCode | None] = field(default_factory=dict)

    async def snapshot(self, snapshot_id: object) -> StoredSnapshot | IssueCode:
        if not isinstance(snapshot_id, str) or snapshot_id not in self.admitted:
            return IssueCode.SOURCE_NOT_ADMITTED
        if snapshot_id not in self._snapshots:
            try:
                record = await self.store.get(snapshot_id)
            except ResearchIntegrityError:
                result: StoredSnapshot | IssueCode = IssueCode.INTEGRITY
            else:
                result = IssueCode.SOURCE_MISSING if record is None else record
            if isinstance(result, StoredSnapshot):
                tier = self._tier_issue(result.snapshot)
                result = tier if tier is not None else result
            self._snapshots[snapshot_id] = result
        return self._snapshots[snapshot_id]

    def _tier_issue(self, snapshot: Snapshot) -> IssueCode | None:
        if snapshot.tier == "T1_host_bytes" and snapshot.fetcher_id == HOST_DIRECT:
            return None
        if (
            snapshot.tier == "T2_provider_mediated"
            and snapshot.fetcher_id in self.provider_mediated
        ):
            return None
        if snapshot.tier == "T3_model_reported":
            return IssueCode.MODEL_REPORTED
        return IssueCode.TIER_NOT_ADMITTED

    async def anchor(self, anchor: PassageAnchor) -> tuple[IssueCode | None, Snapshot | None]:
        """Return ``(issue, snapshot)``; the snapshot is set only when the anchor verified."""
        record = await self.snapshot(anchor.snapshot_id)
        if isinstance(record, IssueCode):
            return record, None
        if not isinstance(anchor.extraction_id, str):
            return IssueCode.ANCHOR_MISMATCH, None
        try:
            page: ExtractedPage | None = await self.store.get_extraction(
                anchor.snapshot_id, anchor.extraction_id
            )
            if page is None:
                return IssueCode.EXTRACTION_MISSING, None
            if not await asyncio.to_thread(
                verify_anchor, record.snapshot, record.body, page, anchor
            ):
                return IssueCode.ANCHOR_MISMATCH, None
        except ResearchIntegrityError:
            return IssueCode.INTEGRITY, None
        except UnsupportedContentError:
            return IssueCode.UNSUPPORTED_CONTENT, None
        except (TypeError, ValueError):
            return IssueCode.ANCHOR_MISMATCH, None
        return None, record.snapshot

    async def freshness(self, snapshot: Snapshot) -> IssueCode | None:
        if snapshot.snapshot_id not in self._freshness:
            self._freshness[snapshot.snapshot_id] = await self._check_freshness(snapshot)
        return self._freshness[snapshot.snapshot_id]

    async def _check_freshness(self, snapshot: Snapshot) -> IssueCode | None:
        try:
            verified = await self.store.latest_revalidation(snapshot.snapshot_id)
        except ResearchIntegrityError:
            return IssueCode.INTEGRITY
        return source_freshness(snapshot, verified, self.now, self.max_age)


def source_freshness(
    snapshot: Snapshot,
    verified: SourceRevalidation | None,
    now: datetime | None,
    max_age: timedelta | None,
) -> IssueCode | None:
    """Apply the same source-age rule to claims and report revisions."""
    fetched_at = snapshot.fetched_at
    if verified is not None:
        if now is not None and verified.checked_at > now:
            return IssueCode.FETCHED_IN_FUTURE
        if verified.outcome not in {"not_modified", "same_representation"}:
            return IssueCode.STALE_SOURCE
        fetched_at = max(fetched_at, verified.checked_at)
    if max_age is None or now is None:
        return None
    age = now - fetched_at
    if age < timedelta(0):
        return IssueCode.FETCHED_IN_FUTURE
    return IssueCode.STALE_SOURCE if age > max_age else None


async def check_claim(
    store: SnapshotStore,
    draft: ClaimDraft,
    binding: EntityBinding | None,
    *,
    admitted_snapshot_ids: frozenset[str],
    provider_mediated_fetchers: frozenset[str] = frozenset(),
    now: datetime | None = None,
    max_age: timedelta | None = None,
    max_quote_chars: int = DEFAULT_MAX_QUOTE_CHARS,
) -> ClaimCheck:
    """Validate one claim draft deterministically; see the module docstring.

    ``admitted_snapshot_ids`` are the snapshots admitted as public sources for
    this job. ``provider_mediated_fetchers`` names T2 fetcher ids the caller
    explicitly admits. ``max_age`` requires a timezone-aware ``now``.
    """
    if not isinstance(draft, ClaimDraft):
        raise TypeError("draft must be a ClaimDraft")
    if binding is not None and not isinstance(binding, EntityBinding):
        raise TypeError("binding must be an EntityBinding or None")
    if max_age is not None and (now is None or now.utcoffset() is None):
        raise ValueError("max_age requires a timezone-aware now")
    if max_age is not None and max_age < timedelta(0):
        raise ValueError("max_age must be nonnegative")
    if type(max_quote_chars) is not int or max_quote_chars < 1:
        raise ValueError("max_quote_chars must be a positive int")
    checker = _Checker(
        store,
        frozenset(admitted_snapshot_ids),
        frozenset(provider_mediated_fetchers),
        now,
        max_age,
    )
    issues: list[ClaimIssue] = []
    evidence = tuple(
        item if isinstance(item, ClaimEvidence) else ClaimEvidence(item, "supports")
        for item in draft.evidence
    )
    stances = {item.stance for item in evidence}

    if draft.status == "supported" and not evidence:
        issues.append(ClaimIssue(IssueCode.NO_EVIDENCE, "claim"))
    elif draft.status in {"supported", "contested"} and "supports" not in stances:
        issues.append(ClaimIssue(IssueCode.NO_SUPPORTING_EVIDENCE, "claim"))
    if draft.status == "contested" and "contradicts" not in stances:
        issues.append(ClaimIssue(IssueCode.NO_CONTRADICTING_EVIDENCE, "claim"))
    if draft.status == "not_observed":
        if draft.evidence:
            issues.append(ClaimIssue(IssueCode.EVIDENCE_ON_NOT_OBSERVED, "claim"))
        if not draft.examined_source_ids:
            issues.append(ClaimIssue(IssueCode.NO_EXAMINED_SOURCES, "claim"))

    for source_id in draft.examined_source_ids:
        record = await checker.snapshot(source_id)
        if isinstance(record, IssueCode):
            issues.append(ClaimIssue(record, "examined", source_id))
        elif stale := await checker.freshness(record.snapshot):
            issues.append(ClaimIssue(stale, "examined", source_id))

    if evidence:
        bound = await _bound_sources(checker, draft, binding, issues)
        quote_stances: dict[str, EvidenceStance] = {}
        for item in evidence:
            anchor = item.anchor
            code, snapshot = await checker.anchor(anchor)
            sid = anchor.snapshot_id if isinstance(anchor.snapshot_id, str) else None
            if code is not None:
                issues.append(ClaimIssue(code, "evidence", sid))
                continue
            assert snapshot is not None
            if bound is not None and snapshot.snapshot_id not in bound:
                issues.append(ClaimIssue(IssueCode.ENTITY_UNBOUND, "evidence", sid))
            stale = await checker.freshness(snapshot)
            if stale is not None:
                issues.append(ClaimIssue(stale, "evidence", sid))
            if len(anchor.exact) > max_quote_chars:
                issues.append(ClaimIssue(IssueCode.QUOTE_TOO_LONG, "evidence", sid))
            if item.stance != "context":
                previous = quote_stances.setdefault(anchor.quote_sha256, item.stance)
                if previous != item.stance:
                    issues.append(ClaimIssue(IssueCode.CONFLICTING_STANCE, "evidence", sid))

    status: ClaimStatus = draft.status
    if issues:
        status = "unverified"
    elif status == "supported" and "contradicts" in stances:
        status = "contested"
    return ClaimCheck(status, tuple(issues), draft.examined_source_ids)


async def _bound_sources(
    checker: _Checker,
    draft: ClaimDraft,
    binding: EntityBinding | None,
    issues: list[ClaimIssue],
) -> frozenset[str] | None:
    """Return snapshot ids verified by the binding, or ``None`` if already reported."""
    if binding is None:
        return frozenset()
    if binding.entity_id != draft.entity_id:
        issues.append(ClaimIssue(IssueCode.ENTITY_MISMATCH, "binding"))
        return None
    bound: set[str] = set()
    names = tuple(
        name for value in (binding.entity_id, *binding.aliases) if (name := _normalized_name(value))
    )
    for anchor in binding.anchors:
        code, snapshot = await checker.anchor(anchor)
        if code is not None:
            sid = anchor.snapshot_id if isinstance(anchor.snapshot_id, str) else None
            issues.append(ClaimIssue(code, "binding", sid))
        else:
            assert snapshot is not None
            quote = f" {_normalized_name(anchor.exact)} "
            if any(f" {name} " in quote for name in names):
                bound.add(snapshot.snapshot_id)
            else:
                issues.append(
                    ClaimIssue(IssueCode.ENTITY_NAME_NOT_CITED, "binding", snapshot.snapshot_id)
                )
    return frozenset(bound)
