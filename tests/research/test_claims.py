"""Offline tests for deterministic claim validation (spec §10)."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from llmcore.research.claims import (
    ClaimDraft,
    ClaimEvidence,
    EntityBinding,
    IssueCode,
    check_claim,
)
from llmcore.research.evidence import (
    ExtractedPage,
    extract_document,
    extraction_id_for,
    find_in_page,
)
from llmcore.research.store import SnapshotStore, StoredSnapshot, identify_snapshot
from llmcore.research.types import PassageAnchor, Snapshot

NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)
BODY = b"Acme Widget 3 product page.\nAcme Widget 3 supports SAML single sign-on.\n"


@pytest.fixture
def store(tmp_path) -> SnapshotStore:
    return SnapshotStore(tmp_path / "store")


async def put_source(
    store: SnapshotStore,
    body: bytes = BODY,
    *,
    url: str = "https://acme.example/widget",
    fetched_at: datetime = NOW - timedelta(hours=1),
    tier: str = "T1_host_bytes",
    fetcher_id: str = "host_direct",
) -> tuple[Snapshot, ExtractedPage]:
    snapshot = identify_snapshot(
        Snapshot(
            snapshot_id="",
            requested_url=url,
            final_url=url,
            redirect_chain=(),
            status=200,
            fetched_at=fetched_at,
            content_type="text/plain",
            declared_charset="utf-8",
            etag=None,
            last_modified=None,
            body_sha256=hashlib.sha256(body).hexdigest(),
            body_len=len(body),
            truncated=False,
            tier=tier,
            fetcher_id=fetcher_id,
            robots="allowed",
            retention="durable",
        )
    )
    await store.put(StoredSnapshot(snapshot, body))
    page = extract_document(snapshot, body)
    await store.put_extraction(page)
    return snapshot, page


def anchor(page: ExtractedPage, quote: str) -> PassageAnchor:
    (found,) = find_in_page(page, quote)[:1]
    return found


def draft(*evidence: PassageAnchor, entity: str = "acme-widget", **kwargs) -> ClaimDraft:
    return ClaimDraft(entity, "auth.sso", "Supports SAML SSO", evidence, **kwargs)


def bind(page: ExtractedPage, entity: str = "acme-widget") -> EntityBinding:
    return EntityBinding(entity, (anchor(page, "Acme Widget 3 product page"),))


async def check(store, claim, binding, admitted, **kwargs):
    return await check_claim(
        store, claim, binding, admitted_snapshot_ids=frozenset(admitted), now=NOW, **kwargs
    )


async def test_exact_stored_anchor_verifies(store):
    snap, page = await put_source(store)
    result = await check(
        store,
        draft(anchor(page, "supports SAML single sign-on")),
        bind(page),
        {snap.snapshot_id},
        max_age=timedelta(days=1),
    )
    assert result.verified
    assert result.status == "supported"
    assert result.issues == ()
    assert result.entailment == "not_checked"


async def test_opposing_evidence_stays_visible_and_requires_both_bound_sources(store):
    support, support_page = await put_source(store)
    opposite, opposite_page = await put_source(
        store, BODY.replace(b"supports", b"does not support"), url="https://acme.example/release-notes",
    )
    entity = EntityBinding("acme-widget", bind(support_page).anchors + bind(opposite_page).anchors)
    affirmative = anchor(support_page, "supports SAML single sign-on")
    contradiction = ClaimEvidence(anchor(opposite_page, "does not support SAML single sign-on"), "contradicts")
    adjudicated = draft(affirmative, contradiction)
    scoped = {support.snapshot_id, opposite.snapshot_id}
    result = await check(store, adjudicated, entity, scoped)
    assert result.status == "contested" and not result.issues
    assert not result.verified and result.entailment == "not_checked"

    foreign = await check(store, adjudicated, entity, {support.snapshot_id})
    assert foreign.status == "unverified"
    assert IssueCode.SOURCE_NOT_ADMITTED in foreign.codes

    forged = replace(contradiction, anchor=replace(contradiction.anchor, exact="invented quote"))
    bad_draft = replace(adjudicated, evidence=(affirmative, forged))
    bad = await check(store, bad_draft, entity, scoped)
    assert bad.status == "unverified" and IssueCode.ANCHOR_MISMATCH in bad.codes


@pytest.mark.parametrize(
    "status,stances,reason",
    [
        ("supported", ("context",), IssueCode.NO_SUPPORTING_EVIDENCE),
        ("contested", ("supports", "context"), IssueCode.NO_CONTRADICTING_EVIDENCE),
        ("contested", ("contradicts",), IssueCode.NO_SUPPORTING_EVIDENCE),
        ("contested", ("supports", "contradicts"), IssueCode.CONFLICTING_STANCE),
    ],
)
async def test_a_conflict_requires_distinct_quotes_on_both_sides(store, status, stances, reason):
    source, page = await put_source(store)
    quote = anchor(page, "supports SAML single sign-on")
    claim = draft(*(ClaimEvidence(quote, stance) for stance in stances), status=status)
    result = await check(store, claim, bind(page), {source.snapshot_id})
    assert result.status == "unverified" and result.codes == {reason}


async def test_forged_anchor_is_rejected(store):
    snap, page = await put_source(store)
    good = anchor(page, "supports SAML single sign-on")
    forged = replace(good, exact="supports OIDC single sign-on")
    shifted = replace(good, byte_spans=((0, len(good.exact.encode())),))
    for bad in (forged, shifted):
        result = await check(store, draft(bad), bind(page), {snap.snapshot_id})
        assert not result.verified
        assert result.status == "unverified"
        assert result.codes == {IssueCode.ANCHOR_MISMATCH}


async def test_tampered_stored_bytes_never_verify(store):
    snap, page = await put_source(store)
    claim = draft(anchor(page, "supports SAML single sign-on"))
    tampered = BODY.replace(b"SAML", b"OIDC")
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE research_body SET body=?", (tampered,))
    result = await check(store, claim, bind(page), {snap.snapshot_id})
    assert result.status == "unverified"
    assert IssueCode.INTEGRITY in result.codes
    assert not result.verified


async def test_extraction_from_unknown_extractor_is_typed(store):
    snap, page = await put_source(store)
    ex = replace(page.extraction, extractor="third.party")
    ex = replace(
        ex,
        extraction_id=extraction_id_for(
            snapshot_id=ex.snapshot_id,
            extractor=ex.extractor,
            extractor_version=ex.extractor_version,
            text_sha256=ex.text_sha256,
            text_len=ex.text_len,
            byte_mapping=ex.byte_mapping,
        ),
    )
    other = ExtractedPage(ex, page.text, page.limitations)
    await store.put_extraction(other)
    result = await check(
        store, draft(anchor(other, "supports SAML")), bind(page), {snap.snapshot_id}
    )
    assert result.codes == {IssueCode.UNSUPPORTED_CONTENT}
    assert result.status == "unverified"


async def test_source_must_be_admitted_for_this_job(store):
    _snap, page = await put_source(store)
    result = await check(store, draft(anchor(page, "supports SAML")), bind(page), set())
    assert result.codes == {IssueCode.SOURCE_NOT_ADMITTED}
    assert {issue.subject for issue in result.issues} == {"binding", "evidence"}


async def test_wrong_entity_binding_is_rejected(store):
    snap, page = await put_source(store)
    result = await check(
        store, draft(anchor(page, "supports SAML")), bind(page, "beta-gadget"), {snap.snapshot_id}
    )
    assert result.codes == {IssueCode.ENTITY_MISMATCH}
    assert not result.verified


async def test_entity_binding_quote_must_name_the_entity(store):
    snap, page = await put_source(store)
    evidence = anchor(page, "supports SAML")
    wrong = EntityBinding("acme-widget", (evidence,))
    result = await check(store, draft(evidence), wrong, {snap.snapshot_id})
    assert result.codes == {IssueCode.ENTITY_NAME_NOT_CITED, IssueCode.ENTITY_UNBOUND}
    alias = EntityBinding("aw3", bind(page).anchors, aliases=("Acme Widget 3",))
    result = await check(store, draft(evidence, entity="aw3"), alias, {snap.snapshot_id})
    assert result.verified


async def test_evidence_must_share_a_bound_source(store):
    snap, page = await put_source(store)
    other_snap, other = await put_source(
        store, b"Some forum post: Acme Widget 3 supports SAML.\n", url="https://forum.example/t/1"
    )
    admitted = {snap.snapshot_id, other_snap.snapshot_id}
    result = await check(store, draft(anchor(other, "supports SAML")), bind(page), admitted)
    assert result.codes == {IssueCode.ENTITY_UNBOUND}
    unbound = await check(store, draft(anchor(page, "supports SAML")), None, admitted)
    assert unbound.codes == {IssueCode.ENTITY_UNBOUND}


async def test_stale_source_is_flagged(store):
    snap, page = await put_source(store, fetched_at=NOW - timedelta(days=3))
    claim = draft(anchor(page, "supports SAML"))
    stale = await check(store, claim, bind(page), {snap.snapshot_id}, max_age=timedelta(days=1))
    assert stale.codes == {IssueCode.STALE_SOURCE}
    assert stale.status == "unverified"
    fresh = await check(store, claim, bind(page), {snap.snapshot_id}, max_age=timedelta(days=7))
    assert fresh.verified
    with pytest.raises(ValueError):
        await check_claim(
            store, claim, bind(page), admitted_snapshot_ids=frozenset(), max_age=timedelta(1)
        )


async def test_model_reported_source_is_never_admissible(store):
    snap, page = await put_source(store, tier="T3_model_reported", fetcher_id="model_native")
    result = await check(
        store,
        draft(anchor(page, "supports SAML")),
        bind(page),
        {snap.snapshot_id},
        provider_mediated_fetchers=frozenset({"model_native"}),
    )
    assert result.codes == {IssueCode.MODEL_REPORTED}
    assert not result.verified


async def test_provider_mediated_requires_explicit_admission(store):
    snap, page = await put_source(store, tier="T2_provider_mediated", fetcher_id="scraper")
    claim, binding = draft(anchor(page, "supports SAML")), bind(page)
    denied = await check(store, claim, binding, {snap.snapshot_id})
    assert denied.codes == {IssueCode.TIER_NOT_ADMITTED}
    allowed = await check(
        store, claim, binding, {snap.snapshot_id}, provider_mediated_fetchers={"scraper"}
    )
    assert allowed.verified
    t1_snap, t1_page = await put_source(store, b"Acme Widget 3 product page.\n", fetcher_id="x")
    t1 = await check(store, draft(anchor(t1_page, "Acme")), bind(t1_page), {t1_snap.snapshot_id})
    assert t1.codes == {IssueCode.TIER_NOT_ADMITTED}


async def test_quote_limit(store):
    snap, page = await put_source(store)
    claim = draft(anchor(page, "Acme Widget 3 supports SAML single sign-on."))
    result = await check(store, claim, bind(page), {snap.snapshot_id}, max_quote_chars=20)
    assert result.codes == {IssueCode.QUOTE_TOO_LONG}


async def test_not_observed_and_unverified_are_preserved(store):
    snap, _page = await put_source(store)
    absent = draft(status="not_observed", examined_source_ids=(snap.snapshot_id,))
    result = await check(store, absent, None, {snap.snapshot_id})
    assert (result.status, result.issues) == ("not_observed", ())
    assert result.examined_source_ids == (snap.snapshot_id,)
    assert not result.verified

    unscoped = await check(store, draft(status="not_observed"), None, {snap.snapshot_id})
    assert unscoped.status == "unverified"
    assert unscoped.codes == {IssueCode.NO_EXAMINED_SOURCES}

    outside = await check(store, absent, None, set())
    assert outside.codes == {IssueCode.SOURCE_NOT_ADMITTED}
    assert outside.status == "unverified"

    explicit = await check(store, draft(status="unverified"), None, set())
    assert (explicit.status, explicit.issues) == ("unverified", ())

    empty = await check(store, draft(), None, set())
    assert empty.codes == {IssueCode.NO_EVIDENCE}


def test_drafts_are_frozen_and_typed():
    with pytest.raises(ValueError):
        ClaimDraft("e", "f", "s", (), status="unknown")
    with pytest.raises(TypeError):
        ClaimDraft("e", "f", "s", ("not an anchor",))
    with pytest.raises(ValueError):
        EntityBinding("e", ())
