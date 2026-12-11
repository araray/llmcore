"""Tests for extraction, citation anchors and exact verification (spec §8, S2)."""

from __future__ import annotations

import hashlib
import random
import unicodedata
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from llmcore.research.errors import ResearchIntegrityError, UnsupportedContentError
from llmcore.research.evidence import (
    EXTRACTOR_VERSION,
    HTML_EXTRACTOR,
    TEXT_EXTRACTOR,
    ExtractedPage,
    extract_document,
    extraction_id_for,
    find_in_page,
    make_anchor,
    verify_anchor,
)
from llmcore.research.types import Snapshot

CAFE_NFC = "caf" + chr(0xE9)
CAFE_NFD = "cafe" + chr(0x301)
REPLACEMENT = chr(0xFFFD)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_snapshot(
    body: bytes,
    *,
    content_type: str = "text/plain",
    charset: str | None = "utf-8",
    truncated: bool = False,
) -> Snapshot:
    body_sha = _sha(body)
    return Snapshot(
        snapshot_id="snap-" + body_sha[:16],
        requested_url="https://example.test/doc",
        final_url="https://example.test/doc",
        redirect_chain=(),
        status=200,
        fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        content_type=content_type,
        declared_charset=charset,
        etag=None,
        last_modified=None,
        body_sha256=body_sha,
        body_len=len(body),
        truncated=truncated,
        tier="T1_host_bytes",
        fetcher_id="test",
        robots="allowed",
        retention="durable",
    )


def extract(body: bytes, **kwargs) -> tuple[Snapshot, ExtractedPage]:
    snapshot = make_snapshot(body, **kwargs)
    return snapshot, extract_document(snapshot, body)


def reforge(page: ExtractedPage, text: str) -> ExtractedPage:
    """Forge a page whose text, hash, length and ID are all self-consistent."""
    ex = page.extraction
    text_sha = _sha(text.encode("utf-8"))
    forged = replace(
        ex,
        text_sha256=text_sha,
        text_len=len(text),
        extraction_id=extraction_id_for(
            snapshot_id=ex.snapshot_id,
            extractor=ex.extractor,
            extractor_version=ex.extractor_version,
            text_sha256=text_sha,
            text_len=len(text),
            byte_mapping=ex.byte_mapping,
        ),
    )
    return ExtractedPage(extraction=forged, text=text)


# --- plain text, Markdown, JSON, XML: byte identity -------------------------


@pytest.mark.parametrize(
    "content_type",
    [
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "application/json",
        "application/xml",
        "text/xml",
    ],
)
def test_text_types_have_utf8_identity(content_type):
    body = b'# Title\n\n{"a": "<b>&amp;</b>"}\nline two\n'
    snapshot, page = extract(body, content_type=content_type)
    assert page.text == body.decode("utf-8")
    assert page.extraction.byte_mapping == "utf8_identity"
    assert page.extraction.extractor == TEXT_EXTRACTOR
    assert page.extraction.extractor_version == EXTRACTOR_VERSION
    assert page.limitations == ()
    anchor = find_in_page(page, "&amp;")[0]
    ((b0, b1),) = anchor.byte_spans
    assert body[b0:b1] == b"&amp;"
    assert verify_anchor(snapshot, body, page, anchor)


def test_unicode_offsets_are_code_points_and_bytes_reproduce_quote():
    text = "naïve café → 日本語 😀 end"
    text = unicodedata.normalize("NFC", text)
    body = text.encode("utf-8")
    snapshot, page = extract(body)
    start = text.index("日本語")
    assert start == 13
    anchor = make_anchor(page, start, start + 3, context_chars=4)
    assert (anchor.text_start, anchor.text_end) == (start, start + 3)
    assert anchor.exact == "日本語"
    assert anchor.prefix == CAFE_NFC[-1] + " → "
    assert anchor.suffix == " 😀 e"
    ((b0, b1),) = anchor.byte_spans
    assert b0 == len(text[:start].encode("utf-8"))
    assert body[b0:b1].decode("utf-8") == "日本語"
    assert anchor.quote_sha256 == _sha("日本語".encode())
    assert verify_anchor(snapshot, body, page, anchor)


def test_ascii_bytes_under_legacy_charset_prove_identity():
    body = b"plain ascii under latin-1"
    _snapshot, page = extract(body, charset="ISO-8859-1")
    assert page.extraction.byte_mapping == "utf8_identity"


# --- normalized text: no byte spans ------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected", "limitation"),
    [
        ((CAFE_NFD + " x").encode(), CAFE_NFC + " x", "unicode_normalized"),
        (b"one\r\ntwo\rthree", "one\ntwo\nthree", "newlines_normalized"),
        (b"\xef\xbb\xbfbom text", "bom text", "bom_removed"),
        (b"bad \xff byte", "bad " + REPLACEMENT + " byte", "decode_replacement"),
        (b"caf\xe9", CAFE_NFC, None),  # latin-1: not a UTF-8 identity
    ],
)
def test_normalized_or_rewritten_text_has_no_byte_mapping(body, expected, limitation):
    charset = "latin-1" if body == b"caf\xe9" else "utf-8"
    snapshot, page = extract(body, charset=charset)
    assert page.text == expected
    assert unicodedata.is_normalized("NFC", page.text)
    assert page.extraction.byte_mapping == "unavailable"
    if limitation:
        assert limitation in page.limitations
    anchor = make_anchor(page, 0, len(page.text))
    assert anchor.byte_spans == ()
    assert verify_anchor(snapshot, body, page, anchor)


def test_find_normalizes_quote_to_nfc():
    body = ("un " + CAFE_NFC + " noir").encode()
    snapshot, page = extract(body)
    anchors = find_in_page(page, CAFE_NFD)
    assert [a.exact for a in anchors] == [CAFE_NFC]
    assert verify_anchor(snapshot, body, page, anchors[0])


# --- truncation ----------------------------------------------------------------


def test_truncated_body_drops_incomplete_trailing_character():
    body = "price 10€".encode()[:-1]  # cut inside the 3-byte euro sign
    snapshot, page = extract(body, truncated=True)
    assert page.text == "price 10"
    assert page.limitations == ("source_truncated", "incomplete_utf8_tail_dropped")
    assert page.extraction.byte_mapping == "utf8_identity"
    anchor = find_in_page(page, "10")[0]
    ((b0, b1),) = anchor.byte_spans
    assert body[b0:b1] == b"10"
    assert verify_anchor(snapshot, body, page, anchor)
    # Deterministic: a second extraction is identical.
    assert extract_document(snapshot, body) == page


def test_untruncated_incomplete_character_is_a_replacement():
    body = "price 10€".encode()[:-1]
    _, page = extract(body, truncated=False)
    assert page.text == "price 10" + REPLACEMENT
    assert page.extraction.byte_mapping == "unavailable"
    assert "decode_replacement" in page.limitations


def test_truncated_complete_body_keeps_identity_and_flags_limitation():
    _, page = extract(b"whole", truncated=True)
    assert page.text == "whole"
    assert page.limitations == ("source_truncated",)
    assert page.extraction.byte_mapping == "utf8_identity"


# --- HTML ------------------------------------------------------------------------


HTML = b"""<!doctype html><html><head><title>T &amp; C</title>
<style>body{color:red}</style><script>alert("x")</script>
<link rel="stylesheet" href="https://evil.test/a.css"></head>
<body><!-- secret comment --><p>Visible  &lt;one&gt;
text</p><noscript>no script</noscript><template><p>tmpl</p></template>
<div hidden>hidden <div>nested</div> still hidden</div>
<span style="display: none">styled away</span>
<p class="sr-only">class hidden</p><img src="https://evil.test/i.png" alt="alt">
<ul><li>item one</li><li>item&nbsp;two</li></ul></body></html>"""


def test_html_extracts_visible_text_only():
    snapshot, page = extract(HTML, content_type="text/html")
    assert page.extraction.extractor == HTML_EXTRACTOR
    assert page.extraction.byte_mapping == "utf8_segments"
    assert "markup_extracted" in page.limitations
    assert page.text.split("\n") == [
        "T & C",
        "Visible <one> text",
        # Limitation: CSS-class hiding cannot be detected without CSS.
        "class hidden",
        "item one",
        "item two",
    ]
    for gone in (
        "alert",
        "color:red",
        "secret",
        "no script",
        "tmpl",
        "still hidden",
        "nested",
        "styled away",
        "evil.test",
        "alt",
    ):
        assert gone not in page.text
    anchor = find_in_page(page, "<one>")[0]
    assert anchor.byte_spans == ()
    assert verify_anchor(snapshot, HTML, page, anchor)


def test_html_unclosed_suppressor_fails_closed():
    _, page = extract(b"<p>keep</p><script>never closed <p>lost", content_type="text/html")
    assert page.text == "keep"


def test_literal_html_quote_maps_across_inline_markup_and_multibyte_text():
    body = (
        "<p>left café <em>zero</em> copy</p><p>Two  spaces &amp; e&#x301;.</p>"
        "<script>café zero copy</script><p>café zero copy</p>"
    ).encode()
    snapshot, page = extract(body, content_type="text/html")
    first, second = find_in_page(page, "café zero copy")
    assert page.text == "left café zero copy\nTwo spaces & é.\ncafé zero copy"
    assert len(first.byte_spans) == 3 and len(second.byte_spans) == 1
    for anchor in (first, second):
        assert b"".join(body[start:end] for start, end in anchor.byte_spans) == anchor.exact.encode()
        assert verify_anchor(snapshot, body, page, anchor)
    assert not verify_anchor(snapshot, body, page, replace(first, byte_spans=second.byte_spans))
    assert not find_in_page(page, "Two spaces")[0].byte_spans
    assert not find_in_page(page, "é.")[0].byte_spans


def test_html_anchor_with_forged_byte_spans_is_rejected():
    snapshot, page = extract(HTML, content_type="text/html")
    anchor = find_in_page(page, "Visible")[0]
    start = HTML.index(b"Visible") + 1
    forged = replace(anchor, byte_spans=((start, start + 7),))
    assert not verify_anchor(snapshot, HTML, page, forged)


def test_html_preserves_literal_ranges_around_rewritten_whitespace_and_entities():
    body = b"\xef\xbb\xbf<p>x  y</p>\n<p>left &amp; right</p>"
    snapshot, page = extract(body, content_type="text/html")
    for quote in ("x", "y", "left", "right"):
        [anchor] = find_in_page(page, quote)
        assert anchor.byte_spans and verify_anchor(snapshot, body, page, anchor)
        [(start, end)] = anchor.byte_spans
        assert body[start:end] == quote.encode()
    assert not find_in_page(page, "x y")[0].byte_spans
    assert not find_in_page(page, "&")[0].byte_spans


def test_legacy_html_citations_keep_their_extraction_and_no_byte_spans():
    body = b"<p>Legacy <strong>quote</strong></p>"
    snapshot, page = extract(body, content_type="text/html")
    legacy = replace(page.extraction, extractor_version=EXTRACTOR_VERSION, byte_mapping="unavailable")
    legacy = replace(legacy, extraction_id=extraction_id_for(
        snapshot_id=legacy.snapshot_id, extractor=legacy.extractor, extractor_version=legacy.extractor_version,
        text_sha256=legacy.text_sha256, text_len=legacy.text_len, byte_mapping=legacy.byte_mapping,
    ))
    archived = ExtractedPage(legacy, page.text, ("markup_extracted",))
    [anchor] = find_in_page(archived, "Legacy quote")
    assert anchor.byte_spans == ()
    assert anchor.extraction_id != page.extraction.extraction_id
    assert verify_anchor(snapshot, body, archived, anchor)


def test_html_rejects_a_self_consistent_map_shifted_to_identical_bytes():
    body = b"<script>visible</script><p>visible</p>"
    snapshot, page = extract(body, content_type="text/html")
    forged = replace(page, byte_segments=((0, 7, body.index(b"visible"), body.index(b"visible") + 7),))
    [anchor] = find_in_page(forged, "visible")
    with pytest.raises(ResearchIntegrityError, match="does not match its snapshot body"):
        verify_anchor(snapshot, body, forged, anchor)

# --- unsupported input -------------------------------------------------------------


def test_unsupported_content_type_and_charset():
    with pytest.raises(UnsupportedContentError):
        extract(b"%PDF-1.7", content_type="application/pdf")
    with pytest.raises(UnsupportedContentError):
        extract(b"text", charset="utf-7")
    with pytest.raises(UnsupportedContentError):
        extract(b"text", charset="x" * 1000)


# --- extraction identity -----------------------------------------------------------


def test_extraction_id_is_deterministic_and_covers_each_component():
    base = {
        "snapshot_id": "s",
        "extractor": TEXT_EXTRACTOR,
        "extractor_version": EXTRACTOR_VERSION,
        "text_sha256": _sha(b"x"),
        "text_len": 1,
        "byte_mapping": "utf8_identity",
    }
    first = extraction_id_for(**base)
    assert first == extraction_id_for(**base)
    assert len(first) == 64 and first == first.lower()
    changes = {
        "snapshot_id": "t",
        "extractor": HTML_EXTRACTOR,
        "extractor_version": "2",
        "text_sha256": _sha(b"y"),
        "text_len": 2,
        "byte_mapping": "unavailable",
    }
    for key, value in changes.items():
        assert extraction_id_for(**{**base, key: value}) != first


def test_same_body_different_snapshot_gives_different_extraction():
    body = b"same bytes"
    snap_a = make_snapshot(body)
    snap_b = replace(snap_a, snapshot_id="other")
    a, b = extract_document(snap_a, body), extract_document(snap_b, body)
    assert a.text == b.text
    assert a.extraction.extraction_id != b.extraction.extraction_id


# --- anchor construction --------------------------------------------------------------


def test_make_anchor_rejects_bad_offsets():
    _, page = extract(b"abc")
    for start, end in [(0, 0), (2, 1), (-1, 2), (0, 4), (True, 2)]:
        with pytest.raises(ValueError):
            make_anchor(page, start, end)
    with pytest.raises(ValueError):
        make_anchor(page, 0, 1, context_chars=-1)


def test_find_in_page_overlapping_missing_and_empty():
    _, page = extract(b"aaaa")
    assert [a.text_start for a in find_in_page(page, "aa")] == [0, 1, 2]
    assert len(find_in_page(page, "a", limit=2)) == 2
    assert find_in_page(page, "b") == []
    with pytest.raises(ValueError):
        find_in_page(page, "")


def test_anchor_helpers_refuse_inconsistent_page():
    _, page = extract(b"abc")
    broken = ExtractedPage(extraction=page.extraction, text="abd")
    with pytest.raises(ResearchIntegrityError):
        make_anchor(broken, 0, 1)
    with pytest.raises(ResearchIntegrityError):
        find_in_page(broken, "a")


# --- tampering ---------------------------------------------------------------------------


BODY = "Release 2.0 adds native search. Licensed MIT.".encode()


@pytest.fixture
def valid():
    snapshot, page = extract(BODY)
    anchor = find_in_page(page, "native search")[0]
    assert verify_anchor(snapshot, BODY, page, anchor)
    return snapshot, page, anchor


def test_mutated_body_raises(valid):
    snapshot, page, anchor = valid
    with pytest.raises(ResearchIntegrityError):
        verify_anchor(snapshot, BODY.replace(b"MIT", b"GPL"), page, anchor)
    with pytest.raises(ResearchIntegrityError):
        verify_anchor(snapshot, BODY + b" ", page, anchor)


def test_forged_snapshot_hash_cannot_attest_new_body(valid):
    snapshot, page, anchor = valid
    body = BODY.replace(b"native", b"hosted")
    forged_snapshot = replace(snapshot, body_sha256=_sha(body))
    # The stored extraction no longer reproduces from these bytes.
    with pytest.raises(ResearchIntegrityError):
        verify_anchor(forged_snapshot, body, page, anchor)


def test_self_consistent_forged_extraction_raises(valid):
    snapshot, page, anchor = valid
    forged = reforge(page, page.text.replace("native", "hosted"))
    forged_anchor = replace(
        anchor,
        extraction_id=forged.extraction.extraction_id,
        exact="hosted search",
        quote_sha256=_sha(b"hosted search"),
    )
    with pytest.raises(ResearchIntegrityError):
        verify_anchor(snapshot, BODY, forged, forged_anchor)


def test_page_with_mismatched_text_hash_raises(valid):
    snapshot, page, anchor = valid
    with pytest.raises(ResearchIntegrityError):
        verify_anchor(snapshot, BODY, ExtractedPage(page.extraction, page.text + "!"), anchor)


def test_unknown_extractor_version_is_unsupported(valid):
    snapshot, page, anchor = valid
    old = replace(page.extraction, extractor_version="0")
    old = replace(
        old,
        extraction_id=extraction_id_for(
            snapshot_id=old.snapshot_id,
            extractor=old.extractor,
            extractor_version="0",
            text_sha256=old.text_sha256,
            text_len=old.text_len,
            byte_mapping=old.byte_mapping,
        ),
    )
    with pytest.raises(UnsupportedContentError):
        verify_anchor(snapshot, BODY, ExtractedPage(old, page.text), anchor)


def test_forged_mapping_basis_raises(valid):
    snapshot, page, anchor = valid
    ex = page.extraction
    downgraded = replace(
        ex,
        byte_mapping="unavailable",
        extraction_id=extraction_id_for(
            snapshot_id=ex.snapshot_id,
            extractor=ex.extractor,
            extractor_version=ex.extractor_version,
            text_sha256=ex.text_sha256,
            text_len=ex.text_len,
            byte_mapping="unavailable",
        ),
    )
    with pytest.raises(ResearchIntegrityError):
        verify_anchor(
            snapshot, BODY, ExtractedPage(downgraded, page.text), replace(anchor, byte_spans=())
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda a: {"exact": "native searcH"},
        lambda a: {"text_start": a.text_start + 1},
        lambda a: {"text_start": a.text_start + 1, "text_end": a.text_end + 1},
        lambda a: {"text_end": 10_000},
        lambda a: {"text_start": True},
        lambda a: {"text_start": 1.0},
        lambda a: {"prefix": "X" + a.prefix[1:]},
        lambda a: {"prefix": "0" * 100},
        lambda a: {"suffix": a.suffix + "!"},
        lambda a: {"quote_sha256": a.quote_sha256.upper()},
        lambda a: {"quote_sha256": _sha(b"other")},
        lambda a: {"snapshot_id": "other"},
        lambda a: {"extraction_id": "0" * 64},
        lambda a: {"byte_spans": ()},
        lambda a: {"byte_spans": ((a.byte_spans[0][0] + 1, a.byte_spans[0][1] + 1),)},
        lambda a: {"byte_spans": (a.byte_spans[0], a.byte_spans[0])},
        lambda a: {"byte_spans": [list(a.byte_spans[0])]},
    ],
)
def test_tampered_anchor_does_not_validate(valid, change):
    snapshot, page, anchor = valid
    assert not verify_anchor(snapshot, BODY, page, replace(anchor, **change(anchor)))


def test_moved_quote_is_not_relocated(valid):
    snapshot, page, _anchor = valid
    # Valid text elsewhere, but the anchor claims different offsets: exact only.
    other = find_in_page(page, "Licensed")[0]
    assert not verify_anchor(snapshot, BODY, page, replace(other, text_start=0, text_end=8))


# --- property-style round trip (seeded, no extra dependency) ------------------------------


ALPHABET = "abc XYZ 019\n\t.,;-é日本😀\u00a0ß"
ALPHABET = unicodedata.normalize("NFC", ALPHABET) + CAFE_NFC[-1]


@pytest.mark.parametrize("seed", range(25))
def test_every_generated_anchor_validates_and_any_mutation_is_rejected(seed):
    rng = random.Random(seed)
    text = "".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 300)))
    body = text.encode("utf-8")
    content_type = rng.choice(["text/plain", "text/markdown"])
    snapshot, page = extract(body, content_type=content_type)
    assert page.text == text
    assert page.extraction.byte_mapping == "utf8_identity"
    for _ in range(10):
        start = rng.randrange(len(text))
        end = rng.randint(start + 1, len(text))
        anchor = make_anchor(page, start, end, context_chars=rng.randint(0, 40))
        assert verify_anchor(snapshot, body, page, anchor)
        ((b0, b1),) = anchor.byte_spans
        assert body[b0:b1].decode("utf-8") == text[start:end]
        for found in find_in_page(page, anchor.exact, limit=5):
            assert verify_anchor(snapshot, body, page, found)
    pos = rng.randrange(len(body))
    mutated = body[:pos] + bytes([body[pos] ^ 0x01]) + body[pos + 1 :]
    with pytest.raises(ResearchIntegrityError):
        verify_anchor(snapshot, mutated, page, anchor)
