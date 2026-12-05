"""Deterministic text extraction and exact citation anchors over stored snapshots.

This module reads public-source bytes that were already stored by the fetch
broker. It performs no network access, runs no external programs and never
resolves HTML subresources or XML entities.

Text model (spec §8):

* Extracted text is NFC-normalized with LF newlines. Offsets are Unicode code
  points into that text.
* ``byte_mapping == "utf8_identity"`` means the extracted text, encoded as
  UTF-8, is byte-for-byte equal to the stored body (or, for a truncated body,
  to the body minus a dropped incomplete trailing UTF-8 sequence). Only then
  do anchors carry a byte span. Identity is proved by an encode round-trip,
  never assumed.
* Everything else (HTML, replacement decoding, BOM removal, CRLF or NFC
  rewriting) reports ``"unavailable"`` and anchors carry no byte spans.

Verification is exact only: :func:`verify_anchor` does not relocate quotes.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser

from llmcore.research.errors import ResearchIntegrityError, UnsupportedContentError
from llmcore.research.types import Extraction, PassageAnchor, Snapshot

TEXT_EXTRACTOR = "llmcore.research.text"
HTML_EXTRACTOR = "llmcore.research.html"
# NFC output depends on the Unicode database, so its version is part of the
# extractor identity. A different database yields a different extraction.
EXTRACTOR_VERSION = f"1+ucd{unicodedata.unidata_version}"

MAX_BODY_BYTES = 25 * 2**20
MAX_CONTEXT_CHARS = 1024
MAX_FIND_RESULTS = 100

_TEXT_TYPES = frozenset(
    {
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "application/json",
        "application/xml",
        "text/xml",
    }
)
_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})

# Bounded allowlist of charset labels -> Python codec. Anything else is refused.
_CHARSETS = {
    "utf-8": "utf-8",
    "utf8": "utf-8",
    "us-ascii": "ascii",
    "ascii": "ascii",
    "iso-8859-1": "latin-1",
    "latin1": "latin-1",
    "latin-1": "latin-1",
    "windows-1252": "cp1252",
    "cp1252": "cp1252",
}

_SKIP_TAGS = frozenset({"script", "style", "noscript", "template"})
_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "caption",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "summary",
        "table",
        "td",
        "th",
        "title",
        "tr",
        "ul",
    }
)

_WHITESPACE = re.compile(r"\s+")

_EXTRACTORS = frozenset({(TEXT_EXTRACTOR, EXTRACTOR_VERSION), (HTML_EXTRACTOR, EXTRACTOR_VERSION)})
_BYTE_MAPPINGS = frozenset({"utf8_identity", "unavailable"})


@dataclass(frozen=True)
class ExtractedPage:
    """An extraction record together with its full extracted text.

    ``limitations`` is advisory and deterministic from the snapshot and body.
    It is not part of the extraction identity. Possible values:
    ``source_truncated``, ``incomplete_utf8_tail_dropped``, ``bom_removed``,
    ``decode_replacement``, ``newlines_normalized``, ``unicode_normalized``
    and ``markup_extracted``.
    """

    extraction: Extraction
    text: str
    limitations: tuple[str, ...] = ()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extraction_id_for(
    *,
    snapshot_id: str,
    extractor: str,
    extractor_version: str,
    text_sha256: str,
    text_len: int,
    byte_mapping: str,
) -> str:
    """Return the canonical extraction ID.

    The ID is the SHA-256 of sorted, compact, ASCII-only JSON over the
    snapshot ID, extractor identity and version, text hash and length, and
    byte-mapping basis, tagged with a record kind.
    """
    canonical = json.dumps(
        {
            "byte_mapping": byte_mapping,
            "extractor": extractor,
            "extractor_version": extractor_version,
            "kind": "llmcore.research.extraction/1",
            "snapshot_id": snapshot_id,
            "text_len": text_len,
            "text_sha256": text_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return _sha256(canonical.encode("ascii"))


def _check_body(snapshot: Snapshot, body: bytes) -> bytes:
    if not isinstance(snapshot, Snapshot):
        raise TypeError("snapshot must be a Snapshot")
    if isinstance(body, (bytearray, memoryview)):
        body = bytes(body)
    if not isinstance(body, bytes):
        raise TypeError("body must be bytes")
    if len(body) != snapshot.body_len or _sha256(body) != snapshot.body_sha256:
        raise ResearchIntegrityError("stored body does not match the snapshot hash")
    if len(body) > MAX_BODY_BYTES:
        raise UnsupportedContentError("stored body exceeds the extraction size limit")
    return body


def _content_kind(content_type: str) -> str:
    if content_type in _HTML_TYPES:
        return "html"
    if content_type in _TEXT_TYPES:
        return "text"
    raise UnsupportedContentError("content type is not supported for extraction")


def _codec_for(declared_charset: str | None) -> str:
    if declared_charset is None:
        return "utf-8"
    codec = _CHARSETS.get(declared_charset.strip().strip("\"'").lower())
    if codec is None:
        raise UnsupportedContentError("declared charset is not in the supported allowlist")
    return codec


def _decode(body: bytes, codec: str, truncated: bool) -> tuple[str, int | None, list[str]]:
    """Decode bytes and report whether the text is a UTF-8 identity of them.

    Returns ``(text, identity_len, limitations)``. ``identity_len`` is the
    number of leading body bytes equal to ``text.encode("utf-8")``, or
    ``None`` when no such identity holds (BOM removed or bytes rewritten).
    """
    limits: list[str] = []
    data = body
    bom = False
    if codec == "utf-8":
        if data.startswith(codecs.BOM_UTF8):
            data, bom = data[len(codecs.BOM_UTF8) :], True
            limits.append("bom_removed")
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        text = decoder.decode(data, final=False)
        pending = decoder.getstate()[0]
        if pending and truncated:
            # The cut fell inside a character: drop the partial sequence.
            data = data[: len(data) - len(pending)]
            limits.append("incomplete_utf8_tail_dropped")
        else:
            text += decoder.decode(b"", final=True)
    else:
        text = data.decode(codec, "replace")
    if not _strict_ok(data, codec):
        limits.append("decode_replacement")
    exact = not bom and text.encode("utf-8") == data
    return text, (len(data) if exact else None), limits


def _strict_ok(data: bytes, codec: str) -> bool:
    try:
        data.decode(codec, "strict")
    except UnicodeDecodeError:
        return False
    return True


def _normalize(text: str) -> tuple[str, list[str]]:
    limits: list[str] = []
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    if out != text:
        limits.append("newlines_normalized")
    nfc = unicodedata.normalize("NFC", out)
    if nfc != out:
        limits.append("unicode_normalized")
    return nfc, limits


def _is_hidden(attrs: list[tuple[str, str | None]]) -> bool:
    for name, value in attrs:
        if name == "hidden":
            return True
        if name == "style" and value:
            style = "".join(value.lower().split())
            if "display:none" in style or "visibility:hidden" in style:
                return True
    return False


class _HtmlText(HTMLParser):
    """Collect visible text nodes. Never loads or resolves anything.

    Content inside script/style/noscript/template, elements with the
    ``hidden`` attribute or an inline ``display:none``/``visibility:hidden``
    style, and comments is omitted. Suppression is tracked with one tag name
    and a same-name nesting counter, so memory stays bounded. An unclosed
    suppressing element suppresses the rest of the document (fails closed).
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._suppressor: str | None = None
        self._nesting = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._suppressor is not None:
            if tag == self._suppressor:
                self._nesting += 1
            return
        if tag not in _VOID_TAGS and (tag in _SKIP_TAGS or _is_hidden(attrs)):
            self._suppressor, self._nesting = tag, 1
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._suppressor is None and tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._suppressor is not None:
            if tag == self._suppressor:
                self._nesting -= 1
                if self._nesting == 0:
                    self._suppressor = None
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._suppressor is None:
            # Source whitespace (including newlines) is inline; only block
            # boundaries produce line breaks.
            self.parts.append(_WHITESPACE.sub(" ", data))


def _html_to_text(markup: str) -> str:
    """Visible text with whitespace collapsed per line (``<pre>`` is not preserved)."""
    parser = _HtmlText()
    parser.feed(markup)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).split("\n"))
    return unicodedata.normalize("NFC", "\n".join(line for line in lines if line))


def extract_document(snapshot: Snapshot, body: bytes) -> ExtractedPage:
    """Extract normalized text from a stored snapshot body.

    The body must match ``snapshot.body_sha256`` and ``body_len``; otherwise
    :class:`ResearchIntegrityError` is raised. Unsupported content types,
    charsets outside the allowlist and bodies over :data:`MAX_BODY_BYTES`
    raise :class:`UnsupportedContentError`.

    Text, Markdown, JSON and XML are kept verbatim as text (no parsing).
    HTML is reduced to visible text nodes with the stdlib parser. Missing
    charsets default to UTF-8; HTML ``<meta>`` charsets are not sniffed.
    The result is deterministic for a given snapshot, body and extractor
    version.
    """
    body = _check_body(snapshot, body)
    kind = _content_kind(snapshot.content_type)
    codec = _codec_for(snapshot.declared_charset)
    decoded, identity_len, limits = _decode(body, codec, snapshot.truncated)
    if kind == "html":
        text = _html_to_text(decoded)
        extractor, identity = HTML_EXTRACTOR, False
        limits.append("markup_extracted")
    else:
        text, norm_limits = _normalize(decoded)
        limits.extend(norm_limits)
        extractor = TEXT_EXTRACTOR
        identity = identity_len is not None and text == decoded
    if snapshot.truncated:
        limits.insert(0, "source_truncated")
    mapping = "utf8_identity" if identity else "unavailable"
    encoded = text.encode("utf-8")
    if identity and encoded != body[:identity_len]:
        raise ResearchIntegrityError("extracted text failed its byte identity check")
    text_sha256 = _sha256(encoded)
    extraction = Extraction(
        extraction_id=extraction_id_for(
            snapshot_id=snapshot.snapshot_id,
            extractor=extractor,
            extractor_version=EXTRACTOR_VERSION,
            text_sha256=text_sha256,
            text_len=len(text),
            byte_mapping=mapping,
        ),
        snapshot_id=snapshot.snapshot_id,
        extractor=extractor,
        extractor_version=EXTRACTOR_VERSION,
        text_sha256=text_sha256,
        text_len=len(text),
        byte_mapping=mapping,
    )
    return ExtractedPage(extraction=extraction, text=text, limitations=tuple(limits))


def verify_extraction(page: ExtractedPage) -> None:
    """Raise unless the page text and extraction record agree with each other."""
    if not isinstance(page, ExtractedPage) or not isinstance(page.extraction, Extraction):
        raise TypeError("page must be an ExtractedPage")
    if not isinstance(page.text, str):
        raise ResearchIntegrityError("extraction text is not a string")
    ex = page.extraction
    try:
        encoded = page.text.encode("utf-8")
    except UnicodeEncodeError:
        raise ResearchIntegrityError("extraction text is not valid Unicode") from None
    if (
        ex.byte_mapping not in _BYTE_MAPPINGS
        or ex.text_len != len(page.text)
        or ex.text_sha256 != _sha256(encoded)
        or ex.extraction_id
        != extraction_id_for(
            snapshot_id=ex.snapshot_id,
            extractor=ex.extractor,
            extractor_version=ex.extractor_version,
            text_sha256=ex.text_sha256,
            text_len=ex.text_len,
            byte_mapping=ex.byte_mapping,
        )
    ):
        raise ResearchIntegrityError("extraction record does not match its text")


def _byte_spans(page: ExtractedPage, start: int, end: int) -> tuple[tuple[int, int], ...]:
    if page.extraction.byte_mapping != "utf8_identity":
        return ()
    b0 = len(page.text[:start].encode("utf-8"))
    return ((b0, b0 + len(page.text[start:end].encode("utf-8"))),)


def _build_anchor(page: ExtractedPage, start: int, end: int, context_chars: int) -> PassageAnchor:
    text = page.text
    exact = text[start:end]
    return PassageAnchor(
        snapshot_id=page.extraction.snapshot_id,
        extraction_id=page.extraction.extraction_id,
        text_start=start,
        text_end=end,
        byte_spans=_byte_spans(page, start, end),
        exact=exact,
        prefix=text[max(0, start - context_chars) : start],
        suffix=text[end : end + context_chars],
        quote_sha256=_sha256(exact.encode("utf-8")),
    )


def _check_context(context_chars: int) -> None:
    if type(context_chars) is not int or not 0 <= context_chars <= MAX_CONTEXT_CHARS:
        raise ValueError(f"context_chars must be an int in [0, {MAX_CONTEXT_CHARS}]")


def make_anchor(
    page: ExtractedPage, start: int, end: int, *, context_chars: int = 32
) -> PassageAnchor:
    """Build an exact anchor for ``page.text[start:end]``.

    Offsets are code points with ``0 <= start < end <= len(page.text)``.
    ``prefix`` and ``suffix`` hold up to ``context_chars`` code points of
    surrounding text. ``byte_spans`` holds one raw-body range when the page
    has ``utf8_identity`` mapping and is empty otherwise.

    Raises ``ValueError`` for bad offsets and :class:`ResearchIntegrityError`
    if the page text does not match its extraction record.
    """
    verify_extraction(page)
    _check_context(context_chars)
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(page.text):
        raise ValueError("anchor offsets must satisfy 0 <= start < end <= len(text)")
    return _build_anchor(page, start, end, context_chars)


def find_in_page(
    page: ExtractedPage,
    quote: str,
    *,
    context_chars: int = 32,
    limit: int = MAX_FIND_RESULTS,
) -> list[PassageAnchor]:
    """Return anchors for every occurrence of ``quote`` in the page text.

    The quote is normalized like the text (LF newlines, NFC) before matching.
    Matching is exact and case-sensitive; overlapping occurrences are
    included in text order, up to ``limit`` results. An empty quote raises
    ``ValueError``; no match returns an empty list.
    """
    verify_extraction(page)
    _check_context(context_chars)
    if not isinstance(quote, str):
        raise TypeError("quote must be a string")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive int")
    needle, _ = _normalize(quote)
    if not needle:
        raise ValueError("quote must not be empty")
    anchors: list[PassageAnchor] = []
    pos = page.text.find(needle)
    while pos != -1 and len(anchors) < limit:
        anchors.append(_build_anchor(page, pos, pos + len(needle), context_chars))
        pos = page.text.find(needle, pos + 1)
    return anchors


def verify_anchor(
    snapshot: Snapshot, body: bytes, page: ExtractedPage, anchor: PassageAnchor
) -> bool:
    """Verify an anchor exactly against stored bytes and a stored extraction.

    Integrity failures raise :class:`ResearchIntegrityError`:

    * ``body`` does not match the snapshot hash or length;
    * the page text does not match its extraction record or ID;
    * re-extracting the body does not reproduce the stored extraction.

    An extraction made by another extractor or version cannot be reproduced
    here and raises :class:`UnsupportedContentError`.

    Returns ``True`` only when the anchor names this snapshot and extraction,
    its offsets select ``exact``, ``prefix`` and ``suffix`` adjoin it,
    ``quote_sha256`` hashes it, and ``byte_spans`` equal the spans derived
    from the mapping (empty unless ``utf8_identity``, where the body bytes
    must decode to the quote). Any other anchor returns ``False``. Quotes
    are never relocated.
    """
    (verified,) = verify_anchors(snapshot, body, page, (anchor,))
    return verified


def verify_anchors(
    snapshot: Snapshot,
    body: bytes,
    page: ExtractedPage,
    anchors: Sequence[PassageAnchor],
) -> tuple[bool, ...]:
    """Check several anchors against one verified snapshot and extraction."""
    body = _check_body(snapshot, body)
    verify_extraction(page)
    ex = page.extraction
    if (ex.extractor, ex.extractor_version) not in _EXTRACTORS:
        raise UnsupportedContentError(
            "extraction was made by an extractor this verifier cannot reproduce"
        )
    fresh = extract_document(snapshot, body)
    if fresh.extraction != ex or fresh.text != page.text:
        raise ResearchIntegrityError("stored extraction does not match its snapshot body")
    return tuple(_anchor_matches(page, body, anchor) for anchor in anchors)


def _anchor_matches(page: ExtractedPage, body: bytes, anchor: PassageAnchor) -> bool:
    if not isinstance(anchor, PassageAnchor):
        return False
    text = page.text
    start, end = anchor.text_start, anchor.text_end
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        return False
    fields = (
        anchor.snapshot_id,
        anchor.extraction_id,
        anchor.exact,
        anchor.prefix,
        anchor.suffix,
        anchor.quote_sha256,
    )
    if not all(isinstance(value, str) for value in fields):
        return False
    if (
        anchor.snapshot_id != page.extraction.snapshot_id
        or anchor.extraction_id != page.extraction.extraction_id
        or text[start:end] != anchor.exact
        or len(anchor.prefix) > start
        or text[start - len(anchor.prefix) : start] != anchor.prefix
        or text[end : end + len(anchor.suffix)] != anchor.suffix
    ):
        return False
    try:
        quote_bytes = anchor.exact.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if anchor.quote_sha256 != _sha256(quote_bytes):
        return False
    if anchor.byte_spans != _byte_spans(page, start, end):
        return False
    return all(body[b0:b1] == quote_bytes for b0, b1 in anchor.byte_spans)
