"""A WebP file gets ``image/webp`` whatever the host's MIME table holds.

Before Python 3.13 the standard ``mimetypes`` table has no ``.webp``. A strict
lookup then answers only if ``/etc/mime.types`` lists it. CI's runners list
it; a machine that does not returned ``None``, and two Replicate tests failed
there on Python 3.11 and 3.12. The fixture reproduces such a host on any
Python version.
"""

from __future__ import annotations

import mimetypes

import pytest

from llmcore.media.models import MediaRef, _guess_mime
from llmcore.providers.higgsfield_provider import HiggsfieldProvider
from llmcore.providers.replicate_provider import ReplicateProvider


@pytest.fixture
def host_without_webp(monkeypatch):
    real = mimetypes.guess_type

    def guess_type(url, strict=True):
        if strict and str(url).lower().endswith(".webp"):
            return (None, None)
        return real(url, strict=strict)

    monkeypatch.setattr(mimetypes, "guess_type", guess_type)
    assert mimetypes.guess_type("x.webp") == (None, None)


@pytest.mark.usefixtures("host_without_webp")
class TestWebpIsKnown:
    def test_replicate_reads_it_from_the_url(self):
        assert ReplicateProvider._mime_for("https://cdn/out.webp?sig=1") == "image/webp"

    def test_replicate_reads_it_from_the_requested_format(self):
        assert ReplicateProvider._mime_for("https://cdn/abc123", "webp") == "image/webp"

    def test_higgsfield_reads_it_from_the_url(self):
        assert HiggsfieldProvider._mime_for("https://cdn/out.webp?sig=1") == "image/webp"

    def test_the_shared_helper(self):
        assert _guess_mime("picture.webp") == "image/webp"

    def test_a_media_ref_built_from_a_url(self):
        assert MediaRef.from_url("https://cdn/picture.webp").mime_type == "image/webp"


def test_formats_the_standard_table_knows_are_unchanged():
    for name in ("a.png", "a.jpg", "a.mp4", "a.mp3", "a.webm", "a.gif"):
        assert _guess_mime(name) == mimetypes.guess_type(name)[0], name


def test_an_unknown_extension_is_still_unknown():
    assert _guess_mime("https://cdn/abc123") is None
    assert ReplicateProvider._mime_for("https://cdn/abc123") is None
