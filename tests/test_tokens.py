from __future__ import annotations

import base64
import hashlib
import sys
from types import SimpleNamespace

import pytest

import llmcore.tokens as tokens
from llmcore._tiktoken_cache import cached_encoding
from llmcore.tokens import EstimateCounter, TiktokenCounter, count_tokens, get_counter


class FakeEncoding:
    def __init__(self, name: str, token_count: int = 3) -> None:
        self.name = name
        self.token_count = token_count

    def encode(self, text: str) -> list[str]:
        return [f"{self.name}:{i}" for i in range(self.token_count) if text]


class FakeTiktoken:
    def __init__(self) -> None:
        self.encoding_name_calls: list[str] = []
        self.get_encoding_calls: list[str] = []

    def encoding_name_for_model(self, model: str) -> str:
        self.encoding_name_calls.append(model)
        if model == "known-model":
            return "model"
        raise KeyError(model)

    def get_encoding(self, name: str) -> FakeEncoding:
        self.get_encoding_calls.append(name)
        return FakeEncoding(name, token_count=5 if name == "model" else 7)


@pytest.fixture(autouse=True)
def reset_warning_state() -> None:
    tokens._warned_keys.clear()


@pytest.fixture
def fake_tiktoken(monkeypatch):
    fake = FakeTiktoken()
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    monkeypatch.setattr(tokens, "cached_encoding", fake.get_encoding)
    return fake


class TestEstimateCounter:
    def test_counts_empty_as_zero(self) -> None:
        assert EstimateCounter().count("") == 0
        assert EstimateCounter().count(None) == 0

    def test_uses_ceiling_character_ratio(self) -> None:
        assert EstimateCounter().count("abcd") == 1
        assert EstimateCounter().count("abcde") == 2

    def test_rejects_invalid_ratio(self) -> None:
        with pytest.raises(ValueError, match="chars_per_token"):
            EstimateCounter(chars_per_token=0)


class TestCountTokens:
    def test_package_root_exports_count_tokens(self, monkeypatch) -> None:
        monkeypatch.setitem(sys.modules, "tiktoken", None)

        import llmcore

        assert llmcore.count_tokens("abcd") == 1

    def test_missing_tiktoken_falls_back_to_estimate(self, monkeypatch, caplog) -> None:
        monkeypatch.setitem(sys.modules, "tiktoken", None)

        with caplog.at_level("WARNING", logger="llmcore.tokens"):
            assert count_tokens("abcdefghi") == 3
            assert count_tokens("abcdefghi") == 3

        warnings = [r for r in caplog.records if "tiktoken is not available" in r.message]
        assert len(warnings) == 1
        assert isinstance(get_counter(), EstimateCounter)

    def test_known_model_uses_resolved_encoding(self, fake_tiktoken) -> None:
        assert count_tokens("hello world", model="known-model") == 5
        assert fake_tiktoken.encoding_name_calls == ["known-model"]
        assert fake_tiktoken.get_encoding_calls == ["model"]

    def test_unknown_frontier_model_uses_o200k_base(self, fake_tiktoken, caplog) -> None:
        with caplog.at_level("WARNING", logger="llmcore.tokens"):
            assert count_tokens("hello world", model="gpt-5-mini") == 7

        assert fake_tiktoken.encoding_name_calls == ["gpt-5-mini"]
        assert fake_tiktoken.get_encoding_calls == ["o200k_base"]
        assert any("gpt-5-mini" in r.message for r in caplog.records)

    def test_unknown_non_frontier_model_uses_cl100k_base(self, fake_tiktoken) -> None:
        assert count_tokens("hello world", model="custom-model") == 7
        assert fake_tiktoken.get_encoding_calls == ["cl100k_base"]

    def test_no_model_uses_default_tiktoken_encoding(self, fake_tiktoken) -> None:
        assert count_tokens("hello world") == 7
        assert fake_tiktoken.encoding_name_calls == []
        assert fake_tiktoken.get_encoding_calls == ["cl100k_base"]


class TestTiktokenCounter:
    def test_direct_construction_raises_when_missing(self, monkeypatch) -> None:
        monkeypatch.setitem(sys.modules, "tiktoken", None)

        with pytest.raises(RuntimeError, match="tiktoken is not available"):
            TiktokenCounter()

    def test_direct_construction_uses_selected_encoding(self, monkeypatch) -> None:
        fake = SimpleNamespace(encoding_name_for_model=lambda _: "fixture")
        monkeypatch.setitem(sys.modules, "tiktoken", fake)
        monkeypatch.setattr(tokens, "cached_encoding", lambda name: FakeEncoding(name, token_count=4))

        assert TiktokenCounter(model="known-model").count("hello") == 4


@pytest.fixture
def offline_vocabulary(tmp_path, monkeypatch):
    pytest.importorskip("tiktoken")
    from tiktoken import load, registry

    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "ENCODINGS", {})

    def forbid_download(*args, **kwargs):
        pytest.fail("Token counting tried to open the vocabulary downloader")

    monkeypatch.setattr(load, "read_file", forbid_download)
    return load


async def test_cold_deepseek_and_shared_count_use_estimates_without_fetching(offline_vocabulary, monkeypatch):
    pytest.importorskip("openai")
    from llmcore.providers.deepseek_provider import DeepSeekProvider

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    provider = DeepSeekProvider({"api_key": "fixture", "base_url": "http://127.0.0.1:9/v1"})
    try:
        assert await provider.count_tokens("four") == 1
        assert isinstance(get_counter(), EstimateCounter)
        assert count_tokens("") == 0
    finally:
        await provider.close()


@pytest.mark.parametrize("name", ["cl100k_base", "o200k_base", "o200k_harmony"])
def test_external_cache_warmup_is_detected_and_checked(name, offline_vocabulary, tmp_path, monkeypatch):
    load = offline_vocabulary
    vocabulary = b"".join(base64.b64encode(bytes([i])) + f" {i}\n".encode() for i in range(256))
    base = "o200k_base" if name == "o200k_harmony" else name
    url = f"https://openaipublic.blob.core.windows.net/encodings/{base}.tiktoken"
    path = tmp_path / hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()
    expected = hashlib.sha256(vocabulary).hexdigest()
    check_hash = load.check_hash
    monkeypatch.setattr(load, "check_hash", lambda data, digest: bool(digest) and check_hash(data, expected))

    assert cached_encoding(name) is None
    path.write_bytes(b"bad cache data")
    assert cached_encoding(name) is None
    assert path.read_bytes() == b"bad cache data"
    path.write_bytes(vocabulary)
    encoding = cached_encoding(name)
    assert encoding is not None and encoding.name == name
    assert encoding.encode("abc") == [97, 98, 99]
    assert cached_encoding(name) is encoding
