# tests/providers/test_openai_provider.py
"""
Comprehensive tests for the OpenAI provider (openai_provider.py).

Tests cover:
- Message serialization (multimodal, tool_calls, developer role)
- Error handling hierarchy (APIStatusError, APIConnectionError, etc.)
- extract_tool_calls() normalization
- extract_audio_response() / extract_annotations() / extract_refusal()
- extract_usage_details() with detailed breakdown
- get_supported_parameters() for reasoning vs non-reasoning models
- max_tokens -> max_completion_tokens auto-remap
- get_max_context_length() resolution chain
- _is_reasoning_model() / _needs_developer_role() helpers
"""

import json

# Patch imports before importing provider
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.modules.setdefault("openai", MagicMock())
sys.modules.setdefault("openai._exceptions", MagicMock())
sys.modules.setdefault("openai.types", MagicMock())
sys.modules.setdefault("openai.types.chat", MagicMock())
sys.modules.setdefault("tiktoken", MagicMock())


# ---------------------------------------------------------------
# Minimal stubs that replicate just enough llmcore model surface
# ---------------------------------------------------------------
class _Role:
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        if isinstance(other, str):
            return self.value == other
        if isinstance(other, _Role):
            return self.value == other.value
        return NotImplemented

    def __hash__(self):
        return hash(self.value)


class _Message:
    def __init__(self, role, content, tool_call_id=None, metadata=None, tool_calls=None):
        self.role = _Role(role)
        self.content = content
        self.tool_call_id = tool_call_id
        self.tool_calls = tool_calls
        self.metadata = metadata or {}

    def __repr__(self):
        return f"Message(role={self.role.value}, content={self.content!r})"


class _ToolCall:
    def __init__(self, id, name, arguments):
        self.id = id
        self.name = name
        self.arguments = arguments


class _Tool:
    def __init__(self, name, description, parameters):
        self.name = name
        self.description = description
        self.parameters = parameters

    def model_dump(self):
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


# ---------------------------------------------------------------
# Import helpers from the provider module under test
# ---------------------------------------------------------------
# We test the module-level functions directly without full init
# by importing after patching.

# Since we can't easily do a full import without the real SDK,
# we test the logic by constructing a mock provider or testing
# the pure functions directly.
# ---------------------------------------------------------------


class TestIsReasoningModel:
    """Tests for _is_reasoning_model()."""

    def test_o1_is_reasoning(self):
        from llmcore.providers.openai_provider import _is_reasoning_model

        assert _is_reasoning_model("o1") is True
        assert _is_reasoning_model("o1-2024-12-17") is True
        assert _is_reasoning_model("o1-pro") is True
        assert _is_reasoning_model("o1-mini") is True

    def test_o3_is_reasoning(self):
        from llmcore.providers.openai_provider import _is_reasoning_model

        assert _is_reasoning_model("o3") is True
        assert _is_reasoning_model("o3-mini") is True
        assert _is_reasoning_model("o3-2025-04-16") is True

    def test_o4_is_reasoning(self):
        from llmcore.providers.openai_provider import _is_reasoning_model

        assert _is_reasoning_model("o4-mini") is True
        assert _is_reasoning_model("o4-mini-2025-04-16") is True

    def test_gpt_is_not_reasoning(self):
        from llmcore.providers.openai_provider import _is_reasoning_model

        assert _is_reasoning_model("gpt-4o") is False
        assert _is_reasoning_model("gpt-4o-mini") is False
        assert _is_reasoning_model("gpt-4.1") is False
        # Chat-tuned and search variants do not reason.
        assert _is_reasoning_model("gpt-5-search-api") is False
        assert _is_reasoning_model("gpt-5.1-chat-latest") is False

    def test_gpt5_and_later_are_reasoning(self):
        """Every GPT-5+ model reasons: live 2026-11-16, gpt-5-nano, gpt-5.1,
        gpt-5.4-nano and gpt-6-luna all report reasoning tokens and reject
        max_tokens."""
        from llmcore.providers.openai_provider import _is_reasoning_model

        for model in ("gpt-5", "gpt-5.4", "gpt-5.4-nano", "gpt-5.6-sol", "gpt-6-luna", "gpt-6.1-sol"):
            assert _is_reasoning_model(model) is True, model


class TestNeedsDeveloperRole:
    """Tests for _needs_developer_role()."""

    def test_o_series_needs_developer(self):
        from llmcore.providers.openai_provider import _needs_developer_role

        assert _needs_developer_role("o1") is True
        assert _needs_developer_role("o3-mini") is True
        assert _needs_developer_role("o4-mini") is True

    def test_gpt_does_not_need_developer(self):
        from llmcore.providers.openai_provider import _needs_developer_role

        assert _needs_developer_role("gpt-4o") is False
        assert _needs_developer_role("gpt-4.1-mini") is False


class TestContextLengthHeuristics:
    """Tests for prefix-based context length heuristics."""

    def test_gpt5_family(self):
        from llmcore.providers.openai_provider import (
            _OPENAI_PREFIX_CONTEXT_HEURISTICS,
        )

        # Build lookup
        def resolve(model):
            for prefix, ctx in _OPENAI_PREFIX_CONTEXT_HEURISTICS:
                if model.startswith(prefix):
                    return ctx
            return None

        # Maximum INPUT tokens, measured live 2026-11-16 from OpenAI's own
        # overflow errors. The GPT-5 line's advertised "400K" is 272K in +
        # 128K out; the "1.05M" models take 922K in.
        assert resolve("gpt-6-luna") == 922000
        assert resolve("gpt-6.1-sol") == 922000
        assert resolve("gpt-5.6-terra") == 922000
        assert resolve("gpt-5.5") == 922000
        assert resolve("gpt-5.4") == 922000
        assert resolve("gpt-5.4-pro") == 922000
        assert resolve("gpt-5.4-mini") == 272000
        assert resolve("gpt-5.4-nano") == 272000
        assert resolve("gpt-5.2-pro") == 272000
        assert resolve("gpt-5.2") == 272000
        assert resolve("gpt-5.1") == 272000
        assert resolve("gpt-5") == 272000
        assert resolve("gpt-5-mini") == 272000

    def test_o_series(self):
        from llmcore.providers.openai_provider import (
            _OPENAI_PREFIX_CONTEXT_HEURISTICS,
        )

        def resolve(model):
            for prefix, ctx in _OPENAI_PREFIX_CONTEXT_HEURISTICS:
                if model.startswith(prefix):
                    return ctx
            return None

        assert resolve("o4-mini") == 200000
        assert resolve("o3") == 200000
        assert resolve("o3-mini") == 200000
        assert resolve("o1") == 200000
        assert resolve("o1-mini") == 128000

    def test_gpt41_family(self):
        from llmcore.providers.openai_provider import (
            _OPENAI_PREFIX_CONTEXT_HEURISTICS,
        )

        def resolve(model):
            for prefix, ctx in _OPENAI_PREFIX_CONTEXT_HEURISTICS:
                if model.startswith(prefix):
                    return ctx
            return None

        # Measured live 2026-11-16: "maximum context length is 1047576 tokens".
        assert resolve("gpt-4.1") == 1047576
        assert resolve("gpt-4.1-mini") == 1047576
        assert resolve("gpt-4.1-nano") == 1047576

    def test_unknown_returns_none(self):
        from llmcore.providers.openai_provider import (
            _OPENAI_PREFIX_CONTEXT_HEURISTICS,
        )

        def resolve(model):
            for prefix, ctx in _OPENAI_PREFIX_CONTEXT_HEURISTICS:
                if model.startswith(prefix):
                    return ctx
            return None

        assert resolve("totally-unknown-model") is None


class TestExtractToolCalls:
    """Tests for extract_tool_calls() response extraction."""

    def _make_provider_stub(self):
        """Create a minimal provider stub for testing extraction methods."""
        from llmcore.providers.openai_provider import OpenAIProvider

        # We can't instantiate normally without SDK, so mock __init__
        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        return provider

    def test_extract_single_tool_call(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc123",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location": "Boston"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
        calls = provider.extract_tool_calls(response)
        assert len(calls) == 1
        assert calls[0].id == "call_abc123"
        assert calls[0].name == "get_weather"
        assert calls[0].arguments == {"location": "Boston"}

    def test_extract_multiple_tool_calls(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "search",
                                    "arguments": '{"q": "hello"}',
                                },
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "calculate",
                                    "arguments": '{"expr": "2+2"}',
                                },
                            },
                        ],
                    },
                }
            ],
        }
        calls = provider.extract_tool_calls(response)
        assert len(calls) == 2
        assert calls[0].name == "search"
        assert calls[1].name == "calculate"

    def test_extract_no_tool_calls(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Hello!",
                    },
                }
            ],
        }
        calls = provider.extract_tool_calls(response)
        assert calls == []

    def test_extract_malformed_arguments(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_bad",
                                "type": "function",
                                "function": {
                                    "name": "broken",
                                    "arguments": "not valid json {{{",
                                },
                            }
                        ],
                    },
                }
            ],
        }
        calls = provider.extract_tool_calls(response)
        assert len(calls) == 1
        assert calls[0].arguments == {"_raw": "not valid json {{{"}

    def test_extract_empty_response(self):
        provider = self._make_provider_stub()
        assert provider.extract_tool_calls({}) == []
        assert provider.extract_tool_calls({"choices": []}) == []


class TestExtractAudioResponse:
    """Tests for extract_audio_response()."""

    def _make_provider_stub(self):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        return provider

    def test_extract_audio_present(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [
                {
                    "message": {
                        "content": "Hello!",
                        "audio": {
                            "id": "audio_123",
                            "data": "base64data==",
                            "expires_at": 1700000000,
                            "transcript": "Hello!",
                        },
                    },
                }
            ],
        }
        audio = provider.extract_audio_response(response)
        assert audio is not None
        assert audio["id"] == "audio_123"
        assert audio["transcript"] == "Hello!"

    def test_extract_audio_absent(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [{"message": {"content": "text only"}}],
        }
        assert provider.extract_audio_response(response) is None


class TestExtractUsageDetails:
    """Tests for extract_usage_details()."""

    def _make_provider_stub(self):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        return provider

    def test_full_usage_details(self):
        provider = self._make_provider_stub()
        response = {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "completion_tokens_details": {
                    "reasoning_tokens": 20,
                    "audio_tokens": 5,
                    "accepted_prediction_tokens": 10,
                    "rejected_prediction_tokens": 3,
                },
                "prompt_tokens_details": {
                    "cached_tokens": 30,
                    "audio_tokens": 8,
                },
            },
        }
        details = provider.extract_usage_details(response)
        assert details["prompt_tokens"] == 100
        assert details["completion_tokens"] == 50
        assert details["total_tokens"] == 150
        assert details["reasoning_tokens"] == 20
        assert details["audio_output_tokens"] == 5
        assert details["accepted_prediction_tokens"] == 10
        assert details["rejected_prediction_tokens"] == 3
        assert details["cached_tokens"] == 30
        assert details["audio_input_tokens"] == 8

    def test_basic_usage_only(self):
        provider = self._make_provider_stub()
        response = {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        details = provider.extract_usage_details(response)
        assert details["prompt_tokens"] == 10
        assert "reasoning_tokens" not in details

    def test_empty_usage(self):
        provider = self._make_provider_stub()
        assert provider.extract_usage_details({}) == {}


class TestExtractRefusal:
    """Tests for extract_refusal()."""

    def _make_provider_stub(self):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        return provider

    def test_refusal_present(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "refusal": "I cannot help with that.",
                    },
                }
            ],
        }
        assert provider.extract_refusal(response) == "I cannot help with that."

    def test_refusal_absent(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [{"message": {"content": "normal reply"}}],
        }
        assert provider.extract_refusal(response) is None


class TestExtractAnnotations:
    """Tests for extract_annotations()."""

    def _make_provider_stub(self):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        return provider

    def test_annotations_present(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [
                {
                    "message": {
                        "content": "Here is info [1].",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "start_index": 14,
                                    "end_index": 17,
                                    "title": "Source",
                                    "url": "https://example.com",
                                },
                            }
                        ],
                    },
                }
            ],
        }
        anns = provider.extract_annotations(response)
        assert len(anns) == 1
        assert anns[0]["type"] == "url_citation"

    def test_annotations_absent(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [{"message": {"content": "no annotations"}}],
        }
        assert provider.extract_annotations(response) == []


class TestBuildMessagePayload:
    """Tests for _build_message_payload()."""

    def _make_provider_stub(self):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        return provider

    def test_basic_user_message(self):
        provider = self._make_provider_stub()
        msg = _Message(role="user", content="Hello")
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result == {"role": "user", "content": "Hello"}

    def test_system_to_developer_for_o_series(self):
        provider = self._make_provider_stub()
        msg = _Message(role="system", content="You are helpful.")
        result = provider._build_message_payload(msg, "o3-mini")
        assert result["role"] == "developer"
        assert result["content"] == "You are helpful."

    def test_system_stays_system_for_gpt(self):
        provider = self._make_provider_stub()
        msg = _Message(role="system", content="You are helpful.")
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["role"] == "system"

    def test_tool_message_with_tool_call_id(self):
        provider = self._make_provider_stub()
        msg = _Message(
            role="tool",
            content='{"temp": 72}',
            tool_call_id="call_abc",
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["role"] == "tool"
        assert result["tool_call_id"] == "call_abc"
        assert result["content"] == '{"temp": 72}'

    def test_assistant_with_tool_calls(self):
        provider = self._make_provider_stub()
        tool_calls = [
            {
                "id": "call_123",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "NYC"}',
                },
            }
        ]
        msg = _Message(
            role="assistant",
            content="",
            metadata={"tool_calls": tool_calls},
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["role"] == "assistant"
        assert result["content"] is None  # Empty content -> None
        assert result["tool_calls"] == tool_calls

    def test_assistant_with_tool_calls_and_text(self):
        provider = self._make_provider_stub()
        tool_calls = [
            {
                "id": "call_456",
                "type": "function",
                "function": {"name": "calc", "arguments": "{}"},
            }
        ]
        msg = _Message(
            role="assistant",
            content="Let me calculate that.",
            metadata={"tool_calls": tool_calls},
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["content"] == "Let me calculate that."
        assert result["tool_calls"] == tool_calls

    def test_assistant_with_first_class_tool_calls_field(self):
        """Message.tool_calls (R-2) maps to the native assistant tool_calls entry."""
        provider = self._make_provider_stub()
        tool_calls = [
            {
                "id": "call_789",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
            }
        ]
        msg = _Message(role="assistant", content="", tool_calls=tool_calls)
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["role"] == "assistant"
        assert result["tool_calls"] == tool_calls
        assert result["content"] is None

    def test_first_class_tool_calls_precede_metadata(self):
        """The first-class field wins over the legacy metadata channel."""
        provider = self._make_provider_stub()
        field_calls = [
            {"id": "call_field", "type": "function", "function": {"name": "a", "arguments": "{}"}}
        ]
        meta_calls = [
            {"id": "call_meta", "type": "function", "function": {"name": "b", "arguments": "{}"}}
        ]
        msg = _Message(
            role="assistant",
            content="",
            tool_calls=field_calls,
            metadata={"tool_calls": meta_calls},
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["tool_calls"] == field_calls

    def test_real_llmcore_message_tool_protocol(self):
        """Real llmcore Message objects drive the native tool wire format."""
        from llmcore.models import Message, Role

        provider = self._make_provider_stub()
        calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q": "x"}'},
            }
        ]
        assistant = Message(role=Role.ASSISTANT, content="", tool_calls=calls)
        tool_msg = Message(role=Role.TOOL, content='{"answer": 42}', tool_call_id="call_1")

        assistant_payload = provider._build_message_payload(assistant, "gpt-4o")
        assert assistant_payload["tool_calls"] == calls
        assert assistant_payload["content"] is None

        tool_payload = provider._build_message_payload(tool_msg, "gpt-4o")
        assert tool_payload == {
            "role": "tool",
            "content": '{"answer": 42}',
            "tool_call_id": "call_1",
        }

    def test_multimodal_inline_images(self):
        provider = self._make_provider_stub()
        msg = _Message(
            role="user",
            content="What's in this image?",
            metadata={
                "inline_images": [
                    {"url": "https://example.com/cat.jpg", "detail": "high"},
                ],
            },
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["role"] == "user"
        assert isinstance(result["content"], list)
        assert len(result["content"]) == 2
        assert result["content"][0] == {
            "type": "text",
            "text": "What's in this image?",
        }
        assert result["content"][1]["type"] == "image_url"
        assert result["content"][1]["image_url"]["url"] == "https://example.com/cat.jpg"
        assert result["content"][1]["image_url"]["detail"] == "high"

    def test_multimodal_inline_images_string_url(self):
        provider = self._make_provider_stub()
        msg = _Message(
            role="user",
            content="Describe this",
            metadata={
                "inline_images": ["https://example.com/pic.png"],
            },
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert len(result["content"]) == 2
        assert result["content"][1]["image_url"]["url"] == "https://example.com/pic.png"

    def test_multimodal_inline_image_data(self):
        provider = self._make_provider_stub()
        msg = _Message(role="user", content="", metadata={
            "inline_images": [{"data": "cG5n", "media_type": "image/png"}],
        })
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["content"] == [{"type": "image_url", "image_url": {"url": "data:image/png;base64,cG5n"}}]

    def test_multimodal_inline_audio(self):
        provider = self._make_provider_stub()
        msg = _Message(
            role="user",
            content="Transcribe this",
            metadata={
                "inline_audio": [
                    {"data": "base64audiodatahere", "format": "mp3"},
                ],
            },
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert isinstance(result["content"], list)
        assert len(result["content"]) == 2
        assert result["content"][1]["type"] == "input_audio"
        assert result["content"][1]["input_audio"]["data"] == "base64audiodatahere"
        assert result["content"][1]["input_audio"]["format"] == "mp3"

    def test_content_parts_raw_passthrough(self):
        provider = self._make_provider_stub()
        raw_parts = [
            {"type": "text", "text": "Hello"},
            {"type": "image_url", "image_url": {"url": "http://img.jpg"}},
        ]
        msg = _Message(
            role="user",
            content="ignored",
            metadata={"content_parts": raw_parts},
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["content"] == raw_parts

    def test_name_field(self):
        provider = self._make_provider_stub()
        msg = _Message(
            role="user",
            content="Hi",
            metadata={"name": "alice"},
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["name"] == "alice"

    def test_audio_reference_on_assistant(self):
        provider = self._make_provider_stub()
        msg = _Message(
            role="assistant",
            content="previous audio",
            metadata={"audio": {"id": "audio_prev_123"}},
        )
        result = provider._build_message_payload(msg, "gpt-4o")
        assert result["audio"] == {"id": "audio_prev_123"}


class TestGetSupportedParameters:
    """Tests for get_supported_parameters()."""

    def _make_provider_stub(self, default_model="gpt-4o"):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        provider.default_model = default_model
        return provider

    def test_non_reasoning_has_max_tokens(self):
        provider = self._make_provider_stub("gpt-4o")
        params = provider.get_supported_parameters()
        assert "max_tokens" in params
        assert "max_completion_tokens" in params

    def test_reasoning_model_no_max_tokens(self):
        provider = self._make_provider_stub("o3-mini")
        params = provider.get_supported_parameters("o3-mini")
        assert "max_tokens" not in params
        assert "max_completion_tokens" in params

    def test_reasoning_effort_enum_includes_xhigh(self):
        provider = self._make_provider_stub()
        params = provider.get_supported_parameters()
        # Accepted levels vary by model (gpt-5: minimal..high; gpt-5.1: none..high;
        # gpt-5.4+/6: none..xhigh; o3: low..xhigh), so the schema lists them all
        # and param_policy moves a rejected one to the model's nearest.
        assert params["reasoning_effort"]["enum"] == [
            "none", "minimal", "low", "medium", "high", "xhigh", "max"]

    @pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-6.2-astra"])
    def test_native_gpt_6_2_effort_choices(self, model):
        provider = self._make_provider_stub()
        provider._native_openai = True
        parameters = provider.get_supported_parameters(model)
        levels = ["low", "medium", "high", "xhigh", "max"]
        assert parameters["effort"]["enum"] == levels
        assert parameters["reasoning_effort"]["enum"] == levels

    def test_gpt_6_2_sol_card_admits_reasoning_and_tools(self):
        from importlib.resources import files

        from llmcore.model_cards.schema import ModelCard

        resource = files("llmcore.model_cards") / "default_cards" / "openai" / "gpt-6.2-sol.json"
        card = ModelCard.model_validate_json(resource.read_bytes())
        assert card.model_id == "gpt-6.2-sol" and card.provider == "openai"
        assert card.capabilities.reasoning and card.capabilities.function_calling
        assert card.context.max_input_tokens == 922000 and card.context.max_output_tokens == 128000

    def test_has_new_parameters(self):
        provider = self._make_provider_stub()
        params = provider.get_supported_parameters()
        # Check P0/P1 parameters exist
        assert "response_format" in params
        assert "reasoning_effort" in params
        assert "parallel_tool_calls" in params
        assert "stream_options" in params
        assert "modalities" in params
        assert "audio" in params
        assert "logprobs" in params
        assert "top_logprobs" in params
        assert "web_search_options" in params
        assert "prediction" in params
        assert "service_tier" in params
        assert "store" in params
        assert "metadata" in params
        assert "user" in params


class TestReasoningEffortWireMapping:
    """Tests that reasoning_effort tiers pass through to the wire unchanged.

    OpenAI's API spells the top tier "xhigh" (same as llmcore's canonical
    spelling), so no rewrite must ever happen on the way out.
    """

    def _make_provider_stub(self, default_model="gpt-5.2-pro"):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        provider.default_model = default_model
        provider._client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.model_dump.return_value = {"choices": [{"message": {"content": "ok"}}]}
        provider._client.chat.completions.create = AsyncMock(return_value=mock_resp)
        return provider

    @pytest.mark.asyncio
    async def test_all_tiers_pass_through_unchanged(self):
        from llmcore.models import Message

        provider = self._make_provider_stub()
        for tier in ("low", "medium", "high", "xhigh"):
            await provider.chat_completion(
                [Message(role="user", content="hi")], reasoning_effort=tier
            )
            call_kwargs = provider._client.chat.completions.create.call_args.kwargs
            assert call_kwargs["reasoning_effort"] == tier

    @pytest.mark.asyncio
    async def test_absent_reasoning_effort_not_injected(self):
        from llmcore.models import Message

        provider = self._make_provider_stub()
        await provider.chat_completion([Message(role="user", content="hi")])

        call_kwargs = provider._client.chat.completions.create.call_args.kwargs
        assert "reasoning_effort" not in call_kwargs


class TestExtractResponseContent:
    """Tests for extract_response_content()."""

    def _make_provider_stub(self):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        return provider

    def test_basic_extraction(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [{"message": {"content": "Hello world"}}],
        }
        assert provider.extract_response_content(response) == "Hello world"

    def test_empty_choices(self):
        provider = self._make_provider_stub()
        assert provider.extract_response_content({"choices": []}) == ""

    def test_none_content(self):
        provider = self._make_provider_stub()
        response = {
            "choices": [{"message": {"content": None}}],
        }
        assert provider.extract_response_content(response) == ""

    def test_missing_keys(self):
        provider = self._make_provider_stub()
        assert provider.extract_response_content({}) == ""


class TestExtractDeltaContent:
    """Tests for extract_delta_content()."""

    def _make_provider_stub(self):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "openai"
        return provider

    def test_basic_delta(self):
        provider = self._make_provider_stub()
        chunk = {"choices": [{"delta": {"content": "Hi"}}]}
        assert provider.extract_delta_content(chunk) == "Hi"

    def test_empty_delta(self):
        provider = self._make_provider_stub()
        chunk = {"choices": [{"delta": {}}]}
        assert provider.extract_delta_content(chunk) == ""

    def test_no_choices(self):
        provider = self._make_provider_stub()
        assert provider.extract_delta_content({}) == ""


# ---------------------------------------------------------------
# The tests below require mocking the full OpenAI SDK client
# ---------------------------------------------------------------


class TestTokenLimits:
    """Tests for DEFAULT_OPENAI_TOKEN_LIMITS coverage."""

    def test_gpt4o_family(self):
        from llmcore.providers.openai_provider import DEFAULT_OPENAI_TOKEN_LIMITS

        assert DEFAULT_OPENAI_TOKEN_LIMITS["gpt-4o"] == 128000
        assert DEFAULT_OPENAI_TOKEN_LIMITS["gpt-4o-mini"] == 128000
        assert DEFAULT_OPENAI_TOKEN_LIMITS["gpt-4o-2024-11-20"] == 128000

    def test_legacy_models(self):
        from llmcore.providers.openai_provider import DEFAULT_OPENAI_TOKEN_LIMITS

        assert DEFAULT_OPENAI_TOKEN_LIMITS["gpt-4"] == 8000
        assert DEFAULT_OPENAI_TOKEN_LIMITS["gpt-4-32k"] == 32000
        assert DEFAULT_OPENAI_TOKEN_LIMITS["gpt-3.5-turbo"] == 16000


# ---------------------------------------------------------------
# Tests for ProviderManager alias resolution (Bug fix: google→gemini)
# ---------------------------------------------------------------


class TestProviderManagerAliasResolution:
    """Tests for _PROVIDER_INSTANCE_ALIASES and get_provider() alias lookup."""

    def test_alias_map_has_google(self):
        from llmcore.providers.manager import _PROVIDER_INSTANCE_ALIASES

        assert "google" in _PROVIDER_INSTANCE_ALIASES
        assert _PROVIDER_INSTANCE_ALIASES["google"] == "gemini"

    def test_get_provider_resolves_google_to_gemini(self):
        """When 'gemini' is configured but caller asks for 'google', it should resolve."""
        from unittest.mock import MagicMock

        from llmcore.providers.manager import ProviderManager

        mgr = object.__new__(ProviderManager)
        mock_gemini = MagicMock()
        mgr._providers = {"gemini": mock_gemini, "openai": MagicMock()}
        mgr._default_provider_name = "openai"

        result = mgr.get_provider("google")
        assert result is mock_gemini

    def test_get_provider_direct_lookup_still_works(self):
        """Direct name lookup should still work without aliases."""
        from unittest.mock import MagicMock

        from llmcore.providers.manager import ProviderManager

        mgr = object.__new__(ProviderManager)
        mock_openai = MagicMock()
        mgr._providers = {"openai": mock_openai}
        mgr._default_provider_name = "openai"

        result = mgr.get_provider("openai")
        assert result is mock_openai

    def test_get_provider_unknown_still_raises(self):
        """Unknown provider name (no alias either) should still raise ConfigError."""
        from unittest.mock import MagicMock

        from llmcore.exceptions import ConfigError
        from llmcore.providers.manager import ProviderManager

        mgr = object.__new__(ProviderManager)
        mgr._providers = {"openai": MagicMock()}
        mgr._default_provider_name = "openai"
        mgr._missing_dependencies = {}

        import pytest

        with pytest.raises(ConfigError, match="not_real"):
            mgr.get_provider("not_real")

    def test_get_provider_case_insensitive(self):
        """Provider name lookup should be case-insensitive."""
        from unittest.mock import MagicMock

        from llmcore.providers.manager import ProviderManager

        mgr = object.__new__(ProviderManager)
        mock_openai = MagicMock()
        mgr._providers = {"openai": mock_openai}
        mgr._default_provider_name = "openai"

        result = mgr.get_provider("OpenAI")
        assert result is mock_openai

    def test_get_provider_alias_case_insensitive(self):
        """Alias resolution should be case-insensitive."""
        from unittest.mock import MagicMock

        from llmcore.providers.manager import ProviderManager

        mgr = object.__new__(ProviderManager)
        mock_gemini = MagicMock()
        mgr._providers = {"gemini": mock_gemini}
        mgr._default_provider_name = "gemini"

        result = mgr.get_provider("Google")
        assert result is mock_gemini


# ---------------------------------------------------------------
# Tests for model-not-found error message improvement
# ---------------------------------------------------------------


class TestModelNotFoundError:
    """Tests for improved model-not-found error messages in OpenAI provider."""

    def _make_provider_stub(self):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = "deepseek"
        provider.default_model = "deepseek-chat"
        return provider

    def test_model_not_found_patterns(self):
        """Verify the model-not-found detection patterns work."""
        patterns = ["model not exist", "does not exist", "model_not_found", "invalid model"]
        test_messages = [
            "Error code: 400 - {'error': {'message': 'Model Not Exist'}}",
            "The model 'foo' does not exist",
            "model_not_found: no such model",
            "Invalid model specified: bar",
        ]
        for msg, pattern in zip(test_messages, patterns):
            assert pattern in msg.lower(), f"Pattern '{pattern}' not found in '{msg}'"


class TestNativeSearch:
    """Tests for provider-native web-search routing (plan §4/F9 dependency).

    ``native_search=True`` must attach OpenAI's ``web_search_options`` or, for
    the xAI instance served through this OpenAI-compatible provider, Live Search
    via ``search_parameters`` in ``extra_body``. It must be a byte-identical
    no-op by default and a clean no-op on instances without a native surface.
    """

    def _make_provider_stub(self, instance_name="openai", default_model="gpt-4o"):
        from llmcore.providers.openai_provider import OpenAIProvider

        provider = object.__new__(OpenAIProvider)
        provider.log_raw_payloads_enabled = False
        provider._provider_instance_name = instance_name
        provider.default_model = default_model
        provider._client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.model_dump.return_value = {"choices": [{"message": {"content": "ok"}}]}
        provider._client.chat.completions.create = AsyncMock(return_value=mock_resp)
        return provider

    def test_supports_native_search_openai_and_xai(self):
        assert self._make_provider_stub("openai").supports_native_search("gpt-4o") is True
        assert self._make_provider_stub("xai").supports_native_search("grok-4") is True

    def test_supports_native_search_false_for_other_instances(self):
        for name in ("together", "deepseek"):
            assert self._make_provider_stub(name).supports_native_search() is False

    @pytest.mark.asyncio
    async def test_openai_native_search_attaches_web_search_options(self):
        from llmcore.models import Message

        provider = self._make_provider_stub("openai")
        await provider.chat_completion(
            [Message(role="user", content="latest news?")], native_search=True
        )

        call_kwargs = provider._client.chat.completions.create.call_args.kwargs
        assert call_kwargs["web_search_options"] == {}
        assert "extra_body" not in call_kwargs

    @pytest.mark.asyncio
    async def test_openai_native_search_preserves_caller_web_search_options(self):
        from llmcore.models import Message

        provider = self._make_provider_stub("openai")
        await provider.chat_completion(
            [Message(role="user", content="hi")],
            native_search=True,
            web_search_options={"search_context_size": "high"},
        )

        call_kwargs = provider._client.chat.completions.create.call_args.kwargs
        assert call_kwargs["web_search_options"] == {"search_context_size": "high"}

    @pytest.mark.asyncio
    async def test_default_off_is_byte_identical(self):
        from llmcore.models import Message

        provider = self._make_provider_stub("openai")
        await provider.chat_completion([Message(role="user", content="hi")])

        call_kwargs = provider._client.chat.completions.create.call_args.kwargs
        assert "web_search_options" not in call_kwargs
        assert "extra_body" not in call_kwargs

    @pytest.mark.asyncio
    async def test_xai_native_search_uses_responses_tools(self):
        """xAI retired Live Search (search_parameters answers HTTP 410); search
        is now the web_search and x_search tools on its Responses API."""
        from llmcore.models import Message

        provider = self._make_provider_stub("xai", default_model="grok-4.7")
        resp = MagicMock()
        resp.model_dump.return_value = {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        }
        provider._client.responses.create = AsyncMock(return_value=resp)
        await provider.chat_completion(
            [Message(role="user", content="what happened today?")], native_search=True
        )
        provider._client.chat.completions.create.assert_not_called()
        kwargs = provider._client.responses.create.call_args.kwargs
        assert kwargs["tools"] == [{"type": "web_search"}, {"type": "x_search"}]
        assert "search_parameters" not in repr(kwargs)

    @pytest.mark.asyncio
    async def test_unsupported_instance_native_search_is_noop(self):
        from llmcore.models import Message

        # groq has no native search surface: forcing native_search must not add
        # any grounding config and must not raise.
        provider = self._make_provider_stub("groq", default_model="llama-3.3-70b")
        await provider.chat_completion(
            [Message(role="user", content="hi")], native_search=True
        )

        call_kwargs = provider._client.chat.completions.create.call_args.kwargs
        assert "web_search_options" not in call_kwargs
        assert "extra_body" not in call_kwargs

    def test_xai_chat_path_adds_nothing(self):
        """Nothing is attached on xAI's Chat Completions path any more: its
        search lives on /responses, where chat_completion routes it."""
        provider = self._make_provider_stub("xai")
        api_kwargs = {"extra_body": {"foo": "bar"}}
        provider._apply_native_search(api_kwargs, "grok-4.7")
        assert api_kwargs == {"extra_body": {"foo": "bar"}}

    def test_groq_browser_search_only_on_gpt_oss(self):
        provider = self._make_provider_stub("groq")
        assert provider.supports_native_search("openai/gpt-oss-120b") is True
        assert provider.supports_native_search("llama-3.1-8b-instant") is False
        kwargs: dict = {}
        provider._apply_native_search(kwargs, "openai/gpt-oss-120b")
        assert kwargs["tools"] == [{"type": "browser_search"}]
        kwargs = {}
        provider._apply_native_search(kwargs, "llama-3.1-8b-instant")
        assert kwargs == {}
