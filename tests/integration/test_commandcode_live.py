# tests/integration/test_commandcode_live.py
"""Live tests for the Command Code provider (opt-in; needs ``CMD_API_KEY``).

Skipped automatically when no key is set (CI has none). Run locally with::

    set -a; source /path/to/your/.env; set +a
    pytest tests/integration/test_commandcode_live.py -m integration -q

Cost: chat tests use one of Command Code's free models where they can
(``recursive/flint-v1.1:free``, 1,000 requests a day). Free models come and go:
the one used on 2026-11-15 was retired three weeks later. Name another with
``COMMANDCODE_TEST_FREE_MODEL``; a free model the catalog no longer lists skips
its tests instead of failing them. Claude tests use ``claude-haiku-5-5``, GPT
tests ``gpt-6-luna`` and ``gpt-5.4-mini``, and the two-wire tests
``z-ai/glm-5.3-flash``. One full run costs about a cent. Both transports are
exercised.
"""

from __future__ import annotations

import os

import pytest

from llmcore.exceptions import ProviderError
from llmcore.models import Message, Role, Tool
from llmcore.providers.commandcode_provider import API_KEY_ENV_VARS, CommandCodeProvider
from llmcore.providers.typesafe_provider import Noul

pytestmark = [
    pytest.mark.integration,
    pytest.mark.live,
    pytest.mark.skipif(
        not any(os.environ.get(name) for name in API_KEY_ENV_VARS),
        reason="no Command Code key (CMD_API_KEY / COMMAND_CODE_API_KEY / COMMANDCODE_API_KEY)",
    ),
]

FREE = os.environ.get("COMMANDCODE_TEST_FREE_MODEL") or "recursive/flint-v1.1:free"
CLAUDE = "claude-haiku-5-5"
GPT = "gpt-6-luna"  # $0.10 / $0.50 per 1M; served on /responses by default
GPT_MINI = "gpt-5.4-mini"
#: An open model the gateway serves on all three wires (since December 2026).
TWO_WIRE = "z-ai/glm-5.3-flash"
CTX = [
    Message(role=Role.SYSTEM, content="Be terse."),
    Message(role=Role.USER, content="What is 17*23? Answer with the number only."),
]
WEATHER = Tool(
    name="get_weather",
    description="Current weather for a city",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)


@pytest.fixture(params=["httpx", "sdk"])
async def provider(request):
    p = CommandCodeProvider({"transport": request.param})
    yield p
    await p.close()


async def _free(provider: CommandCodeProvider) -> str:
    """The free test model, or a skip when the gateway has retired it."""
    await provider.catalog.ensure()
    if provider.resolve_model(FREE) not in provider.catalog:
        pytest.skip(f"{FREE} is no longer in Command Code's catalog; set COMMANDCODE_TEST_FREE_MODEL")
    return FREE


async def test_catalog(provider):
    count = await provider.refresh_catalog()
    assert count > 50
    assert provider.route_for(CLAUDE) == "messages"
    assert provider.resolve_model("kimi-k3") == "moonshotai/Kimi-K3"
    assert provider.route_for(GPT) == "responses"
    # Every model the gateway lists has a lane llmcore can drive.
    for entry in provider.catalog.entries():
        assert provider.route_for(entry.id) in ("messages", "chat", "responses", "system_one")


async def test_open_model_on_two_wires(provider):
    """Listing /messages does not move an open model off Chat Completions."""
    await provider.catalog.ensure()
    entry = provider.catalog.get(TWO_WIRE)
    if entry is None or "/messages" not in entry.endpoints:
        pytest.skip(f"{TWO_WIRE} is not served on /messages any more")
    assert provider.route_for(TWO_WIRE) == "chat"
    default = await provider.chat_completion(CTX, TWO_WIRE, max_tokens=600, reasoning_effort="low")
    assert "391" in provider.extract_response_content(default)
    assert default["commandcode"]["route"] == "chat"

    asked = await provider.chat_completion(CTX, TWO_WIRE, max_tokens=600, route="messages")
    assert "391" in provider.extract_response_content(asked)
    assert asked["commandcode"]["route"] == "messages"

    stream = await provider.chat_completion(CTX, TWO_WIRE, stream=True, max_tokens=600, route="messages")
    assert "391" in "".join([provider.extract_delta_content(c) async for c in stream])


async def test_a_wire_the_model_lacks_is_refused_before_the_call(provider):
    await provider.catalog.ensure()
    with pytest.raises(ProviderError, match="not served on /messages"):
        await provider.chat_completion(CTX, GPT_MINI, max_tokens=8, route="messages")


async def test_chat_open_model(provider):
    model = await _free(provider)
    resp = await provider.chat_completion(CTX, model, max_tokens=400)
    assert "391" in provider.extract_response_content(resp)
    usage = provider.extract_usage_details(resp)
    assert usage["prompt_tokens"] > 0 and usage["route"] == "chat"


async def test_chat_open_model_streaming(provider):
    model = await _free(provider)
    stream = await provider.chat_completion(CTX, model, stream=True, max_tokens=400)
    chunks = [c async for c in stream]
    assert "391" in "".join(provider.extract_delta_content(c) for c in chunks)
    # The gateway ends every stream with usage, opt-in or not.
    assert any(c.get("usage") for c in chunks)


async def test_claude(provider):
    resp = await provider.chat_completion(CTX, CLAUDE, max_tokens=32, effort="low")
    assert "391" in provider.extract_response_content(resp)
    assert provider.extract_usage_details(resp)["route"] == "messages"


async def test_claude_streaming(provider):
    stream = await provider.chat_completion(CTX, CLAUDE, stream=True, max_tokens=32)
    assert "391" in "".join([provider.extract_delta_content(c) async for c in stream])
    if provider.transport == "httpx":
        # The SDKs do not hand back response headers on success.
        assert provider.last_call_info().get("trace_id")


async def test_claude_tools(provider):
    ctx = [Message(role=Role.USER, content="What's the weather in Lisbon? Use the tool.")]
    resp = await provider.chat_completion(ctx, CLAUDE, tools=[WEATHER], max_tokens=200)
    calls = provider.extract_tool_calls(resp)
    assert calls and calls[0].name == "get_weather"


async def test_gpt_over_responses(provider):
    resp = await provider.chat_completion(CTX, GPT, effort="low", max_tokens=300)
    assert "391" in provider.extract_response_content(resp)
    assert provider.extract_usage_details(resp)["route"] == "responses"


async def test_gpt_over_responses_streaming(provider):
    stream = await provider.chat_completion(CTX, GPT, stream=True, effort="low", max_tokens=300)
    chunks = [c async for c in stream]
    assert "391" in "".join(provider.extract_delta_content(c) for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


async def test_gpt_tool_loop_with_reasoning_items(provider):
    question = [Message(role=Role.USER, content="What's the weather in Lisbon? Use the tool.")]
    first = await provider.chat_completion(question, GPT, tools=[WEATHER], effort="low", max_tokens=300)
    calls = provider.extract_tool_calls(first)
    assert calls and calls[0].name == "get_weather"
    history = [
        *question,
        Message(
            role=Role.ASSISTANT,
            content="",
            tool_calls=first["choices"][0]["message"]["tool_calls"],
            metadata={"reasoning_items": provider.extract_reasoning_items(first) or []},
        ),
        Message(role=Role.TOOL, content="22C and sunny", tool_call_id=calls[0].id),
    ]
    second = await provider.chat_completion(history, GPT, tools=[WEATHER], effort="low", max_tokens=300)
    assert "22" in provider.extract_response_content(second)


async def test_open_model_forced_onto_responses(provider):
    model = await _free(provider)
    resp = await provider.chat_completion(CTX, model, responses=True, max_tokens=300)
    assert provider.extract_usage_details(resp)["route"] == "responses"
    assert provider.extract_response_content(resp)


async def test_responses_structured_output(provider):
    ask = [Message(role=Role.USER, content="Give 17*23 as JSON.")]
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "calc",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"result": {"type": "integer"}},
                "required": ["result"],
                "additionalProperties": False,
            },
        },
    }
    resp = await provider.chat_completion(ask, GPT_MINI, max_tokens=200, response_format=schema)
    assert '"result":391' in provider.extract_response_content(resp).replace(" ", "")


async def test_responses_tool_rules(provider):
    """What the gateway does with tools llmcore does not run itself."""
    # A built-in tool is forwarded for the upstream to accept.
    resp = await provider.chat_completion(
        CTX, GPT_MINI, max_tokens=300, extra_tools=[{"type": "web_search"}]
    )
    assert "391" in provider.extract_response_content(resp)
    # Under zero data retention only client-run tools are allowed.
    with pytest.raises(ProviderError) as info:
        await provider.chat_completion(
            CTX, GPT_MINI, max_tokens=50, zdr=True, extra_tools=[{"type": "web_search"}]
        )
    assert info.value.error_code == "cmd_zdr_unsupported_tool"
    assert info.value.failure_kind == "bad_request"
    # A remote MCP server is refused outright; this is not a missing model.
    mcp = {"type": "mcp", "server_label": "x", "server_url": "https://example.com/mcp",
           "require_approval": "never"}
    with pytest.raises(ProviderError, match="mcp") as info:
        await provider.chat_completion(CTX, GPT_MINI, max_tokens=50, extra_tools=[mcp])
    assert info.value.failure_kind == "bad_request"


async def test_responses_is_stateless(provider):
    """The gateway's response ids are its own, so they cannot be chained."""
    first = await provider.chat_completion(CTX, GPT_MINI, max_tokens=50, store=True)
    assert first.get("id")
    with pytest.raises(ProviderError, match="stateless"):
        await provider.chat_completion(
            [Message(role=Role.USER, content="And doubled?")],
            GPT_MINI,
            max_tokens=50,
            previous_response_id=first["id"],
        )


async def test_errors_are_mapped(provider):
    with pytest.raises(ProviderError) as info:
        await provider.chat_completion(CTX, "nope/not-a-model", max_tokens=8)
    assert info.value.failure_kind == "model_not_found"
    model = await _free(provider)
    with pytest.raises(ProviderError) as info:
        # This free model has no zero-data-retention upstream.
        await provider.chat_completion(CTX, model, max_tokens=8, zdr=True)
    assert info.value.error_code == "cmd_zdr_no_providers"


async def test_bad_key_is_an_auth_failure():
    p = CommandCodeProvider({"api_key": "definitely-not-a-key"})
    try:
        with pytest.raises(ProviderError) as info:
            await p.chat_completion(CTX, CLAUDE, max_tokens=8)
        assert info.value.failure_kind == "auth"
        with pytest.raises(ProviderError) as info:
            await p.chat_completion(CTX, GPT_MINI, max_tokens=8)
        assert info.value.failure_kind == "auth"
    finally:
        await p.close()


async def test_system_one():
    p = CommandCodeProvider({})
    try:
        res = await p.system_one(
            "The user said: the build is green and all tests pass.",
            {"done": Noul(instructions="Is the work finished?")},
        )
        assert 0.0 <= res.answers_dict()["done"]["noul"] <= 1.0
        # The pinned release takes the same request.
        pinned = await p.system_one(
            "The build is green and all tests pass.",
            {"done": Noul(instructions="Is the work finished?")},
            model="typesafe/jev-1.14.0",
        )
        assert 0.0 <= pinned.answers_dict()["done"]["noul"] <= 1.0
        # Jev has no zero-data-retention upstream.
        with pytest.raises(ProviderError) as info:
            await p.system_one("x", {"q": Noul(instructions="Is x?")}, zdr=True)
        assert info.value.error_code == "cmd_zdr_no_providers"
    finally:
        await p.close()
