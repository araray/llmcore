"""Run the real Darwin cycle against a host-owned native effect catalog."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from llmcore.agents.cognitive.hosted_advice import AdviceModelRefused
from llmcore.agents.cognitive.hosted_tools import (
    HostedToolDeferred,
    HostedToolModelReply,
    describe_hosted_darwin_tools,
    run_hosted_darwin_tools,
)
from llmcore.models import Tool, ToolCall, ToolResult

RUN_ID = "4fdf09c43ab14021b756a9819ddfd370"
READER = Tool(name="read_receipt", description="Read the assigned receipt", parameters={
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
})
PROPOSAL = ToolCall(id="native-call-1", name=READER.name, arguments={"path": "assigned.json"})


class Prompts:
    def get_template(self, name):
        return SimpleNamespace(active_version=SimpleNamespace(content_hash=name))

    def render_messages(self, name, values):
        return [{"role": "system", "content": name},
                {"role": "user", "content": json.dumps(values, default=str)}]


async def run(model, effect, **overrides):
    registry = Prompts()
    admission = {
        "registry": registry, "descriptor": describe_hosted_darwin_tools(registry), "run_id": RUN_ID,
        "question": "Check the assigned receipt and report the observed value.", "context": "Only assigned.json is admitted.",
        "provider": "direct", "model": "example", "tools": (READER,), "max_iterations": 4,
        "max_model_attempts": 8, "max_tool_attempts": 2, "planning_mode": "first",
        "request_model": model, "request_tool": effect,
    }
    return await run_hosted_darwin_tools(**(admission | overrides))


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_error", [False, True])
async def test_act_loads_scope_and_reuses_the_settled_effect_on_internal_retry(tool_error):
    requests = []
    effects = []
    feedback = "Receipt value equals 23." if not tool_error else "Assigned file could not be opened."

    async def model(request):
        requests.append(request)
        assert request.request_id == f"{RUN_ID}/model/{len(requests)}"
        if request.operation == "cognitive.plan":
            assert request.tools == ()
            return HostedToolModelReply("Plan:\n1. Inspect the assigned receipt.")
        if request.operation == "cognitive.reflect":
            assert request.tools == ()
            return HostedToolModelReply("Status: On track. Continue to report the observed result.")
        assert request.operation in ("cognitive.think", "cognitive.finalize")
        if not effects:
            assert request.tools == (READER,)
            assert request.messages[0].content == "native_thinking_prompt"
            assert "Only assigned.json is admitted." in request.messages[-1].content
            return HostedToolModelReply("", 21, 5, (PROPOSAL,))
        assert any(feedback in message.content for message in request.messages)
        return HostedToolModelReply(f"Final Answer: {feedback}")

    async def tool(request):
        effects.append(request)
        assert request.model_request_id == f"{RUN_ID}/model/2"
        assert request.provider_call_id == PROPOSAL.id
        assert request.call.id == f"{RUN_ID}/tool/2"
        assert request.call.arguments == PROPOSAL.arguments
        # The callback's copy cannot rewrite the pending intent.
        request.call.arguments["path"] = "other.json"
        return ToolResult(tool_call_id=request.call.id, content=feedback, is_error=tool_error)

    result = await run(model, tool)
    assert result.status == "returned" and result.response == feedback
    assert result.tool_requests == len(effects) == 1
    assert result.model_requests == len(requests)
    assert result.pending_effect is None
    assert PROPOSAL.arguments == {"path": "assigned.json"}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["approval_pending", "effect_unconfirmed", "exception", "wrong_receipt"])
async def test_a_deferred_or_uncertain_effect_stops_before_reflection_or_finalize(case):
    phases = []

    async def model(request):
        phases.append(request.operation)
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Read the assigned receipt.")
        return HostedToolModelReply("", tool_calls=(PROPOSAL,))

    async def tool(request):
        if case == "exception":
            raise OSError("fixture lost the effect outcome")
        if case == "wrong_receipt":
            return ToolResult(tool_call_id="another-receipt", content="unrelated output")
        raise HostedToolDeferred(case)

    result = await run(model, tool)
    assert result.status == ("approval_pending" if case == "approval_pending" else "effect_unconfirmed")
    assert result.response == "" and result.tool_requests == 1
    assert result.model_requests == 2 and phases == ["cognitive.plan", "cognitive.think"]
    assert result.pending_effect.call.id == f"{RUN_ID}/tool/2"
    assert result.pending_effect.call.arguments == PROPOSAL.arguments


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "expected", "calls"), [
    ("outside_catalog", "unadmitted_tool_call", 2),
    ("text_action", "unadmitted_tool_call", 2),
    ("plan_action", "unadmitted_tool_call", 1),
    ("multiple", "unsupported_tool_batch", 2),
    ("budget", "budget_denied", 1),
])
async def test_only_one_native_proposal_from_the_offered_catalog_reaches_act(case, expected, calls):
    async def model(request):
        if case == "budget":
            raise AdviceModelRefused("budget_denied")
        if request.operation == "cognitive.plan":
            assert not request.tools
            return (HostedToolModelReply("", tool_calls=(PROPOSAL,)) if case == "plan_action"
                    else HostedToolModelReply("Plan:\n1. Check the admitted file."))
        if case == "outside_catalog":
            return HostedToolModelReply("", tool_calls=(PROPOSAL.model_copy(update={"name": "other_tool"}),))
        if case == "text_action":
            return HostedToolModelReply('Thought: Read the assigned receipt.\nAction: read_receipt\nAction Input: {"path":"assigned.json"}')
        return HostedToolModelReply("", tool_calls=(PROPOSAL, PROPOSAL))

    async def tool(_request):
        pytest.fail("Unadmitted tool proposals must never reach the host effect callback")

    result = await run(model, tool)
    assert (result.status, result.model_requests, result.tool_requests) == (expected, calls, 0)


@pytest.mark.asyncio
async def test_cancellation_unwinds_the_cycle_without_reinvoking_the_host():
    phases = []

    async def model(request):
        phases.append(request.operation)
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Read the assigned receipt.")
        return HostedToolModelReply("", tool_calls=(PROPOSAL,))

    async def tool(_request):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run(model, tool)
    assert phases == ["cognitive.plan", "cognitive.think"]


@pytest.mark.asyncio
async def test_read_after_write_gets_a_fresh_effect_coordinate_when_the_arguments_match():
    writer = Tool(name="write_receipt", description="Update the admitted receipt", parameters={"type": "object"})
    write = ToolCall(id=PROPOSAL.id, name=writer.name, arguments={"path": "assigned.json", "stage": "ready"})
    stage = "pending"
    effects = []
    proposal_sequence = iter((PROPOSAL, write, PROPOSAL))

    async def model(request):
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Read, update, then verify the assigned receipt.")
        if request.operation == "cognitive.reflect":
            return HostedToolModelReply("Status: On track. Continue with the plan.")
        assert request.operation == "cognitive.think" and request.tools == (READER, writer)
        next_proposal = next(proposal_sequence, None)
        if next_proposal is not None:
            return HostedToolModelReply("", tool_calls=(next_proposal,))
        assert "Verified stage ready" in request.messages[-1].content
        return HostedToolModelReply("Final Answer: Verified stage ready.")

    async def tool(request):
        nonlocal stage
        call = request.call
        effects.append(request)
        if call.name == writer.name:
            stage = call.arguments["stage"]
        message = "Write completed" if call.name == writer.name else f"Verified stage {stage}"
        return ToolResult(tool_call_id=call.id, content=message)

    result = await run(model, tool, tools=(READER, writer), max_iterations=6, max_model_attempts=12, max_tool_attempts=3)
    assert result.status == "returned" and result.response == "Verified stage ready."
    assert [effect.call.name for effect in effects] == [READER.name, writer.name, READER.name]
    assert effects[0].call.arguments == effects[2].call.arguments
    assert {effect.provider_call_id for effect in effects} == {PROPOSAL.id}
    assert len({effect.call.id for effect in effects}) == result.tool_requests == 3
