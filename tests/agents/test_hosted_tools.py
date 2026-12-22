"""Run the real Darwin cycle against a host-owned native effect catalog."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from llmcore.agents.cognitive.hosted_advice import AdviceModelRefused
from llmcore.agents.cognitive.hosted_replay import (
    HostedPhaseReceipt,
    HostedProposalRejection,
    HostedReplay,
)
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
@pytest.mark.parametrize("reuse_fails", [False, True])
async def test_reused_batch_position_keeps_the_native_order_and_budget_on_replay(reuse_fails):
    cached = PROPOSAL.model_copy(update={"id": "cached"})
    fresh = PROPOSAL.model_copy(update={"id": "fresh", "arguments": {"path": "later.json"}})
    rows, events = [], []
    policy = {"max_calls_per_reply": 2, "finalize_on_tool_limit": True}
    options = {
        "descriptor": describe_hosted_darwin_tools(Prompts(), replayable=True, **policy),
        "max_tool_attempts": 1, "planning_mode": "on_failure", **policy,
    }

    async def model(request):
        if request.ordinal == 1:
            assert request.budget.tool_positions == 1
            return HostedToolModelReply("", 4, 2, (cached, fresh), reused_call_ids=("cached",))
        assert request.operation == "cognitive.finalize" and request.budget.tool_positions == 0
        assert "saved source" in request.messages[-1].content
        raise AdviceModelRefused("interrupted")

    async def save(receipt):
        rows.append(HostedPhaseReceipt.model_validate_json(receipt.model_dump_json()))

    async def reuse(request):
        events.append(("reuse", request.provider_call_id, request.call.id))
        return ToolResult(tool_call_id=request.call.id, content="saved source", is_error=reuse_fails)

    async def effect(request):
        events.append(("fresh", request.provider_call_id, request.call.id))
        return ToolResult(tool_call_id=request.call.id, content="fresh source", is_error=False)

    async def skipped(request, blocker):
        assert blocker == events[-1][2]
        events.append(("skipped", request.provider_call_id, request.call.id))

    first = await run(model, effect, replay=HostedReplay(save, record_skipped=skipped, reuse_effect=reuse), **options)
    assert first.status == "interrupted" and first.tool_requests == int(not reuse_fails)
    assert len(rows) == 1 and rows[0].reused_call_ids == ("cached",)
    assert [(verb, call) for verb, call, _ in events] == [
        ("reuse", "cached"), ("skipped" if reuse_fails else "fresh", "fresh"),
    ]
    original = events[:]
    events.clear()

    async def resume(request):
        assert request.ordinal == 2 and request.budget.tool_positions == 0
        assert "saved source" in request.messages[-1].content
        return HostedToolModelReply("Final Answer: Evidence observed.", 4, 2)

    resumed = await run(resume, effect, replay=HostedReplay(
        save, tuple(rows), effect, record_skipped=skipped, reuse_effect=reuse,
    ), **options)
    assert resumed.status == "returned" and resumed.tool_requests == first.tool_requests
    assert events == original


@pytest.mark.asyncio
async def test_reused_position_requires_explicit_host_support():
    async def model(_request):
        return HostedToolModelReply("", 4, 2, (PROPOSAL,), reused_call_ids=(PROPOSAL.id,))

    async def unexpected(_event):
        pytest.fail("An unsupported reuse must not save or dispatch a tool")

    descriptor = describe_hosted_darwin_tools(Prompts(), replayable=True)
    result = await run(model, unexpected, descriptor=descriptor, replay=HostedReplay(unexpected),
                       planning_mode="on_failure")
    assert result.status == "invalid_model_reply" and result.tool_requests == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("proved", [False, True])
async def test_rejected_single_tool_position_keeps_its_bounded_retry_on_replay(proved, direct):
    rows, proofs, effects, resumed_requests = [], [], [], []
    policy = {"finalize_on_tool_limit": True}
    options = {
        "descriptor": describe_hosted_darwin_tools(Prompts(), replayable=True, **policy),
        "max_tool_attempts": 1, "planning_mode": "on_failure", **policy,
    }

    async def save(receipt):
        rows.append(receipt)

    async def effect(request):
        effects.append(request.call.id)
        return ToolResult(tool_call_id=request.call.id, content="Rejected before acting.", is_error=True)

    def no_effect(request):
        proofs.append(request.call.id)
        return proved

    async def interrupt(request):
        if request.ordinal == 1:
            assert request.budget.tool_positions == 1
            return HostedToolModelReply("", 4, 2, (PROPOSAL,))
        expected = ("cognitive.think" if direct else "cognitive.reflect") if proved else "cognitive.finalize"
        assert request.operation == expected
        assert request.budget.tool_positions == int(proved)
        raise AdviceModelRefused("interrupted")

    retry = {"max_rejected_tool_retries": 1, "retry_rejected_tool": no_effect, "direct_rejected_tool_retry": direct}
    first = await run(interrupt, effect, replay=HostedReplay(save, **retry), **options)
    assert first.status == "interrupted" and effects == proofs and len(proofs) == 1
    [initial_effect] = effects
    proofs.clear()
    effects.clear()

    async def resume(request):
        resumed_requests.append((request.ordinal, request.operation, request.budget.tool_positions))
        if proved and request.operation == "cognitive.reflect":
            assert not direct and request.budget.tool_positions == 1
            return HostedToolModelReply("Evaluation: Correct the rejection.\nProgress: 20%\nStep_Completed: no", 4, 2)
        if proved and request.operation == "cognitive.plan":
            assert not direct and request.budget.tool_positions == 1
            return HostedToolModelReply("Plan:\n1. Correct the rejected proposal.\nReasoning:\nThe position is still open.", 4, 2)
        if proved and request.operation == "cognitive.think":
            assert request.budget.tool_positions == 1
            later = PROPOSAL.model_copy(update={"id": "second-rejection", "arguments": {"path": "another.json"}})
            return HostedToolModelReply("", 4, 2, (later,))
        assert request.operation == "cognitive.finalize" and request.budget.tool_positions == 0
        return HostedToolModelReply("Final Answer: Rejection persisted.", 4, 2)

    resumed = await run(resume, effect, replay=HostedReplay(save, tuple(rows), effect, **retry), **options)
    assert resumed.status == "returned" and resumed.tool_requests == (2 if proved else 1), resumed_requests
    assert proofs == [initial_effect] and effects[0] == initial_effect


@pytest.mark.asyncio
async def test_direct_tool_retry_preserves_normal_phases_after_the_next_failure():
    operations, effects = [], []
    descriptor = describe_hosted_darwin_tools(Prompts(), replayable=True, reflection_mode="on_failure")

    async def model(request):
        operations.append((request.operation, request.budget.tool_positions))
        if request.ordinal == 1:
            return HostedToolModelReply("", 4, 2, (PROPOSAL,))
        if request.ordinal == 2:
            assert request.operation == "cognitive.think"
            assert "Rejected before acting" in request.messages[-1].content
            proposed = PROPOSAL.model_copy(update={"id": "repair", "arguments": {"path": "another.json"}})
            return HostedToolModelReply("", 4, 2, (proposed,))
        if request.operation == "cognitive.reflect":
            return HostedToolModelReply("Evaluation: Inspect the second failure.\nProgress: 20%\nStep_Completed: no", 4, 2)
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Report the second failure.\nReasoning:\nThe budget applies.", 4, 2)
        return HostedToolModelReply("Final Answer: The second effect failed.", 4, 2)

    async def save(_receipt):
        pass

    async def effect(request):
        effects.append(request.provider_call_id)
        result = "Rejected before acting" if request.provider_call_id == PROPOSAL.id else "Could not confirm the effect"
        return ToolResult(tool_call_id=request.call.id, content=result, is_error=True)

    result = await run(model, effect, descriptor=descriptor, planning_mode="on_failure", reflection_mode="on_failure",
                       max_iterations=6, replay=HostedReplay(
                           save, max_rejected_tool_retries=1, retry_rejected_tool=lambda _request: True,
                           direct_rejected_tool_retry=True,
                       ))
    assert result.status == "returned" and effects == [PROPOSAL.id, "repair"]
    assert operations == [("cognitive.think", 2), ("cognitive.think", 2), ("cognitive.reflect", 1),
                          ("cognitive.plan", 1), ("cognitive.think", 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("last_effect_failed", [False, True])
async def test_native_tool_limit_finalization_replays_the_settled_last_effect(last_effect_failed):
    rows, effects, requests = [], [], []
    policy = {"finalize_on_tool_limit": True, "reflection_mode": "always", "require_final_answer": True}
    observed = "Recorded check failed" if last_effect_failed else "Recorded check passed"
    options = {
        "descriptor": describe_hosted_darwin_tools(Prompts(), replayable=True, **policy),
        "max_tool_attempts": 1, "max_model_attempts": 2, "planning_mode": "on_failure", **policy,
    }

    async def model(request):
        requests.append(request)
        if request.ordinal == 1:
            return HostedToolModelReply("", 4, 2, (PROPOSAL,))
        raise AdviceModelRefused("interrupted")

    async def effect(request):
        effects.append(request)
        return ToolResult(tool_call_id=request.call.id, content=observed, is_error=last_effect_failed)

    async def save(receipt):
        rows.append(receipt)

    interrupted = await run(model, effect, replay=HostedReplay(save), **options)
    assert interrupted.status == "interrupted"
    assert interrupted.termination_reason == "tool_attempt_limit"
    assert len(effects) == len(rows) == 1
    assert requests[0].budget.tool_positions == 1 and requests[0].budget.later_model_requests == 1
    final_request = requests[-1]
    assert final_request.operation == "cognitive.finalize"
    assert not final_request.tools and final_request.ordinal == 2
    assert final_request.budget.tool_positions == 0 and final_request.budget.later_model_requests == 0
    assert observed in final_request.messages[-1].content
    assert "tool_attempt_limit" in final_request.messages[-1].content

    async def resume(request):
        assert request.input_sha256 == final_request.input_sha256 and not request.tools
        assert request.budget == final_request.budget
        return HostedToolModelReply(f"Final Answer: {observed}.", 5, 3)

    async def reconcile(request):
        assert request == effects[0]
        return ToolResult(tool_call_id=request.call.id, content=observed, is_error=last_effect_failed)

    async def unexpected(*_):
        pytest.fail("No new tool positions remain after the settled effect")

    result = await run(resume, unexpected, replay=HostedReplay(save, tuple(rows), reconcile), **options)
    assert result.status == "returned" and result.termination_reason == "tool_attempt_limit"
    assert result.response == f"{observed}."
    assert result.model_requests == 2 and result.tool_requests == 1 and len(rows) == 2

    def verify_replay(receipt):
        pytest.fail("The final report already has a durable receipt")

    replayed = await run(unexpected, unexpected, replay=HostedReplay(verify_replay, tuple(rows), reconcile), **options)
    assert replayed == result


@pytest.mark.asyncio
@pytest.mark.parametrize("return_to_host", [False, True])
async def test_host_handoff_reuses_the_last_effect_and_preserves_a_saved_synthesis(return_to_host):
    policy = {"finalize_on_tool_limit": True, "allow_host_handoff": True}
    rows, calls, limits = [], [], []

    async def model(request):
        calls.append(request.operation)
        if request.ordinal == 1:
            return HostedToolModelReply("", 4, 2, (PROPOSAL,))
        assert request.operation == "cognitive.finalize"
        return HostedToolModelReply("Final Answer: Observed the recorded result.", 5, 2)

    async def effect(request):
        return ToolResult(tool_call_id=request.call.id, content="Recorded result")

    async def save(receipt):
        rows.append(receipt)

    async def handoff(limit):
        limits.append(limit)
        assert limit.model_request_id == f"{RUN_ID}/model/1"
        assert limit.effect_ids == (f"{RUN_ID}/tool/1",)
        assert limit.later_model_requests == 1
        return return_to_host

    options = {
        "descriptor": describe_hosted_darwin_tools(Prompts(), replayable=True, **policy),
        "max_tool_attempts": 1, "max_model_attempts": 2, "planning_mode": "on_failure", **policy,
    }
    initial = await run(model, effect, replay=HostedReplay(save), request_handoff=handoff, **options)
    assert len(limits) == 1
    assert initial.status == ("host_handoff" if return_to_host else "returned")
    assert initial.host_handoff == (limits[0] if return_to_host else None)
    assert calls == (["cognitive.think"] if return_to_host else ["cognitive.think", "cognitive.finalize"])

    async def unexpected(*_):
        pytest.fail("The recorded requests and effects must not be dispatched again")

    replayed = await run(
        unexpected, unexpected, replay=HostedReplay(unexpected, tuple(rows), effect),
        request_handoff=handoff if return_to_host else unexpected, **options,
    )
    assert replayed == initial
    assert len(limits) == (2 if return_to_host else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("effect_settled", [False, True])
async def test_tool_limit_report_needs_settled_evidence_and_remaining_model_capacity(effect_settled):
    rows, phases = [], []
    policy = {"finalize_on_tool_limit": True, "reflection_mode": "on_failure"}

    async def model(request):
        phases.append(request.operation)
        return HostedToolModelReply("", 4, 2, (PROPOSAL,))

    async def effect(request):
        if not effect_settled:
            raise HostedToolDeferred("approval_pending")
        return ToolResult(tool_call_id=request.call.id, content="Recorded check passed")

    async def save(receipt):
        rows.append(receipt)

    result = await run(
        model, effect, descriptor=describe_hosted_darwin_tools(Prompts(), replayable=True, **policy),
        replay=HostedReplay(save), max_tool_attempts=1, max_model_attempts=1, planning_mode="on_failure", **policy,
    )
    assert result.status == ("model_attempt_limit" if effect_settled else "approval_pending")
    assert (result.pending_effect is None) == effect_settled
    assert not result.response and phases == ["cognitive.think"] and len(rows) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("narrow", "status"), [
    (False, "invalid_tool_arguments"), (True, "invalid_tool_arguments"), (False, "required_edit_pending"),
], ids=["full-catalog", "scoped-correction", "required-edit"])
async def test_hosted_proposal_repair_reopens_without_resending_rejected_model_request(narrow, status):
    rejection = HostedProposalRejection(
        status=status, detail="The host requires a corrected proposal before dispatch.",
        allowed_tools=(READER.name,) if narrow else (),
    )
    tools = (READER, READER.model_copy(update={"name": "another_reader"}))
    correction_tools = tools[:1] if narrow else tools
    receipts, proposals, effects = [], [], []
    policy = {"max_proposal_repairs": 2, "reflection_mode": "on_failure", "require_final_answer": True}
    descriptor = describe_hosted_darwin_tools(Prompts(), replayable=True, **policy)
    options = {"planning_mode": "on_failure", "descriptor": descriptor, "tools": tools, **policy}

    async def model(request):
        proposals.append(request)
        if request.ordinal == 1:
            assert request.tools == tools
            return HostedToolModelReply("", 20, 5, proposal_rejection=rejection)
        assert request.repair_of == 1 and rejection.detail in request.messages[-1].content
        assert request.tools == correction_tools
        raise AdviceModelRefused("interrupted")

    async def effect(request):
        effects.append(request)
        return ToolResult(tool_call_id=request.call.id, content="Receipt value 23")

    async def save(receipt):
        receipts.append(receipt)

    stopped = await run(model, effect, replay=HostedReplay(save), **options)
    assert stopped.status == "interrupted"
    assert len(receipts) == 1 and receipts[0].proposal_rejection == rejection
    assert ("allowed_tools" in receipts[0].model_dump()["proposal_rejection"]) is narrow
    assert not receipts[0].tool_calls and not receipts[0].text and not effects

    async def resumed(request):
        if not effects:
            assert request.ordinal == 2 and request.repair_of == 1
            assert request.tools == correction_tools
            assert request.input_sha256 == proposals[-1].input_sha256
            return HostedToolModelReply("", tool_calls=(PROPOSAL,))
        assert request.ordinal == 3 and request.repair_of is None
        assert request.tools == tools
        assert "Receipt value 23" in request.messages[-1].content
        return HostedToolModelReply("Final Answer: Receipt value 23.")

    result = await run(resumed, effect, replay=HostedReplay(save, tuple(receipts), effect), **options)
    assert result.status == "returned"
    assert result.model_requests == 3 and result.tool_requests == 1
    assert len(receipts) == 3 and [item.call.id for item in effects] == [f"{RUN_ID}/tool/2"]


@pytest.mark.asyncio
async def test_hosted_proposal_correction_cannot_add_tools():
    policy = {"max_proposal_repairs": 2}

    async def model(request):
        assert request.tools == (READER,)
        return HostedToolModelReply("", proposal_rejection=HostedProposalRejection(
            status="invalid_tool_arguments", detail="Correct the path.", allowed_tools=("unadmitted",),
        ))

    async def unexpected(*args):
        pytest.fail("The widened correction must not be admitted")

    result = await run(
        model, unexpected, descriptor=describe_hosted_darwin_tools(Prompts(), replayable=True, **policy),
        planning_mode="on_failure", replay=HostedReplay(unexpected), **policy,
    )
    assert result.status == "unadmitted_tool_catalog" and result.model_requests == 1


@pytest.mark.asyncio
async def test_host_selects_the_next_tool_catalog_before_a_replayable_request():
    writer = READER.model_copy(update={"name": "write_receipt"})
    tools = (READER, writer)
    receipts, effects, replayed, scopes = [], [], [], []
    policy = {
        "reflection_mode": "on_failure", "require_final_answer": True, "finalize_on_tool_limit": True,
    }
    options = {
        **policy, "planning_mode": "on_failure", "tools": tools,
        "descriptor": describe_hosted_darwin_tools(Prompts(), replayable=True, **policy),
    }

    def select(ordinal, budget, names):
        scopes.append((ordinal, budget.tool_positions, names))
        return (writer.name,) if budget.tool_positions == 1 else names

    async def model(request):
        if request.ordinal == 1:
            assert request.tools == tools
            return HostedToolModelReply("", tool_calls=(PROPOSAL,))
        if request.ordinal == 2:
            assert request.tools == (writer,) and request.repair_of is None
            action = PROPOSAL.model_copy(update={"name": writer.name})
            return HostedToolModelReply("", tool_calls=(action,))
        assert request.operation == "cognitive.finalize" and not request.tools
        return HostedToolModelReply("Final Answer: Updated the receipt.")

    async def effect(request):
        effects.append(request)
        return ToolResult(tool_call_id=request.call.id, content="Settled original receipt")

    async def save(receipt):
        receipts.append(receipt)

    async def reconcile(request):
        replayed.append(request)
        return ToolResult(tool_call_id=request.call.id, content="Settled original receipt")

    async def unexpected(*_):
        pytest.fail("A settled model request or effect must not be resent")

    first = await run(model, effect, replay=HostedReplay(save), select_tool_names=select, **options)
    assert first.status == "returned" and first.model_requests == 3 and first.tool_requests == 2
    assert [request.call.name for request in effects] == [READER.name, writer.name]
    assert scopes == [(1, 2, (READER.name, writer.name)), (2, 1, (READER.name, writer.name))]

    replay = HostedReplay(unexpected, tuple(receipts), reconcile)
    assert await run(unexpected, unexpected, replay=replay, select_tool_names=select, **options) == first
    assert replayed == effects

    replayed.clear()
    changed = await run(unexpected, unexpected, replay=replay, select_tool_names=lambda *args: args[-1], **options)
    assert changed.status == "replay_changed"
    assert replayed == effects[:1]


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", [("unadmitted",), (READER.name, READER.name), [READER.name]])
async def test_invalid_host_tool_selection_stops_before_model_dispatch(selection):
    async def unexpected(*_):
        pytest.fail("The invalid catalog must not be dispatched")

    result = await run(
        unexpected, unexpected, planning_mode="on_failure", select_tool_names=lambda *_: selection,
    )
    assert result.status == "unadmitted_tool_catalog"
    assert result.model_requests == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("change_issue,repair_limit,expected_requests", [(False, 3, 2), (True, 2, 3)])
async def test_hosted_proposal_repair_stops_on_repeat_or_global_limit(change_issue, repair_limit, expected_requests):
    receipts = []
    policy = {"max_proposal_repairs": repair_limit, "max_calls_per_reply": 2}
    descriptor = describe_hosted_darwin_tools(Prompts(), replayable=True, **policy)

    async def model(request):
        if request.ordinal == 1:
            return HostedToolModelReply("", tool_calls=(PROPOSAL, PROPOSAL))
        if change_issue:
            return HostedToolModelReply("", proposal_rejection=HostedProposalRejection(
                status="invalid_tool_arguments", detail=f"Use the schema for call {request.ordinal}.",
            ))
        return HostedToolModelReply("", tool_calls=(PROPOSAL, PROPOSAL))

    async def no_effect(*args):
        pytest.fail("A rejected group attempted an effect")

    async def save(receipt):
        receipts.append(receipt)

    result = await run(
        model, no_effect, descriptor=descriptor, planning_mode="on_failure", **policy,
        replay=HostedReplay(save, record_skipped=no_effect),
    )
    assert result.status == ("invalid_tool_arguments" if change_issue else "unadmitted_tool_call")
    assert result.model_requests == len(receipts) == expected_requests and result.tool_requests == 0
    assert all(row.proposal_rejection and not row.tool_calls and not row.text for row in receipts)


@pytest.mark.asyncio
async def test_hosted_proposal_repair_limit_survives_a_successful_effect():
    receipts, effects = [], []
    descriptor = describe_hosted_darwin_tools(
        Prompts(), replayable=True, max_proposal_repairs=1, reflection_mode="on_failure",
    )

    async def model(request):
        if request.ordinal == 2:
            assert request.repair_of == 1
            return HostedToolModelReply("", tool_calls=(PROPOSAL,))
        assert request.repair_of is None
        issue = HostedProposalRejection(
            status="invalid_tool_arguments", detail=f"Use the observed revision for proposal {request.ordinal}.",
        )
        return HostedToolModelReply("", proposal_rejection=issue)

    async def save(receipt):
        receipts.append(receipt)

    async def effect(request):
        effects.append(request)
        return ToolResult(tool_call_id=request.call.id, content="Observed revision 23")

    result = await run(
        model, effect, descriptor=descriptor, planning_mode="on_failure", max_proposal_repairs=1,
        replay=HostedReplay(save), reflection_mode="on_failure",
    )
    assert result.status == "invalid_tool_arguments"
    assert result.model_requests == len(receipts) == 3
    assert result.tool_requests == len(effects) == 1
    assert [row.proposal_rejection is not None for row in receipts] == [True, False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize(("retry_excerpt", "keep_tail"), [(None, False), (48, False), (64, True)])
async def test_native_history_limits_are_projected_and_pin_replay(retry_excerpt, keep_tail):
    rows, phases, effects = [], [], []
    limits = {"iterations": 1, "excerpt_chars": 96, "finalize_iterations": 2, "finalize_excerpt_chars": 240}
    if retry_excerpt is not None:
        limits["retry_excerpt_chars"] = retry_excerpt
    feedback = "Observed assigned value " + ("x" * 120) + " explicit ending"

    async def model(request):
        phases.append(request.operation)
        prompt = json.loads(request.messages[-1].content)
        assert prompt["goal"] == "Check the assigned receipt and report the observed value."
        if effects:
            history = json.loads(prompt["history"])["recent_iterations"]
            if request.operation == "cognitive.finalize":
                assert len(history) == 2
                assert all(row["tool_result"]["content"] == feedback for row in history)
                shortened = json.loads(request.reduced_history_prompt)
                retained = json.loads(shortened.pop("history"))
                if retry_excerpt is None:
                    assert retained == {"recent_iterations": history[-1:], "older_iterations_omitted": 1}
                else:
                    assert retained["older_iterations_omitted"] == 1
                    [row] = retained["recent_iterations"]
                    assert_excerpt(row["tool_result"]["content"], feedback)
                    assert row["tool_result"]["truncated"] is True
                    assert row["tool_result"]["tool_call_id"] == history[-1]["tool_result"]["tool_call_id"]
                assert shortened == {key: value for key, value in prompt.items() if key != "history"}
                return HostedToolModelReply("Final Answer: The evidence was reviewed.")
            assert len(history) == 1
            assert len(history[0]["tool_result"]["content"]) <= 96
            assert history[0]["tool_result"]["truncated"] is True
            if retry_excerpt is not None:
                retry = json.loads(request.reduced_history_prompt)
                retained = json.loads(retry["history"])
                assert retained["older_iterations_omitted"] == 0
                [row] = retained["recent_iterations"]
                assert_excerpt(row["tool_result"]["content"], history[0]["tool_result"]["content"])
                assert row["action"] == history[0]["action"]
                return HostedToolModelReply("", tool_calls=(PROPOSAL,))
        assert request.reduced_history_prompt is None
        return HostedToolModelReply("", tool_calls=(PROPOSAL,))

    async def effect(request):
        effects.append(request)
        return ToolResult(tool_call_id=request.call.id, content=feedback)

    async def save(receipt):
        rows.append(receipt)

    async def reconcile(request):
        return ToolResult(tool_call_id=request.call.id, content=feedback)

    def assert_excerpt(content, rendered):
        if keep_tail:
            assert len(content) == retry_excerpt
            head, marker, tail = content.partition("\n[... omitted ...]\n")
            assert marker and head and tail
            assert rendered.startswith(head) and rendered.endswith(tail)
            assert content.endswith(" explicit ending") if rendered == feedback else " explicit ending" not in content
        else:
            assert content == feedback[:retry_excerpt]

    policy = {
        "require_final_answer": True, "reflection_mode": "on_failure", "history_limits": limits,
        "retry_history_iterations": 1,
        "retry_excerpt_keep_tail": keep_tail,
    }
    descriptor = describe_hosted_darwin_tools(Prompts(), replayable=True, **policy)
    assert descriptor.get("retry_excerpt_keep_tail", False) is keep_tail
    options = {"descriptor": descriptor, "max_iterations": 3, "planning_mode": "on_failure", **policy}
    result = await run(model, effect, replay=HostedReplay(save), **options)
    assert result.status == "returned"
    assert phases == ["cognitive.think", "cognitive.think", "cognitive.finalize"]
    replay = HostedReplay(save, tuple(rows), reconcile)
    reopened = await run(model, effect, replay=replay, **options)
    assert reopened == result
    assert len(phases) == len(rows) == 3 and len(effects) == 2
    changed = {**policy, "history_limits": {**limits, "iterations": 2}}
    result = await run(model, effect, replay=replay, **{
        **options, **changed, "descriptor": describe_hosted_darwin_tools(Prompts(), replayable=True, **changed),
    })
    assert result.status == "replay_changed"


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [False, True], ids=["synchronous", "async-preparation"])
async def test_hosted_history_result_projection_replays_without_rewriting_effects(prepared):
    old = "the original tool output"
    retained = "the projected historical output"
    phases, effects = [], []
    prepared_ordinal = None

    async def prepare(ordinal):
        nonlocal prepared_ordinal
        await asyncio.sleep(0)
        prepared_ordinal = ordinal

    async def model(request):
        if request.ordinal == 1:
            return HostedToolModelReply("", tool_calls=(PROPOSAL,))
        topic = json.loads(request.messages[-1].content)
        [row] = json.loads(topic["history"])["recent_iterations"]
        assert row["tool_result"]["content"] == retained
        assert old not in request.messages[-1].content
        assert "Current context is limited to assigned.json." in topic["context"]
        return HostedToolModelReply("Final Answer: I checked the current receipt.")

    async def effect(request):
        result = ToolResult(tool_call_id=request.call.id, content=old)
        effects.append(result)
        return result

    async def save(phase):
        phases.append(phase)

    async def reconcile(request):
        assert request.call.id == effects[0].tool_call_id
        return effects[0]

    def project(ordinal, name, result):
        assert ordinal == 2 and name == READER.name
        assert result == effects[0] and result.content == old
        if prepared:
            assert prepared_ordinal == ordinal
        return retained

    def project_context(ordinal, field, text):
        if ordinal > 1 and field == "context":
            return text.replace("Only assigned.json is admitted.", "Current context is limited to assigned.json.")
        return None

    descriptor = describe_hosted_darwin_tools(Prompts(), replayable=True, project_history_results=True,
                                              project_history_context=True, reflection_mode="on_failure",
                                              prepare_history_results=prepared)
    options = {"descriptor": descriptor, "reflection_mode": "on_failure", "planning_mode": "on_failure",
               "project_history_result": project, "project_history_context": project_context}
    if prepared:
        options["prepare_history_results"] = prepare
    completed = await run(model, effect, replay=HostedReplay(save), **options)
    assert completed.status == "returned" and len(phases) == 2
    replay = HostedReplay(save, tuple(phases), reconcile)
    prepared_ordinal = None
    assert (await run(model, effect, replay=replay, **options)).response == completed.response
    assert len(effects) == 1 and effects[0].content == old
    changed = await run(model, effect, replay=replay, **{**options, "project_history_result": lambda *_: "different"})
    assert changed.status == "replay_changed"


@pytest.mark.parametrize("limits", [{"iterations": 0}, {"excerpt_chars": True}, {"unknown": 2}, [1]])
def test_native_history_limits_reject_invalid_options(limits):
    with pytest.raises(ValueError, match="history limits"):
        describe_hosted_darwin_tools(Prompts(), history_limits=limits)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_text", "expected_status"),
    [
        ("# Final Report\n\nThe saved value is 23.", "returned"),
        ("# Final Answer: Verification Summary\n\nThe saved value is 23.", "returned"),
        ("Thought: The private value might be 23.\n# Final Report\nThe saved value is 23.", "invalid_model_reply"),
        ("# Final Report", "invalid_model_reply"),
        ("# Final Answer: Verification Summary", "invalid_model_reply"),
    ],
)
async def test_hosted_finalization_can_recover_an_explicit_markdown_report(reply_text, expected_status):
    rows, phases = [], []

    async def model(request):
        phases.append(request.operation)
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Read the receipt.")
        if request.operation == "cognitive.finalize":
            assert not request.tools and "value is 23" in request.messages[-1].content
            return HostedToolModelReply(reply_text)
        return HostedToolModelReply("", tool_calls=(PROPOSAL,))

    async def effect(request):
        return ToolResult(tool_call_id=request.call.id, content="The value is 23.")

    async def save(receipt):
        rows.append(receipt)

    descriptor = describe_hosted_darwin_tools(
        Prompts(), replayable=True, reflection_mode="on_failure", require_final_answer=True,
    )
    result = await run(
        model, effect, descriptor=descriptor, reflection_mode="on_failure",
        require_final_answer=True, max_iterations=2, replay=HostedReplay(save),
    )
    assert result.status == expected_status
    assert phases == ["cognitive.plan", "cognitive.think", "cognitive.finalize"]
    assert result.response == (reply_text if expected_status == "returned" else "")
    assert len(rows) == (3 if expected_status == "returned" else 2)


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
@pytest.mark.parametrize("write_fails", [False, True])
async def test_hosted_native_batch_keeps_each_result_and_skips_the_suffix_on_failure(write_fails):
    writer = Tool(name="write_receipt", description="Update a receipt", parameters={"type": "object"})
    write = ToolCall(id="native-write", name=writer.name, arguments={"value": "ready"})
    reread = PROPOSAL.model_copy(update={"id": "native-reread"})
    proposed = (PROPOSAL, write, reread)
    state = "pending"
    rows, dispatches, skipped = [], [], []

    async def model(request):
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Read, write, and verify.")
        if not rows or request.ordinal == 2:
            assert request.operation == "cognitive.think"
            return HostedToolModelReply("", tool_calls=proposed)
        if request.operation == "cognitive.reflect":
            return HostedToolModelReply("Evaluation: Check the observed outcomes.\nProgress: 20%\nStep_Completed: no")
        history = json.loads(json.loads(request.messages[-1].content)["history"])
        calls = history["recent_iterations"][-1]["tool_result"]["calls"]
        assert [call["provider_call_id"] for call in calls] == [call.id for call in proposed]
        assert [call["effect_id"] for call in calls] == [f"{RUN_ID}/tool/2/{n}" for n in range(1, 4)]
        assert calls[0]["truncated"] and calls[0]["status"] == "succeeded"
        if write_fails:
            assert [c["status"] for c in calls[1:]] == ["failed", "not_dispatched"]
        else:
            assert calls[1]["status"] == "succeeded" and "Verified" in calls[1]["content"]
            assert calls[2]["status"] == "succeeded" and calls[2]["content"] == "ready"
        reduced = json.loads(json.loads(request.reduced_history_prompt)["history"])
        [iteration] = reduced["recent_iterations"]
        retry_calls = iteration["tool_result"]["calls"]
        assert reduced["older_iterations_omitted"] == 0
        assert [(call["provider_call_id"], call["effect_id"], call["status"]) for call in retry_calls] == [
            (call["provider_call_id"], call["effect_id"], call["status"]) for call in calls
        ]
        assert retry_calls[0]["truncated"] is True and len(retry_calls[0]["content"]) == 48
        assert retry_calls[1:] == calls[1:]
        return HostedToolModelReply("Final Answer: The observed outcomes were recorded.")

    async def effect(request):
        nonlocal state
        dispatches.append(request.provider_call_id)
        if request.provider_call_id == PROPOSAL.id:
            return ToolResult(tool_call_id=request.call.id, content="large output\n" * 1000)
        if request.provider_call_id == write.id:
            if not write_fails:
                state = "ready"
            return ToolResult(tool_call_id=request.call.id, content=state, is_error=write_fails)
        return ToolResult(tool_call_id=request.call.id, content=state)

    async def save(receipt):
        rows.append(receipt)

    async def record_skipped(request, blocker):
        skipped.append((request.provider_call_id, blocker))

    async def finish(requests, results):
        assert tuple(request.provider_call_id for request in requests) == tuple(call.id for call in proposed)
        if write_fails:
            assert results[2] is None
            return results
        return (results[0], results[1].model_copy(update={"content": "Verified write"}), results[2])

    policy = {"max_calls_per_reply": 3, "reflection_mode": "on_failure",
              "require_final_answer": True, "compact_context": True,
              "retry_history_iterations": 1, "history_limits": {"retry_excerpt_chars": 144}}
    result = await run(
        model, effect, tools=(READER, writer), max_tool_attempts=3,
        descriptor=describe_hosted_darwin_tools(Prompts(), replayable=True, **policy),
        replay=HostedReplay(save, record_skipped=record_skipped, finish_batch=finish), **policy,
    )
    assert result.status == "returned"
    assert rows[1].tool_calls == proposed
    assert dispatches == ["native-call-1", "native-write"] + ([] if write_fails else ["native-reread"])
    assert skipped == ([("native-reread", f"{RUN_ID}/tool/2/2")] if write_fails else [])
    assert result.tool_requests == len(dispatches)


@pytest.mark.asyncio
@pytest.mark.parametrize("violation", ["outside_catalog", "duplicate_id", "effect_cap"])
async def test_invalid_native_batch_is_rejected_before_saving_or_dispatching_any_effect(violation):
    rows = []
    other = PROPOSAL.model_copy(update={"id": "native-other"})
    if violation == "outside_catalog":
        other = other.model_copy(update={"name": "outside_catalog"})
    elif violation == "duplicate_id":
        other = PROPOSAL

    async def model(request):
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Review the receipt.")
        return HostedToolModelReply("", tool_calls=(PROPOSAL, other))

    async def save(receipt):
        rows.append(receipt)

    async def unexpected(*_):
        pytest.fail("An invalid native batch cannot call the effect or skip handlers")

    result = await run(
        model, unexpected, max_calls_per_reply=2, max_tool_attempts=1 if violation == "effect_cap" else 3,
        descriptor=describe_hosted_darwin_tools(Prompts(), replayable=True, max_calls_per_reply=2),
        replay=HostedReplay(save, record_skipped=unexpected),
    )
    assert result.status == ("tool_attempt_limit" if violation == "effect_cap" else "unadmitted_tool_call")
    assert result.tool_requests == 0 and len(rows) == 1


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


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_error", [False, True])
@pytest.mark.parametrize("mode", ["on_action", "on_failure"])
@pytest.mark.parametrize("reflect_initial_context", [False, True])
async def test_hosted_reflection_policy_requires_and_replays_an_evidence_bearing_answer(
    tool_error, mode, reflect_initial_context,
):
    registry = Prompts()
    policy = {"reflection_mode": mode, "require_final_answer": True, "reflect_initial_context": reflect_initial_context}
    descriptor = describe_hosted_darwin_tools(registry, replayable=True, **policy)
    rows, phases, effects = [], [], {}
    feedback = "The receipt contains value 23." if not tool_error else "The assigned receipt cannot be read."

    async def model(request):
        phases.append(request.operation)
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Verify the receipt.")
        if request.operation == "cognitive.reflect":
            assert feedback in request.messages[-1].content
            assert request.messages[0].role == "system"
            assert request.messages[0].content == "reflection_prompt"
            assert request.messages[-1].role == "user"
            assert request.messages[-1].content.count("Only assigned.json is admitted.") == int(reflect_initial_context)
            if not tool_error:
                assert mode == "on_action"
                return HostedToolModelReply("Evaluation: Read passed.\nProgress: 100%\nStep_Completed: yes")
            return HostedToolModelReply("Evaluation: Read failed.\nProgress: 0%\nStep_Completed: no")
        if request.ordinal == 2:
            return HostedToolModelReply("", tool_calls=(PROPOSAL,))
        assert feedback in request.messages[-1].content
        return HostedToolModelReply(f"Final Answer: {feedback}")

    async def settle(request):
        assert request.call.id not in effects
        effects[request.call.id] = ToolResult(
            tool_call_id=request.call.id, content=feedback, is_error=tool_error,
        )
        return effects[request.call.id]

    async def save(receipt):
        rows.append(receipt.model_dump_json())

    async def replay_effect(request):
        return effects[request.call.id]

    first = await run(model, settle, descriptor=descriptor, replay=HostedReplay(save), **policy)
    assert first.status == "returned" and first.response == feedback
    expected = ["cognitive.plan", "cognitive.think"]
    if tool_error or mode == "on_action":
        expected.append("cognitive.reflect")
    expected.append("cognitive.think")
    assert phases == expected and len(effects) == 1

    receipts = tuple(HostedPhaseReceipt.model_validate_json(row) for row in rows)
    replay = HostedReplay(save, receipts, replay_effect)
    reopened = await run(model, settle, descriptor=descriptor, replay=replay, **policy)
    assert reopened == first
    assert phases == expected and len(rows) == len(expected) and len(effects) == 1

    original = describe_hosted_darwin_tools(registry, replayable=True)
    assert original == describe_hosted_darwin_tools(registry, replayable=True, reflection_mode="on_action")
    changed = await run(model, settle, descriptor=original, replay=replay)
    assert changed.status == "replay_changed"
    assert phases == expected and len(effects) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("compact_context", [False, True])
async def test_portable_prefix_reconciles_one_unfinished_effect_and_preserves_its_receipt(compact_context):
    writer = Tool(name="write_receipt", description="Update the admitted receipt", parameters={"type": "object"})
    write = ToolCall(id="provider-write", name=writer.name, arguments={"stage": "ready", "path": "assigned.json"})
    descriptor = describe_hosted_darwin_tools(Prompts(), replayable=True, compact_context=compact_context)
    rows = []
    calls = []
    effect_results = {}
    reconciled = []
    applied = []
    stage = "pending"

    async def model(request):
        calls.append(request.ordinal)
        assert request.input_sha256
        if request.operation == "cognitive.plan":
            return HostedToolModelReply("Plan:\n1. Edit and verify.\n\nReasoning:\nPrivate plan trace.")
        if request.operation == "cognitive.reflect":
            return HostedToolModelReply("Evaluation: Private reflection trace.\nProgress: 10%\nStep_Completed: no")
        assert request.tools == (READER, writer)
        variables = json.loads(request.messages[-1].content)
        assert (writer.name in variables["tools"]) is (not compact_context)
        if request.ordinal in (2, 4, 6):
            proposal = write if request.ordinal == 4 else PROPOSAL
            return HostedToolModelReply("Thought: Private tool trace.", tool_calls=(proposal,))
        assert stage == "ready"
        history = json.loads(variables["history"])["recent_iterations"]
        assert history[-1]["tool_result"]["content"] == "ready"
        assert ("content" in history[-1]["observation"]) is (not compact_context)
        return HostedToolModelReply("Thought: Private closing trace.\nFinal Answer: Verified ready.")

    async def record(row):
        rows.append(row.model_dump_json())

    async def settle(request):
        nonlocal stage
        if request.call.name == writer.name:
            applied.append(request.call.id)
            stage = "ready"
        result = ToolResult(tool_call_id=request.call.id, content=stage)
        effect_results[request.call.id] = result
        return result

    async def await_approval(request):
        if request.call.name == writer.name:
            raise HostedToolDeferred("approval_pending")
        return await settle(request)

    async def reconcile(request):
        reconciled.append(request.call.id)
        saved = effect_results.get(request.call.id)
        return saved if saved is not None else await settle(request)

    settings = {"descriptor": descriptor, "tools": (READER, writer), "max_iterations": 6,
                "max_model_attempts": 12, "max_tool_attempts": 3, "compact_context": compact_context}
    first = await run(model, await_approval, replay=HostedReplay(record), **settings)
    assert first.status == "approval_pending" and first.pending_effect.call.id == f"{RUN_ID}/tool/4"
    assert stage == "pending" and calls == [1, 2, 3, 4] and not applied
    assert all("Private" not in line for line in rows)
    prefix = tuple(HostedPhaseReceipt.model_validate_json(line) for line in rows)

    changed = await run(model, settle, replay=HostedReplay(record, prefix, reconcile),
                        **settings, context="A different admitted brief.")
    assert changed.status == "replay_changed" and not reconciled and calls == [1, 2, 3, 4]

    other_mode = settings | {
        "compact_context": not compact_context,
        "descriptor": describe_hosted_darwin_tools(Prompts(), replayable=True, compact_context=not compact_context),
    }
    changed = await run(model, settle, replay=HostedReplay(record, prefix, reconcile), **other_mode)
    assert changed.status == "replay_changed" and not reconciled and calls == [1, 2, 3, 4]

    complete = await run(model, settle, replay=HostedReplay(record, prefix, reconcile), **settings)
    assert complete.status == "returned" and complete.response == "Verified ready."
    assert reconciled == [f"{RUN_ID}/tool/2", f"{RUN_ID}/tool/4"]
    assert applied == [f"{RUN_ID}/tool/4"] and calls == list(range(1, complete.model_requests + 1))
    assert len(rows) == complete.model_requests and all("Private" not in line for line in rows)

    closed_prefix = tuple(HostedPhaseReceipt.model_validate_json(line) for line in rows)
    active_calls = calls.copy()
    reopened = await run(model, settle, replay=HostedReplay(record, closed_prefix, reconcile), **settings)
    assert reopened.response == complete.response and reopened.status == "returned"
    assert calls == active_calls and applied == [f"{RUN_ID}/tool/4"]


@pytest.mark.asyncio
async def test_a_lost_phase_receipt_prevents_the_tool_effect():
    async def model(request):
        return HostedToolModelReply("", tool_calls=(PROPOSAL,))

    async def lose_receipt(_receipt):
        raise OSError("journal append failed")

    async def tool(_request):
        pytest.fail("the model proposal was never made durable")

    result = await run(model, tool, planning_mode="on_failure",
                       descriptor=describe_hosted_darwin_tools(Prompts(), replayable=True),
                       replay=HostedReplay(lose_receipt))
    assert (result.status, result.model_requests, result.tool_requests) == ("phase_receipt_unavailable", 1, 0)
