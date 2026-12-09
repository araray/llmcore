"""Verify isolated Darwin phases use the host's model dispatcher."""

from types import SimpleNamespace

import pytest

from llmcore.agents.cognitive.hosted_advice import (
    AdviceModelRefused,
    AdviceModelReply,
    describe_hosted_darwin_advice,
    run_hosted_darwin_advice,
)


class AdvicePrompts:
    changed = False

    def get_template(self, name):
        digest = "replaced" if self.changed and name == "thinking_prompt" else name
        return SimpleNamespace(active_version=SimpleNamespace(content_hash=digest))

    def render_messages(self, name, values):
        return [{"role": "system", "content": name},
                {"role": "user", "content": f"{values['goal']}\n{values.get('context', '')}"}]


async def run(registry, dispatch, *, cap=4, descriptor=None):
    return await run_hosted_darwin_advice(
        registry=registry, descriptor=descriptor or describe_hosted_darwin_advice(registry),
        question="How should we verify receipt recovery?", context="Admitted evidence only.",
        provider="direct", model="example", max_iterations=2, max_model_attempts=cap,
        planning_mode="first", request_model=dispatch,
    )


@pytest.mark.asyncio
async def test_darwin_uses_real_plan_and_think_with_isolated_advice_context():
    phases = []

    async def host(request):
        phases.append(request.operation)
        assert "Admitted evidence only." in request.messages[-1].content
        if request.operation == "cognitive.plan":
            return AdviceModelReply("Plan:\n1. Verify the original bytes.", 25, 8)
        assert any("no tools" in msg.content for msg in request.messages[:-1])
        return AdviceModelReply("Thought: A check is possible.\nFinal Answer: Verify the original bytes.", 31, 12)

    result = await run(AdvicePrompts(), host)
    assert phases == ["cognitive.plan", "cognitive.think"]
    assert (result.status, result.response, result.model_requests) == ("returned", "Verify the original bytes.", 2)


@pytest.mark.asyncio
async def test_replayable_advice_preserves_exact_phase_prompts():
    registry = AdvicePrompts()
    original = describe_hosted_darwin_advice(registry)
    replayable = describe_hosted_darwin_advice(registry, replayable=True)
    assert original["recovery"] == "terminal_only" and replayable["recovery"] == "phase_prefix"
    assert original["prompt_hashes"] == replayable["prompt_hashes"]
    requests = []

    async def run_once():
        phases = []

        async def host(request):
            phases.append((request.operation, [(row.role, row.content) for row in request.messages]))
            if request.operation == "cognitive.plan":
                return AdviceModelReply("Plan:\n1. Verify the original bytes.", 25, 8)
            return AdviceModelReply("Final Answer: Verify the original bytes.", 31, 12)

        requests.append(phases)
        return await run(registry, host, descriptor=replayable)

    first, replay = await run_once(), await run_once()
    assert first == replay and replay.status == "returned"
    assert requests[0] == requests[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["budget_denied", "model_attempt_limit", "engine_changed", "host_dispatch_failed"])
async def test_refusal_attempt_limit_and_prompt_change_stop_further_phases(failure):
    registry = AdvicePrompts()
    admitted = describe_hosted_darwin_advice(registry)
    phases = []

    async def host(request):
        phases.append(request.operation)
        if failure == "budget_denied":
            raise AdviceModelRefused(failure)
        if failure == "host_dispatch_failed":
            raise ValueError("Fixture dispatcher error")
        if failure == "engine_changed":
            registry.changed = True
        return AdviceModelReply("Plan:\n1. Check the receipt.")

    result = await run(registry, host, cap=1 if failure == "model_attempt_limit" else 4, descriptor=admitted)
    assert result.status == failure and not result.response
    assert phases == ["cognitive.plan"] and result.model_requests == 1
