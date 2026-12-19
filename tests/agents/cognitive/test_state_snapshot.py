from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from llmcore.agents.cognitive.models import (
    ActOutput,
    ConfidenceLevel,
    CycleIteration,
    EnhancedAgentState,
    NativeBatchItem,
    NativeBatchResult,
    ObserveOutput,
    PerceiveOutput,
    PlanOutput,
    ReflectOutput,
    ThinkInput,
    ThinkOutput,
    ValidateInput,
    ValidateOutput,
    ValidationResult,
)
from llmcore.agents.cognitive.phases.cycle import CognitiveCycle
from llmcore.agents.cognitive.phases.observe import _analyze_result
from llmcore.agents.single_agent import AgentResult
from llmcore.agents.tools import ToolManager
from llmcore.config.agents_config import AgentsConfig
from llmcore.models import Tool, ToolCall, ToolResult


def _iteration(observation: str = "observed") -> CycleIteration:
    tool_call = ToolCall(id="call-1", name="inspect", arguments={"path": "/tmp/data"})
    iteration = CycleIteration(iteration_number=1)
    iteration.plan_output = PlanOutput(
        plan_steps=["Inspect the file"],
        reasoning="Need a file read",
        tokens_used=11,
    )
    iteration.think_output = ThinkOutput(
        thought="Need to inspect the file",
        proposed_action=tool_call,
        reasoning_tokens=17,
    )
    iteration.validate_output = ValidateOutput(
        result=ValidationResult.APPROVED,
        confidence=ConfidenceLevel.HIGH,
        tokens_used=5,
    )
    iteration.act_output = ActOutput(
        tool_result=ToolResult(tool_call_id="call-1", content="result" * 40),
        execution_time_ms=12.5,
        success=True,
    )
    iteration.observe_output = ObserveOutput(observation=observation)
    iteration.reflect_output = ReflectOutput(
        evaluation="Worked",
        progress_estimate=0.5,
        step_completed=True,
        tokens_used=7,
    )
    iteration.update_token_totals_from_phases()
    iteration.mark_completed(success=True)
    return iteration


def test_resume_snapshot_is_json_safe_and_bounded() -> None:
    state = EnhancedAgentState(goal="Summarize files", session_id="session-1", context="ctx")
    state.plan = ["Inspect", "Summarize"]
    state.plan_steps_status = ["completed", "pending"]
    state.current_plan_step_index = 1
    state.progress_estimate = 0.5
    state.overall_confidence = ConfidenceLevel.HIGH
    state.set_working_memory("non_json", MagicMock(name="opaque"))
    state.add_iteration(_iteration("A" * 200))

    snapshot = state.to_resume_snapshot(max_observation_chars=40, max_string_chars=80)

    json.dumps(snapshot)
    assert snapshot["schema_version"] == "llmcore.enhanced_agent_state.v1"
    assert snapshot["current_plan_step"] == "Summarize"
    assert snapshot["metrics"]["iteration_count"] == 1
    assert snapshot["iterations"][0]["observation"]["truncated"] is True
    assert len(snapshot["iterations"][0]["observation"]["content"]) <= 40
    assert isinstance(snapshot["working_memory"]["non_json"], str)


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True], ids=["native-tool", "native-batch"])
async def test_typed_history_preserves_argument_values_after_reload(bundled_prompt_registry, batch):
    state = EnhancedAgentState(goal="Use the original ranges", session_id="typed", typed_history_arguments=True)
    iteration = _iteration()
    arguments = {"ranges": [{"path": "src/a.py", "offset": 2, "value": "2", "enabled": False, "hint": None}]}
    action = iteration.think_output.proposed_action
    action.arguments = arguments
    if batch:
        iteration.act_output.tool_result = NativeBatchResult(
            tool_call_id=action.id, content="Grouped tool outcomes",
            calls=tuple(NativeBatchItem(
                provider_call_id=f"provider-{number}", effect_id=f"effect-{number}", name="inspect",
                arguments=arguments, status="succeeded",
            ) for number in range(2)),
        )
    state.add_iteration(iteration)
    snapshot = json.loads(json.dumps(state.to_resume_snapshot()))
    restored = EnhancedAgentState.from_resume_snapshot(snapshot)
    cycle = CognitiveCycle(
        provider_manager=MagicMock(), memory_manager=None, storage_manager=None,
        tool_manager=MagicMock(), prompt_registry=bundled_prompt_registry,
    )
    for current in (state, restored):
        [row] = json.loads(await cycle._build_history(current))["recent_iterations"]
        assert row["action"]["arguments"] == arguments
        if batch:
            assert [call["arguments"] for call in row["tool_result"]["calls"]] == [arguments, arguments]
        assert current.to_resume_snapshot()["iterations"] == snapshot["iterations"]

    # A v1 snapshot created with the original projection retains its literal history.
    state.typed_history_arguments = False
    original = state.to_resume_snapshot()
    assert "typed_history_arguments" not in original
    assert original["iterations"][0]["action"]["arguments"]["ranges"][0]["offset"] == "2"
    assert EnhancedAgentState.from_resume_snapshot(original).to_resume_snapshot()["iterations"] == original["iterations"]


def test_resume_snapshot_rehydrates_core_state() -> None:
    state = EnhancedAgentState(goal="Do work", session_id="session-2")
    state.plan = ["One", "Two"]
    state.plan_steps_status = ["completed", "pending"]
    state.current_plan_step_index = 1
    state.progress_estimate = 0.25
    state.final_answer = "done"
    state.is_finished = True
    state.add_iteration(_iteration())

    restored = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())

    assert restored.goal == "Do work"
    assert restored.session_id == "session-2"
    assert restored.plan == ["One", "Two"]
    assert restored.current_plan_step_index == 1
    assert restored.progress_estimate == 0.25
    assert restored.is_finished is True
    assert restored.iteration_count == 1
    assert restored.metadata["_resume_snapshot_iterations"]


@pytest.mark.asyncio
async def test_resume_snapshot_keeps_the_admitted_history_before_rendering(bundled_prompt_registry) -> None:
    state = EnhancedAgentState(goal="Finish the grouped repair", preserve_snapshot_history=True)
    excerpt = "first source\n" + "A" * 1250 + "\nthird source: RESULT = 1"
    for number in range(1, 7):
        iteration = _iteration(excerpt)
        iteration.iteration_number = number
        iteration.act_output.tool_result.content = excerpt
        state.add_iteration(iteration)
    bounds = {"max_iterations": 6, "max_observation_chars": 1800, "max_items": 40}
    snapshot = json.loads(json.dumps(state.to_resume_snapshot(**bounds)))
    assert snapshot["history_bounds"] == bounds

    restored = EnhancedAgentState.from_resume_snapshot(snapshot)
    assert restored.preserve_snapshot_history
    assert restored.to_resume_snapshot(**bounds)["iterations"] == snapshot["iterations"]
    cycle = CognitiveCycle(
        provider_manager=MagicMock(), memory_manager=None, storage_manager=None, tool_manager=MagicMock(),
        prompt_registry=bundled_prompt_registry, max_history_iterations=6, max_history_observation_chars=1600,
    )
    history = json.loads(await cycle._build_history(restored))["recent_iterations"]
    assert [row["iteration_number"] for row in history] == list(range(1, 7))
    assert history[0]["tool_result"]["content"] == excerpt
    small = json.loads(await cycle._build_history(restored, max_iterations=1, max_observation_chars=850))
    [last] = small["recent_iterations"]
    for field in ("observation", "tool_result"):
        assert len(last[field]["content"]) == 850 and last[field]["truncated"] is True
    assert restored.to_resume_snapshot(**bounds)["iterations"] == snapshot["iterations"]

    state.preserve_snapshot_history = False
    legacy = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot(**bounds))
    legacy_rows = json.loads(await cycle._build_history(legacy))["recent_iterations"]
    assert len(legacy_rows) == 5 and len(legacy_rows[0]["tool_result"]["content"]) == 1000


@pytest.mark.parametrize("bounds", [None, {}, {"max_iterations": True, "max_observation_chars": 4000, "max_items": 50}])
def test_resume_snapshot_rejects_invalid_admitted_history_bounds(bounds) -> None:
    state = EnhancedAgentState(goal="Restore admitted source", preserve_snapshot_history=True)
    snapshot = state.to_resume_snapshot()
    snapshot["history_bounds"] = bounds
    with pytest.raises(ValueError):
        EnhancedAgentState.from_resume_snapshot(snapshot)


@pytest.mark.asyncio
async def test_resume_snapshot_preserves_compressed_history_across_checkpoints(
    bundled_prompt_registry,
) -> None:
    state = EnhancedAgentState(goal="Do resumable work", session_id="session-resume")
    state.add_iteration(_iteration("prior " + "A" * 200))
    state.mark_context_compressed(reason="history_budget", tokens_before=3000, tokens_after=900)

    restored = EnhancedAgentState.from_resume_snapshot(
        state.to_resume_snapshot(max_iterations=2, max_observation_chars=60)
    )

    compression = restored.working_memory["_context_compression"]
    assert compression["last_reason"] == "history_budget"
    assert compression["tokens_before"] == 3000
    assert compression["tokens_after"] == 900
    assert restored.iteration_count == 1
    assert restored.should_compress_context(min_iterations_between=2) is False

    cycle = CognitiveCycle(
        provider_manager=MagicMock(),
        memory_manager=MagicMock(),
        storage_manager=MagicMock(),
        tool_manager=MagicMock(),
        prompt_registry=bundled_prompt_registry,
        max_history_iterations=2,
        max_history_observation_chars=60,
    )
    first_history = json.loads(await cycle._build_history(restored))
    assert first_history["recent_iterations"][0]["observation"]["content"].startswith("prior")
    assert first_history["recent_iterations"][0]["tool_result"]["truncated"] is True

    next_iteration = _iteration("next " + "B" * 200)
    next_iteration.iteration_number = 2
    restored.add_iteration(next_iteration)
    assert restored.iteration_count == 2

    second_restored = EnhancedAgentState.from_resume_snapshot(
        restored.to_resume_snapshot(max_iterations=2, max_observation_chars=60)
    )
    assert second_restored.iteration_count == 2
    second_history = json.loads(await cycle._build_history(second_restored))

    observations = [
        summary["observation"]["content"]
        for summary in second_history["recent_iterations"]
        if summary["observation"]
    ]
    assert len(observations) == 2
    assert observations[0].startswith("prior")
    assert observations[1].startswith("next")


@pytest.mark.parametrize("standard_observation,large_argument", [(True, False), (False, False), (True, True)])
@pytest.mark.asyncio
async def test_compact_model_history_keeps_distinct_evidence(bundled_prompt_registry, standard_observation, large_argument):
    state = EnhancedAgentState(goal="Inspect the file")
    iteration = _iteration()
    action = iteration.think_output.proposed_action
    if large_argument:
        action.arguments["needle"] = "needle" * 200
    result = iteration.act_output.tool_result
    result.content = "résultat " * 90
    result.is_error = True
    iteration.act_output.success = False
    iteration.think_output.expected_outcome = "A saved revision is required."
    iteration.observe_output = ObserveOutput(
        observation=_analyze_result(action, result, iteration.think_output.expected_outcome)
        if standard_observation else "Check the server logs for the missing revision.",
        matches_expectation=False, follow_up_needed=True,
    )
    state.add_iteration(iteration)
    cycle = CognitiveCycle(
        provider_manager=MagicMock(), memory_manager=MagicMock(), storage_manager=MagicMock(),
        tool_manager=MagicMock(), prompt_registry=bundled_prompt_registry,
        compact_model_history=True, include_timing_in_history=False,
    )
    before = state.to_resume_snapshot()
    [summary] = json.loads(await cycle._build_history(state))["recent_iterations"]
    assert summary["action"]["id"] == result.tool_call_id
    assert summary["tool_result"]["content"] == result.content
    assert summary["tool_result"]["is_error"] is True
    assert summary["observation"]["follow_up_needed"] is True
    if standard_observation and not large_argument:
        assert "content" not in summary["observation"]
        assert summary["observation"]["expected_outcome"] == iteration.think_output.expected_outcome
    else:
        assert summary["observation"]["content"] == iteration.observe_output.observation
    assert "phase_tokens" not in summary and "total_tokens_used" not in summary
    assert state.to_resume_snapshot() == before


@pytest.mark.asyncio
async def test_compact_history_keeps_a_distinct_restored_iteration_with_the_same_number(bundled_prompt_registry):
    state = EnhancedAgentState(goal="Inspect the file")
    state.add_iteration(_iteration("Retained observation from the earlier checkpoint."))
    restored = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())
    later = _iteration()
    later.observe_output.observation = _analyze_result(
        later.think_output.proposed_action, later.act_output.tool_result, None,
    )
    restored.add_iteration(later)
    cycle = CognitiveCycle(
        provider_manager=MagicMock(), memory_manager=MagicMock(), storage_manager=MagicMock(),
        tool_manager=MagicMock(), prompt_registry=bundled_prompt_registry, compact_model_history=True,
    )
    original, live = json.loads(await cycle._build_history(restored))["recent_iterations"]
    assert original["observation"]["content"] == "Retained observation from the earlier checkpoint."
    assert "content" not in live["observation"]


@pytest.mark.asyncio
async def test_compact_observation_preserves_clipped_action_without_repeating_result(bundled_prompt_registry):
    state = EnhancedAgentState(goal="Read numbered lines")
    iteration = _iteration()
    action = iteration.think_output.proposed_action
    action.arguments["ranges"] = [{"path": "notes.md", "anchor": "word " * 230}]
    result = iteration.act_output.tool_result
    result.content = "line with revision-bearing evidence\n" * 60
    iteration.think_output.expected_outcome = "Keep the exact revision."
    iteration.observe_output.observation = _analyze_result(action, result, iteration.think_output.expected_outcome)
    state.add_iteration(iteration)
    kwargs = {
        "provider_manager": MagicMock(), "memory_manager": MagicMock(), "storage_manager": MagicMock(),
        "tool_manager": MagicMock(), "prompt_registry": bundled_prompt_registry, "compact_model_history": True,
    }
    original = await CognitiveCycle(**kwargs)._build_history(state)
    projected = await CognitiveCycle(**kwargs, compact_observation_actions=True)._build_history(state)
    [summary] = json.loads(projected)["recent_iterations"]
    assert summary["tool_result"]["content"] == result.content
    assert "content" not in summary["observation"]
    assert summary["observation"]["action_description"].endswith(str(action.arguments))
    assert summary["observation"]["expected_outcome"] == "Keep the exact revision."
    assert len(projected) < len(original) - 1000


def test_resume_snapshot_rehydrates_pending_action_state() -> None:
    tool_call = ToolCall(id="call-approve", name="delete_file", arguments={"path": "/tmp/x"})
    state = EnhancedAgentState(goal="Do work", session_id="session-approval")
    state.pending_tool_call = tool_call
    state.pending_validation = ValidateInput(
        goal="Do work",
        proposed_action=tool_call,
        reasoning="Need to remove a stale file",
        risk_tolerance="low",
    )
    state.awaiting_human_approval = True
    state.pending_approval_prompt = "Approve delete_file?"

    restored = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())

    assert restored.awaiting_human_approval is True
    assert restored.pending_approval_prompt == "Approve delete_file?"
    assert restored.pending_tool_call is not None
    assert restored.pending_tool_call.name == "delete_file"
    assert restored.pending_tool_call.arguments == {"path": "/tmp/x"}
    assert restored.pending_validation is not None
    assert restored.pending_validation.proposed_action.id == "call-approve"
    assert restored.pending_validation.risk_tolerance == "low"


def test_context_compression_cooldown_prevents_thrashing() -> None:
    state = EnhancedAgentState(goal="Compress")
    assert state.should_compress_context(min_iterations_between=2) is True

    state.mark_context_compressed(reason="history_budget", tokens_before=2000, tokens_after=800)

    assert state.should_compress_context(min_iterations_between=2) is False
    state.add_iteration(_iteration())
    assert state.should_compress_context(min_iterations_between=2) is False
    state.add_iteration(_iteration())
    assert state.should_compress_context(min_iterations_between=2) is True


@pytest.mark.asyncio
async def test_cognitive_cycle_history_is_valid_bounded_json(bundled_prompt_registry) -> None:
    state = EnhancedAgentState(goal="History")
    state.add_iteration(_iteration("B" * 500))
    cycle = CognitiveCycle(
        provider_manager=MagicMock(),
        memory_manager=MagicMock(),
        storage_manager=MagicMock(),
        tool_manager=MagicMock(),
        prompt_registry=bundled_prompt_registry,
        max_history_observation_chars=50,
    )

    history = await cycle._build_history(state)
    parsed = json.loads(history)

    observation = parsed["recent_iterations"][0]["observation"]
    assert observation["truncated"] is True
    assert len(observation["content"]) <= 50


@pytest.mark.asyncio
async def test_run_history_projection_applies_to_live_and_restored_history(bundled_prompt_registry) -> None:
    state = EnhancedAgentState(goal="History")
    state.add_iteration(_iteration("original observation"))
    snapshot = state.to_resume_snapshot()
    restored = EnhancedAgentState.from_resume_snapshot(snapshot)
    cycle = CognitiveCycle(
        provider_manager=MagicMock(), memory_manager=MagicMock(), storage_manager=MagicMock(),
        tool_manager=MagicMock(), prompt_registry=bundled_prompt_registry, max_history_observation_chars=120,
    )

    def project(summary, bound):
        assert bound == 120
        return {**summary, "observation": {**summary["observation"], "content": "projected observation"}}

    projected = cycle.with_history_summary_projection(project)
    for source in (state, restored):
        history = json.loads(await projected._build_history(source))
        assert history["recent_iterations"][0]["observation"]["content"] == "projected observation"
        assert "original observation" in await cycle._build_history(source)
        assert source.to_resume_snapshot()["iterations"] == snapshot["iterations"]


@pytest.mark.asyncio
async def test_cycle_prepares_the_selected_window_before_projecting_history(bundled_prompt_registry) -> None:
    state = EnhancedAgentState(goal="History")
    state.add_iteration(_iteration("original observation"))
    state = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())
    state.add_iteration(_iteration("new observation").model_copy(update={"iteration_number": 2}))
    before = state.to_resume_snapshot()["iterations"]
    cycle = CognitiveCycle(
        provider_manager=MagicMock(),
        memory_manager=MagicMock(),
        storage_manager=MagicMock(),
        tool_manager=MagicMock(),
        prompt_registry=bundled_prompt_registry,
        max_history_iterations=2,
    )
    windows = []

    async def prepare(source, numbers):
        assert source is state
        windows.append(numbers)

    def project(summary, bound):
        assert windows
        return {**summary, "observation": {**summary["observation"], "content": str(windows[-1])[:bound]}}

    projected = cycle.with_history_summary_projection(project, prepare=prepare)
    for count, numbers in ((None, (1, 2)), (1, (2,))):
        history = json.loads(await projected._build_history(state, max_iterations=count))
        assert [row["observation"]["content"] for row in history["recent_iterations"]] == [str(numbers)] * len(numbers)
    assert windows == [(1, 2), (2,)]
    assert "original observation" in await cycle._build_history(state)
    assert state.to_resume_snapshot()["iterations"] == before


def test_agent_result_to_dict_includes_state_snapshot() -> None:
    state = EnhancedAgentState(goal="Result", session_id="session-3")
    state.add_iteration(_iteration("observed"))
    result = AgentResult(
        goal="Result",
        final_answer="done",
        success=True,
        iteration_count=0,
        total_tokens=0,
        total_time_seconds=0.1,
        session_id="session-3",
        agent_state=state,
    )

    data = result.to_dict()

    assert data["agent_state_snapshot"]["session_id"] == "session-3"
    assert data["agent_state_snapshot"]["schema_version"] == "llmcore.enhanced_agent_state.v1"
    assert data["iteration_summaries"][0]["action"]["name"] == "inspect"
    assert data["iteration_summaries"][0]["tool_result"]["execution_success"] is True
    assert data["iteration_summaries"][0]["phase_tokens"] == {
        "plan": 11,
        "think": 17,
        "validate": 5,
        "reflect": 7,
    }
    assert data["iteration_summaries"][0]["total_tokens_used"] == 40


def test_agent_result_iteration_summaries_include_restored_history() -> None:
    state = EnhancedAgentState(goal="Result", session_id="session-restored-result")
    state.add_iteration(_iteration("restored history"))
    restored = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())
    result = AgentResult(
        goal="Result",
        final_answer="done",
        success=True,
        iteration_count=0,
        total_tokens=0,
        total_time_seconds=0.1,
        session_id="session-restored-result",
        agent_state=restored,
    )

    data = result.to_dict()

    assert data["iteration_summaries"][0]["action"]["name"] == "inspect"
    assert data["iteration_summaries"][0]["observation"]["content"] == "restored history"
    assert data["agent_state_snapshot"]["iterations"][0]["action"]["name"] == "inspect"


@pytest.mark.asyncio
async def test_cognitive_cycle_passes_tool_inventory_to_think(
    monkeypatch, bundled_prompt_registry
) -> None:
    from llmcore.agents.cognitive.phases import cycle as cycle_module

    tool_manager = ToolManager(MagicMock(), MagicMock())
    tool_manager.register_runtime_tool(
        Tool(
            name="inspect_file",
            description="Inspect a file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        ),
        "tests.runtime.inspect_file",
        lambda: "ok",
    )
    state = EnhancedAgentState(goal="Inspect", session_id="session-4")
    state.plan = ["Inspect file"]
    state.plan_steps_status = ["pending"]
    captured = {}

    async def fake_perceive_phase(**kwargs):
        return PerceiveOutput(retrieved_context=[])

    async def fake_think_phase(**kwargs):
        captured["available_tools"] = kwargs["think_input"].available_tools
        captured["agents_config"] = kwargs["agents_config"]
        return ThinkOutput(
            thought="done",
            is_final_answer=True,
            final_answer="done",
        )

    monkeypatch.setattr(cycle_module, "perceive_phase", fake_perceive_phase)
    monkeypatch.setattr(cycle_module, "think_phase", fake_think_phase)
    agents_config = AgentsConfig()
    cycle = CognitiveCycle(
        provider_manager=MagicMock(),
        memory_manager=MagicMock(),
        storage_manager=MagicMock(),
        tool_manager=tool_manager,
        prompt_registry=bundled_prompt_registry,
        agents_config=agents_config,
    )

    await cycle.run_iteration(agent_state=state, session_id="session-4")

    assert captured["agents_config"] is agents_config
    assert captured["available_tools"] == [
        {
            "name": "inspect_file",
            "description": "Inspect a file",
            "implementation_key": "tests.runtime.inspect_file",
            "parameter_names": ["path"],
            "required_parameters": ["path"],
        }
    ]
    assert tool_manager.get_tool_definitions()[0].parameters["properties"]["path"]["type"] == "string"


@pytest.mark.asyncio
async def test_think_phase_can_cap_native_provider_tool_schemas(
    bundled_prompt_registry,
) -> None:
    from llmcore.agents.cognitive.phases.think import think_phase

    provider_manager = MagicMock()
    provider = MagicMock()
    provider.default_model = "test-model"
    provider.get_name.return_value = "test-provider"
    provider.chat_completion = AsyncMock(
        return_value={"choices": [{"message": {"content": "Thought: done\nFinal Answer: done"}}]}
    )
    provider.extract_response_content.return_value = "Thought: done\nFinal Answer: done"
    provider_manager.get_provider.return_value = provider

    tool_manager = ToolManager(MagicMock(), MagicMock())
    tool_manager.register_runtime_tool(
        Tool(
            name="calculate_sum",
            description="Add numbers together",
            parameters={"type": "object", "properties": {"expression": {"type": "string"}}},
        ),
        "tests.runtime.calculate_sum",
        lambda: "0",
    )
    tool_manager.register_runtime_tool(
        Tool(
            name="inspect_file",
            description="Inspect file contents and metadata",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
        "tests.runtime.inspect_file.native_cap",
        lambda: "ok",
    )

    agents_config = AgentsConfig()
    agents_config.tool_inventory.max_native_tool_schemas = 1
    state = EnhancedAgentState(goal="Inspect file", session_id="session-5")

    await think_phase(
        agent_state=state,
        think_input=ThinkInput(
            goal="Inspect file contents",
            current_step="Inspect the target file path",
            available_tools=tool_manager.get_tool_inventory(),
        ),
        provider_manager=provider_manager,
        memory_manager=MagicMock(),
        tool_manager=tool_manager,
        prompt_registry=bundled_prompt_registry,
        agents_config=agents_config,
    )

    native_tools = provider.chat_completion.await_args.kwargs["tools"]
    assert [tool.name for tool in native_tools] == ["inspect_file"]
