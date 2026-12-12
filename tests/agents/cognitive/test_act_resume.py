"""A saved native proposal resumes through the ordinary late cognitive phases."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from llmcore.agents.cognitive.models import (
    ActResumeCheckpoint,
    ConfidenceLevel,
    EnhancedAgentState,
    NativeDecisionCheckpoint,
    ObserveResumeCheckpoint,
    ReflectOutput,
    ThinkOutput,
    UpdateOutput,
    ValidateOutput,
    ValidationResult,
)
from llmcore.agents.cognitive.phases import CognitiveCycle
from llmcore.config.agents_config import AgentsConfig
from llmcore.models import ToolCall, ToolResult


@pytest.mark.parametrize("rejection", [None, "workspace", "iteration", "missing-tool", "unfinished-validation"])
async def test_act_resume_only_dispatches_the_saved_native_proposal(monkeypatch, bundled_prompt_registry, rejection):
    cfg = AgentsConfig()
    cfg.reflection.mode = "on_failure"
    action = ToolCall(id="original-call", name="read_file", arguments={"path": "source.py"})
    before = EnhancedAgentState(goal="Read the source", session_id="saved-session")
    iteration = before.start_iteration(1)
    iteration.think_output = ThinkOutput(thought="Private thought", proposed_action=action, expected_outcome="Read source")
    iteration.validate_output = ValidateOutput(
        result=ValidationResult.REJECTED if rejection == "unfinished-validation" else ValidationResult.APPROVED,
        confidence=ConfidenceLevel.HIGH,
    )
    if rejection == "unfinished-validation":
        with pytest.raises(ValueError, match="No validated native action"):
            ActResumeCheckpoint.capture(before)
        return
    saved = ActResumeCheckpoint.capture(before)
    assert "Private thought" not in saved.model_dump_json()
    state = EnhancedAgentState.from_resume_snapshot(before.to_resume_snapshot())
    if rejection == "workspace":
        state.session_id = "other-session"
    elif rejection == "iteration":
        saved = saved.model_copy(update={"iteration": saved.iteration + 1})
    tools = SimpleNamespace(
        is_tool_loaded=Mock(return_value=rejection != "missing-tool"),
        execute_tool=AsyncMock(return_value=ToolResult(tool_call_id=action.id, content="source")),
    )
    cycle = CognitiveCycle(Mock(), Mock(), Mock(), tools, bundled_prompt_registry, agents_config=cfg)
    prepare = AsyncMock(side_effect=AssertionError("A paid decision would be repeated"))
    monkeypatch.setattr(cycle, "_prepare_iteration", prepare)
    monkeypatch.setattr("llmcore.agents.cognitive.phases.cycle.update_phase",
                        AsyncMock(return_value=UpdateOutput(should_continue=False)))
    stream = cycle.run_streaming(state, state.session_id, max_iterations=1, act_resume=saved)
    if rejection:
        with pytest.raises(ValueError, match="Saved native action"):
            await anext(stream)
        tools.execute_tool.assert_not_awaited()
        return
    updates = [row async for row in stream]
    assert updates[-1].action_name == "read_file"
    prepare.assert_not_awaited()
    tools.execute_tool.assert_awaited_once_with(tool_call=action)
    assert state.iterations[-1].observe_output is not None
    assert state.total_tool_calls == 1


@pytest.mark.parametrize("allowed", [True, False])
async def test_resume_buffered_decision_runs_validation(monkeypatch, bundled_prompt_registry, allowed):
    state = EnhancedAgentState(goal="Correct the candidate", session_id="saved-decision")
    state.start_iteration(1)
    saved = NativeDecisionCheckpoint.from_response(state, {
        "message": {
            "content": "Private response text",
            "tool_calls": [{
                "id": "provider-call",
                "function": {"name": "patch_file", "arguments": '{"path":"candidate.py"}'},
            }],
        },
        "reasoning": "Private reasoning",
    })
    assert saved.action == ToolCall(id="provider-call", name="patch_file", arguments={"path": "candidate.py"})
    assert "Private" not in saved.model_dump_json()
    state = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())
    cfg = AgentsConfig()
    cfg.reflection.mode = "on_failure"
    tools = SimpleNamespace(
        is_tool_loaded=Mock(return_value=True),
        execute_tool=AsyncMock(return_value=ToolResult(tool_call_id=saved.action.id, content="patched")),
    )
    cycle = CognitiveCycle(Mock(), Mock(), Mock(), tools, bundled_prompt_registry, agents_config=cfg)
    prepare = AsyncMock(side_effect=AssertionError("The provider decision was repeated"))
    monkeypatch.setattr(cycle, "_prepare_iteration", prepare)
    gate = AsyncMock(return_value=ValidateOutput(
        result=ValidationResult.APPROVED if allowed else ValidationResult.REJECTED,
        confidence=ConfidenceLevel.HIGH,
    ))
    monkeypatch.setattr("llmcore.agents.cognitive.phases.cycle.validate_phase", gate)
    monkeypatch.setattr("llmcore.agents.cognitive.phases.cycle.update_phase",
                        AsyncMock(return_value=UpdateOutput(should_continue=False)))
    await anext(cycle.run_streaming(state, state.session_id, max_iterations=1, decision_resume=saved))
    prepare.assert_not_awaited()
    gate.assert_awaited_once()
    assert gate.await_args.kwargs["validate_input"].proposed_action == saved.action
    assert tools.execute_tool.await_count == int(allowed)
    assert state.total_tool_calls == int(allowed)


def test_incomplete_buffered_decision_cannot_create_a_resume_checkpoint():
    state = EnhancedAgentState(goal="Update the candidate", session_id="incomplete")
    state.start_iteration(1)
    assert NativeDecisionCheckpoint.from_response(state, {
        "choices": [{
            "finish_reason": "length",
            "message": {"tool_calls": [{"id": "cutoff", "name": "patch_file", "arguments": {}}]},
        }],
    }) is None


@pytest.mark.parametrize("is_error", [False, True])
@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("already_counted", [False, True])
async def test_native_result_is_observed_in_the_original_iteration(
    monkeypatch, bundled_prompt_registry, is_error, registered, already_counted,
):
    state = EnhancedAgentState(goal="Run the check and report", session_id="saved-exit")
    state.update_plan(["Run the check", "Report the evidence"])
    state.total_tool_calls = int(already_counted)
    state = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())
    action = ToolCall(id="original-command", name="run_command", arguments={"command": "make check"})
    result = ToolResult(tool_call_id=action.id, content="Saved check exit", is_error=is_error)
    saved = ObserveResumeCheckpoint(session_id=state.session_id, iteration=1, action=action, result=result,
                                    tool_call_already_counted=already_counted)
    with pytest.raises(ValueError, match="different tool call"):
        ObserveResumeCheckpoint(session_id=state.session_id, iteration=1, action=action,
                                result=result.model_copy(update={"tool_call_id": "different-command"}))

    cfg = AgentsConfig()
    cfg.reflection.mode = "on_failure"
    tools = SimpleNamespace(is_tool_loaded=Mock(return_value=registered), execute_tool=AsyncMock())
    cycle = CognitiveCycle(Mock(), Mock(), Mock(), tools, bundled_prompt_registry, agents_config=cfg)
    prepare = AsyncMock(side_effect=AssertionError("The saved command was proposed again"))
    validate = AsyncMock(side_effect=AssertionError("The settled command was validated again"))
    reflect = AsyncMock(return_value=ReflectOutput(evaluation="Use existing diagnostic", step_completed=True))
    monkeypatch.setattr(cycle, "_prepare_iteration", prepare)
    monkeypatch.setattr("llmcore.agents.cognitive.phases.cycle.validate_phase", validate)
    monkeypatch.setattr("llmcore.agents.cognitive.phases.cycle.reflect_phase", reflect)
    updates = [row async for row in cycle.run_streaming(state, state.session_id, max_iterations=1, observe_resume=saved)]
    assert any(update.action_name == "run_command" for update in updates)
    prepare.assert_not_awaited()
    validate.assert_not_awaited()
    tools.execute_tool.assert_not_awaited()
    tools.is_tool_loaded.assert_not_called()
    assert reflect.await_count == int(is_error)
    assert state.current_plan_step_index == 1 and state.iteration_count == state.total_tool_calls == 1
    iteration = state.iterations[0]
    assert iteration.act_output.tool_result == result
    assert "Saved check exit" in iteration.observe_output.observation
