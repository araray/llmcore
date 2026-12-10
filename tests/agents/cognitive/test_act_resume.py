"""A saved native proposal resumes through the ordinary late cognitive phases."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from llmcore.agents.cognitive.models import (
    ActResumeCheckpoint,
    ConfidenceLevel,
    EnhancedAgentState,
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
