# tests/agents/cognitive/test_conditional_plan.py
"""Conditional PLAN tests (plan §2.5).

Plan-before-observe measurably hurts simple/knowledge tasks, so the PLAN
phase is gated by ``PlanningConfig.mode``: ``always``/``first`` keep the
legacy predicate, ``complex_only`` (the new default) additionally requires
moderate/complex goal complexity, and ``on_failure`` plans only after a
failed action or an explicit replan request. Reflection-driven replans are
capped by ``max_replans`` in the UPDATE phase.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock, patch

import pytest

from llmcore.agents.cognitive.models import (
    EnhancedAgentState,
    ObserveOutput,
    PerceiveOutput,
    PlanInput,
    PlanOutput,
    ReflectInput,
    ReflectOutput,
    ThinkInput,
    ThinkOutput,
    UpdateInput,
)
from llmcore.agents.cognitive.phases.cycle import CognitiveCycle, _should_plan
from llmcore.agents.cognitive.phases.plan import _generate_planning_messages, _parse_plan_response
from llmcore.agents.cognitive.phases.update import update_phase
from llmcore.agents.tools import ToolManager
from llmcore.config.agents_config import AgentsConfig, PlanMode, PlanningConfig
from llmcore.models import Tool, ToolCall, ToolResult

CYCLE_MODULE = "llmcore.agents.cognitive.phases.cycle"

#: Heuristic GoalClassifier outcomes (verified): short imperative goals are
#: "simple"; the multi-clause goals below hit "moderate"/"complex" patterns.
SIMPLE_GOAL = "What is 2+2?"
MODERATE_GOAL = "Analyze the codebase, refactor the auth module, and add tests"
COMPLEX_GOAL = (
    "Research the history of Rome and write a comprehensive report with citations"
)


def test_numbered_markdown_retains_plan_after_notes_and_blank_lines():
    reply = """## **PLAN:**
1. Inspect both files.
   Record the approved preimages.
   1. Read the first file.

2) Patch the two return expressions.

   ```text
3. Example text inside a fence
   ```

3. Verify the changes.

**REASONING:**
1. This numbered reasoning is outside the plan.
"""
    request = PlanInput(goal="Repair both files.")
    result = _parse_plan_response(reply, request, markdown_plan_steps=True)
    assert result.step_descriptions == [
        "Inspect both files. Record the approved preimages. 1. Read the first file.",
        "Patch the two return expressions.",
        "Verify the changes.",
    ]
    assert [item.index for item in result.plan_steps] == [0, 1, 2]
    assert all(item.tool_name is None and item.input is None for item in result.plan_steps)


def test_legacy_and_numbered_markdown_decoding_are_independent():
    request = PlanInput(goal="Repair both files.")
    reply = "PLAN:\n1. Inspect both files.\n\n2. Patch both files.\n"
    assert _parse_plan_response(reply, request).step_descriptions == ["Inspect both files."]
    assert _parse_plan_response(reply, request, markdown_plan_steps=True).step_descriptions == [
        "Inspect both files.", "Patch both files.",
    ]
    invalid = "PLAN:\n\nREASONING:\n1. A numbered note is not an action plan."
    assert _parse_plan_response(invalid, request, markdown_plan_steps=True).step_descriptions == [request.goal]


def test_numbered_markdown_policy_round_trips_the_checkpoint():
    state = EnhancedAgentState(goal=MODERATE_GOAL, session_id="parsed", markdown_plan_steps=True)
    snapshot = state.to_resume_snapshot()
    assert snapshot["markdown_plan_steps"] is True
    assert EnhancedAgentState.from_resume_snapshot(snapshot).markdown_plan_steps is True
    snapshot.pop("markdown_plan_steps")
    assert EnhancedAgentState.from_resume_snapshot(snapshot).markdown_plan_steps is False


@pytest.mark.parametrize("option", ["plan_action_budget", "plan_tool_guidance", "plan_repair_evidence", "single_native_proposal"])
def test_admitted_decision_policy_round_trips_the_checkpoint(option):
    state = EnhancedAgentState(goal=MODERATE_GOAL, **{option: True})
    snapshot = state.to_resume_snapshot()
    assert snapshot.pop(option) is True
    assert getattr(EnhancedAgentState.from_resume_snapshot(snapshot), option) is False
    snapshot[option] = True
    assert getattr(EnhancedAgentState.from_resume_snapshot(snapshot), option) is True
    with pytest.raises(ValueError):
        EnhancedAgentState.from_resume_snapshot({**snapshot, option: "true"})


def _config(mode: PlanMode, escalation: bool = True) -> AgentsConfig:
    config = AgentsConfig()
    config.circuit_breaker.enabled = False
    config.planning.mode = mode
    config.planning.plan_on_failure_escalation = escalation
    return config


def _state(goal: str = SIMPLE_GOAL, plan: list[str] | None = None) -> EnhancedAgentState:
    state = EnhancedAgentState(goal=goal, session_id="s")
    if plan:
        state.plan = plan
        state.plan_steps_status = ["pending"] * len(plan)
    return state


# =============================================================================
# _should_plan matrix
# =============================================================================


class TestShouldPlanMatrix:
    @pytest.mark.parametrize("mode", [PlanMode.ALWAYS, PlanMode.FIRST])
    def test_always_and_first_keep_legacy_predicate(self, mode):
        config = _config(mode)

        # First iteration plans regardless of plan state.
        assert _should_plan(_state(plan=["a"]), 1, config) is True
        # Later iterations: only an empty plan or a replan request plans.
        assert _should_plan(_state(plan=["a"]), 2, config) is False
        assert _should_plan(_state(), 3, config) is True

        state = _state(plan=["a"])
        state.set_working_memory("plan_needs_update", True)
        assert _should_plan(state, 2, config) is True

    def test_complex_only_skips_simple_goals(self):
        config = _config(PlanMode.COMPLEX_ONLY)
        assert _should_plan(_state(SIMPLE_GOAL), 1, config) is False

    @pytest.mark.parametrize("goal", [MODERATE_GOAL, COMPLEX_GOAL])
    def test_complex_only_plans_moderate_and_complex(self, goal):
        config = _config(PlanMode.COMPLEX_ONLY)
        assert _should_plan(_state(goal), 1, config) is True

    def test_complex_only_working_memory_complexity_wins(self):
        config = _config(PlanMode.COMPLEX_ONLY)

        # single_agent stamps goal_complexity: it overrides the heuristic.
        state = _state(SIMPLE_GOAL)
        state.set_working_memory("goal_complexity", "complex")
        assert _should_plan(state, 1, config) is True

        state = _state(COMPLEX_GOAL)
        state.set_working_memory("goal_complexity", "simple")
        assert _should_plan(state, 1, config) is False

    def test_complex_only_caches_heuristic_classification(self):
        config = _config(PlanMode.COMPLEX_ONLY)
        state = _state(SIMPLE_GOAL)

        _should_plan(state, 1, config)

        assert state.get_working_memory("goal_complexity") == "simple"

    def test_on_failure_requires_failure_or_replan_request(self):
        config = _config(PlanMode.ON_FAILURE)

        # Never plans proactively — not even on the first iteration.
        assert _should_plan(_state(COMPLEX_GOAL), 1, config) is False

        state = _state(COMPLEX_GOAL)
        state.set_working_memory("last_action_failed", True)
        assert _should_plan(state, 2, config) is True

        state = _state(COMPLEX_GOAL)
        state.set_working_memory("plan_needs_update", True)
        assert _should_plan(state, 2, config) is True

    def test_escalation_plans_after_failure_with_empty_plan(self):
        config = _config(PlanMode.COMPLEX_ONLY, escalation=True)

        state = _state(SIMPLE_GOAL)
        state.set_working_memory("last_action_failed", True)
        assert _should_plan(state, 2, config) is True

        # A plan already exists: no escalation.
        state = _state(SIMPLE_GOAL, plan=["a"])
        state.set_working_memory("last_action_failed", True)
        assert _should_plan(state, 2, config) is False

    def test_escalation_disabled_keeps_gate_closed(self):
        config = _config(PlanMode.COMPLEX_ONLY, escalation=False)
        state = _state(SIMPLE_GOAL)
        state.set_working_memory("last_action_failed", True)
        assert _should_plan(state, 2, config) is False

    def test_default_mode_is_complex_only(self):
        state = _state(SIMPLE_GOAL)
        assert _should_plan(state, 1, AgentsConfig()) is False


# =============================================================================
# run_iteration integration
# =============================================================================


def _tool_manager(result: ToolResult) -> Mock:
    manager = Mock()
    manager.is_tool_loaded = Mock(return_value=True)
    manager.get_tool_names = Mock(return_value=["calculator"])
    manager.get_tool_definitions = Mock(side_effect=lambda names=None: [])
    manager.execute_tool = AsyncMock(return_value=result)
    return manager


def _make_cycle(bundled_prompt_registry, tool_manager: Mock, config: AgentsConfig):
    return CognitiveCycle(
        provider_manager=Mock(),
        memory_manager=Mock(),
        storage_manager=Mock(),
        tool_manager=tool_manager,
        prompt_registry=bundled_prompt_registry,
        agents_config=config,
    )


class TestCyclePlanGating:
    @pytest.mark.asyncio
    async def test_host_gate_defers_optional_phases_without_replacing_the_decision(self, bundled_prompt_registry):
        config = _config(PlanMode.ON_FAILURE)
        config.reflection.mode = "on_failure"
        tools = _tool_manager(ToolResult(tool_call_id="c1", content="Known refusal", is_error=True))
        base = _make_cycle(bundled_prompt_registry, tools, config)
        gate = Mock(return_value="correct a known refusal")
        cycle = base.with_optional_phase_gate(gate)
        state = _state(MODERATE_GOAL, plan=["Keep the existing plan"])
        state.set_working_memory("last_action_failed", True)
        state.metadata["plan_step_specs"] = [{"tool_name": "calculator", "input": {"expression": "2+2"}}]
        proposal = ToolCall(id="c1", name="calculator", arguments={"expression": "1/0"})
        think = AsyncMock(return_value=ThinkOutput(thought="try", proposed_action=proposal))
        with (
            patch(f"{CYCLE_MODULE}.perceive_phase", AsyncMock(return_value=PerceiveOutput(retrieved_context=[]))),
            patch(f"{CYCLE_MODULE}.plan_phase", AsyncMock()) as plan,
            patch(f"{CYCLE_MODULE}.think_phase", think),
            patch(f"{CYCLE_MODULE}.reflect_phase", AsyncMock()) as reflect,
        ):
            iteration = await cycle.run_iteration(state, "s", skip_validation=True)
        assert [args.args[0] for args in gate.call_args_list] == ["plan", "reflect"]
        plan.assert_not_awaited()
        reflect.assert_not_awaited()
        tools.execute_tool.assert_awaited_once()
        assert think.call_args.kwargs["think_input"].current_step_spec is None
        assert state.plan == ["Keep the existing plan"] and state.get_working_memory("last_action_failed") is True
        assert "correct a known refusal" in iteration.reflect_output.evaluation
        assert base._optional_phase_gate is None

    def test_deferred_answer_projection_leaves_the_live_iteration_open(self, bundled_prompt_registry):
        tools = _tool_manager(ToolResult(tool_call_id="unused", content="", is_error=False))
        cycle = _make_cycle(bundled_prompt_registry, tools, _config(PlanMode.ON_FAILURE))
        state = EnhancedAgentState(goal=MODERATE_GOAL, session_id="s")
        live = state.start_iteration(1)
        reply = {
            "choices": [{"message": {"role": "assistant", "content": "Final Answer: Need evidence."},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 7, "total_tokens": 24},
        }
        gate = Mock(return_value="Read the approved policy.")
        projected, note = cycle.project_deferred_answer(
            state, response=reply, text="Final Answer: Need evidence.", provider="openai", model="fixture", gate=gate,
        )
        assert state.current_iteration is live and live.think_output is None and state.iteration_count == 0
        restored = EnhancedAgentState.from_resume_snapshot(projected.to_resume_snapshot())
        [summary] = restored.recent_history_summaries()
        assert restored.iteration_count == 1 and restored.total_tokens_used == 24 and restored.total_tool_calls == 0
        assert not restored.is_finished and restored.final_answer is None and restored.current_iteration is None
        assert summary["observation"]["content"] == note == "Read the approved policy."
        assert summary["action"] is None and summary["tool_result"] is None
        reply["choices"][0]["finish_reason"] = "length"
        assert cycle.project_deferred_answer(
            state, response=reply, text="Final Answer: Need evidence.", provider="openai", model="fixture", gate=gate,
        ) is None
        gate.assert_called_once()

    @pytest.mark.asyncio
    async def test_final_answer_gate_records_nonterminal_feedback_without_an_action(self, bundled_prompt_registry):
        config = _config(PlanMode.ON_FAILURE)
        config.convergence.finalize_when_remaining = 0
        tools = _tool_manager(ToolResult(tool_call_id="unused", content="", is_error=False))
        base = _make_cycle(bundled_prompt_registry, tools, config)
        gate = Mock(side_effect=["The host requires more evidence.", None])
        cycle = base.with_final_answer_gate(gate)
        state = EnhancedAgentState(goal=MODERATE_GOAL, session_id="s")

        async def finish(agent_state, think_input, **_kwargs):
            if agent_state.iteration_count:
                assert "The host requires more evidence." in think_input.history
                assert "premature" not in think_input.history
                assert agent_state.final_answer is None and not agent_state.is_finished
            answer = "complete" if agent_state.iteration_count else "premature"
            agent_state.is_finished = True
            agent_state.final_answer = answer
            agent_state.termination_reason = "final_answer_text"
            return ThinkOutput(thought="finish", is_final_answer=True, final_answer=answer, final_answer_source="text")

        with (
            patch(f"{CYCLE_MODULE}.perceive_phase", AsyncMock(return_value=PerceiveOutput(retrieved_context=[]))),
            patch(f"{CYCLE_MODULE}.think_phase", AsyncMock(side_effect=finish)),
        ):
            updates = [row async for row in cycle.run_streaming(state, "s", max_iterations=2, agents_config=config)]
        assert [row.is_final for row in updates] == [False, True]
        assert updates[0].observation_summary == "The host requires more evidence."
        assert updates[0].stop_reason is None and state.final_answer == "complete"
        assert state.iteration_count == 2 and gate.call_count == 2
        tools.execute_tool.assert_not_awaited()
        assert base._final_answer_gate is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("enabled, resumed", [(True, True), (False, True), (True, False)])
    async def test_replan_shares_bounded_projected_history_with_think(self, bundled_prompt_registry, enabled, resumed):
        mode = PlanMode.ON_FAILURE if resumed else PlanMode.FIRST
        tools = _tool_manager(ToolResult(tool_call_id="unused", content="", is_error=False))
        cycle = _make_cycle(bundled_prompt_registry, tools, _config(mode))
        cycle.max_history_observation_chars = 80
        state = EnhancedAgentState(
            goal=MODERATE_GOAL, session_id="s", plan_repair_evidence=enabled, preserve_snapshot_history=True,
        )
        if resumed:
            previous = state.start_iteration(1)
            previous.observe_output = ObserveOutput(
                observation="Failed check. " + "x" * 90 + "OUTSIDE_BOUND",
            )
            state.complete_iteration(success=False)
            state.set_working_memory("last_action_failed", True)
            state = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())
        plan = AsyncMock(return_value=PlanOutput(plan_steps=["Make the change."]))
        think = AsyncMock(return_value=ThinkOutput(thought="done", is_final_answer=True, final_answer="done"))
        prepare = AsyncMock()
        projection = Mock(side_effect=lambda summary, _: {**summary, "host_projection": "admitted"})
        cycle._prepare_history_projection = prepare
        cycle._history_summary_projection = projection
        with (
            patch(f"{CYCLE_MODULE}.perceive_phase", AsyncMock(return_value=PerceiveOutput(retrieved_context=["Host context."]))),
            patch(f"{CYCLE_MODULE}.plan_phase", plan),
            patch(f"{CYCLE_MODULE}.think_phase", think),
        ):
            await cycle.run_iteration(state, "s")
        request = plan.call_args.kwargs["plan_input"]
        history = think.call_args.kwargs["think_input"].history
        if resumed:
            prepare.assert_awaited_once_with(state, (1,))
            projection.assert_called_once()
            assert '"host_projection": "admitted"' in history and "OUTSIDE_BOUND" not in history
        else:
            prepare.assert_not_awaited()
            assert history == "No previous actions"
        if resumed and enabled:
            assert request.context == f"Host context.\n\nRecent execution evidence:\n{history}"
        else:
            assert request.context == "Host context."

    @pytest.mark.asyncio
    @pytest.mark.parametrize("enabled, schema_limit", [(True, None), (False, None), (True, 0)])
    async def test_plan_hints_follow_the_admitted_tool_inventory(self, bundled_prompt_registry, enabled, schema_limit):
        config = _config(PlanMode.FIRST)
        config.tool_inventory.max_native_tool_schemas = schema_limit
        tools = ToolManager(Mock(), Mock())
        for name in ("batch_read", "blocked_patch", "ordinary_tool"):
            hint = {} if name == "ordinary_tool" else {"planning_guidance": f"  Group work with {name}.\nOne action.  "}
            tools.register_runtime_tool(Tool(name=name, description="Available workspace tool", parameters={}),
                                        f"test.{name}", lambda: None, metadata=hint)
        cycle = _make_cycle(bundled_prompt_registry, tools, config)
        state = EnhancedAgentState(goal=MODERATE_GOAL, session_id="s", plan_tool_guidance=enabled)
        plan = AsyncMock(return_value=PlanOutput(plan_steps=["Make the change."]))
        think = AsyncMock(return_value=ThinkOutput(thought="done", is_final_answer=True, final_answer="done"))
        with (
            tools.restrict_tool_catalog({"batch_read", "ordinary_tool"}),
            patch(f"{CYCLE_MODULE}.perceive_phase", AsyncMock(return_value=PerceiveOutput(retrieved_context=[]))),
            patch(f"{CYCLE_MODULE}.plan_phase", plan),
            patch(f"{CYCLE_MODULE}.think_phase", think),
        ):
            await cycle.run_iteration(state, "s")
        constraints = plan.call_args.kwargs["plan_input"].constraints
        if enabled and schema_limit is None:
            assert constraints.splitlines() == [
                "Admitted tools that can combine work:", "- batch_read: Group work with batch_read. One action.",
            ]
        else:
            assert constraints is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("enabled, capacity, reserve, forced, expected", [
        (True, 6, 2, True, 4),
        (True, 6, 2, False, 6),
        (True, 1, 2, True, 1),
        (False, 6, 2, True, None),
    ])
    async def test_plan_uses_the_action_allowance(
        self, bundled_prompt_registry, streaming, enabled, capacity, reserve, forced, expected,
    ):
        config = _config(PlanMode.FIRST)
        config.convergence.finalize_when_remaining = reserve
        config.convergence.forced_finalize_enabled = forced
        config.convergence.require_final_answer = True
        tools = _tool_manager(ToolResult(tool_call_id="unused", content="", is_error=False))
        cycle = _make_cycle(bundled_prompt_registry, tools, config)
        state = EnhancedAgentState(goal=MODERATE_GOAL, session_id="s", plan_action_budget=enabled)
        plan = AsyncMock(return_value=PlanOutput(plan_steps=["Make the change."]))

        async def finish(agent_state, **_kwargs):
            agent_state.final_answer = "done"
            return ThinkOutput(thought="done", is_final_answer=True, final_answer="done")

        think = AsyncMock(side_effect=finish)
        with (
            patch(f"{CYCLE_MODULE}.perceive_phase", AsyncMock(return_value=PerceiveOutput(retrieved_context=[]))),
            patch(f"{CYCLE_MODULE}.plan_phase", plan),
            patch(f"{CYCLE_MODULE}.think_phase", think),
        ):
            if streaming:
                async for _ in cycle.run_streaming(state, "s", max_iterations=capacity, agents_config=config):
                    pass
            else:
                await cycle.run_until_complete(state, "s", max_iterations=capacity, agents_config=config)
        plan.assert_called_once()
        request = plan.call_args.kwargs["plan_input"]
        if expected is None:
            assert request.constraints is None
        else:
            messages = _generate_planning_messages(request, bundled_prompt_registry)
            assert f"remaining execution allowance is {expected} action" in messages[-1].content
            assert "leave that check to the host" in messages[-1].content
        assert think.call_args.kwargs["think_input"].remaining_steps == capacity

    async def _run(self, goal, think_outputs, bundled_prompt_registry, config, tool_result=None):
        tool_manager = _tool_manager(
            tool_result or ToolResult(tool_call_id="c1", content="4", is_error=False)
        )
        cycle = _make_cycle(bundled_prompt_registry, tool_manager, config)
        state = EnhancedAgentState(goal=goal, session_id="s")

        plan_mock = AsyncMock(return_value=PlanOutput(plan_steps=["do it"], reasoning="r"))
        with (
            patch(
                f"{CYCLE_MODULE}.perceive_phase",
                AsyncMock(return_value=PerceiveOutput(retrieved_context=[])),
            ),
            patch(f"{CYCLE_MODULE}.plan_phase", plan_mock),
            patch(f"{CYCLE_MODULE}.think_phase", AsyncMock(side_effect=think_outputs)),
            patch(
                f"{CYCLE_MODULE}.reflect_phase",
                AsyncMock(
                    return_value=ReflectOutput(evaluation="ok", progress_estimate=0.5)
                ),
            ),
        ):
            for _ in think_outputs:
                await cycle.run_iteration(
                    agent_state=state, session_id="s", skip_validation=True
                )
        return plan_mock, state

    @pytest.mark.asyncio
    async def test_simple_goal_skips_plan_phase(self, bundled_prompt_registry):
        plan_mock, _ = await self._run(
            SIMPLE_GOAL,
            [ThinkOutput(thought="direct", is_final_answer=True, final_answer="4")],
            bundled_prompt_registry,
            _config(PlanMode.COMPLEX_ONLY),
        )
        plan_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_complex_goal_runs_plan_phase_and_stamps_baseline(
        self, bundled_prompt_registry
    ):
        plan_mock, state = await self._run(
            COMPLEX_GOAL,
            [ThinkOutput(thought="direct", is_final_answer=True, final_answer="done")],
            bundled_prompt_registry,
            _config(PlanMode.COMPLEX_ONLY),
        )
        plan_mock.assert_called_once()
        assert state.get_working_memory("initial_plan_version") == state.plan_version

    @pytest.mark.asyncio
    async def test_last_action_failed_flag_tracks_act_result(self, bundled_prompt_registry):
        failing = ToolResult(tool_call_id="c1", content="boom", is_error=True)
        _plan_mock, state = await self._run(
            SIMPLE_GOAL,
            [
                ThinkOutput(
                    thought="try",
                    proposed_action=ToolCall(
                        id="c1", name="calculator", arguments={"expression": "1/0"}
                    ),
                )
            ],
            bundled_prompt_registry,
            _config(PlanMode.COMPLEX_ONLY, escalation=False),
            tool_result=failing,
        )
        assert state.get_working_memory("last_action_failed") is True

        _plan_mock, state = await self._run(
            SIMPLE_GOAL,
            [
                ThinkOutput(
                    thought="try",
                    proposed_action=ToolCall(
                        id="c1", name="calculator", arguments={"expression": "2+2"}
                    ),
                )
            ],
            bundled_prompt_registry,
            _config(PlanMode.COMPLEX_ONLY, escalation=False),
        )
        assert state.get_working_memory("last_action_failed") is False

    @pytest.mark.asyncio
    async def test_failure_escalation_plans_on_next_iteration(self, bundled_prompt_registry):
        failing = ToolResult(tool_call_id="c1", content="boom", is_error=True)
        think_outputs = [
            ThinkOutput(
                thought="try",
                proposed_action=ToolCall(
                    id="c1", name="calculator", arguments={"expression": "1/0"}
                ),
            ),
            ThinkOutput(
                thought="retry differently",
                proposed_action=ToolCall(
                    id="c2", name="calculator", arguments={"expression": "1/1"}
                ),
            ),
        ]
        plan_mock, _ = await self._run(
            SIMPLE_GOAL,
            think_outputs,
            bundled_prompt_registry,
            _config(PlanMode.COMPLEX_ONLY, escalation=True),
            tool_result=failing,
        )
        # Iteration 1: gate closed (simple goal). Iteration 2: escalation
        # (failed observation + empty plan) triggers exactly one PLAN.
        plan_mock.assert_called_once()


# =============================================================================
# Replan cap (UPDATE phase)
# =============================================================================


def _replan_reflection(new_plan: list[str]) -> ReflectOutput:
    return ReflectOutput(
        evaluation="needs a new plan",
        progress_estimate=0.5,
        plan_needs_update=True,
        updated_plan=new_plan,
    )


class TestReplanCap:
    @pytest.mark.asyncio
    async def test_cap_allows_max_replans_then_exhausts(self):
        state = _state(MODERATE_GOAL, plan=["original"])
        state.plan_version = 1
        state.set_working_memory("initial_plan_version", 1)
        config = AgentsConfig()  # max_replans=3

        for i in range(3):
            await update_phase(
                agent_state=state,
                update_input=UpdateInput(
                    reflection=_replan_reflection([f"step {i}"]), current_state=state
                ),
                agents_config=config,
            )
            assert state.plan == [f"step {i}"]

        assert state.plan_version == 4
        assert not state.get_working_memory("replan_budget_exhausted", False)

        await update_phase(
            agent_state=state,
            update_input=UpdateInput(
                reflection=_replan_reflection(["blocked"]), current_state=state
            ),
            agents_config=config,
        )

        assert state.plan == ["step 2"]  # unchanged
        assert state.plan_version == 4
        assert state.get_working_memory("replan_budget_exhausted") is True

    @pytest.mark.asyncio
    async def test_zero_budget_blocks_first_replan(self):
        state = _state(MODERATE_GOAL, plan=["original"])
        state.plan_version = 1
        state.set_working_memory("initial_plan_version", 1)
        config = AgentsConfig()
        config.planning.max_replans = 0

        await update_phase(
            agent_state=state,
            update_input=UpdateInput(
                reflection=_replan_reflection(["blocked"]), current_state=state
            ),
            agents_config=config,
        )

        assert state.plan == ["original"]
        assert state.get_working_memory("replan_budget_exhausted") is True

    @pytest.mark.asyncio
    async def test_missing_baseline_uses_current_version(self):
        """A plan seeded outside the PLAN phase has no recorded baseline —
        the current version becomes it, so the budget still applies."""
        state = _state(MODERATE_GOAL, plan=["seeded"])
        state.plan_version = 2
        config = AgentsConfig()

        await update_phase(
            agent_state=state,
            update_input=UpdateInput(
                reflection=_replan_reflection(["updated"]), current_state=state
            ),
            agents_config=config,
        )

        assert state.plan == ["updated"]
        assert state.get_working_memory("initial_plan_version") == 2

    @pytest.mark.asyncio
    async def test_update_phase_without_agents_config_defaults(self):
        state = _state(MODERATE_GOAL, plan=["original"])
        state.plan_version = 1

        await update_phase(
            agent_state=state,
            update_input=UpdateInput(
                reflection=_replan_reflection(["updated"]), current_state=state
            ),
        )

        assert state.plan == ["updated"]


# =============================================================================
# Empty-plan rendering (the gated PLAN leaves simple goals plan-less)
# =============================================================================


class TestEmptyPlanRendering:
    def test_reflect_messages_render_with_empty_plan(self, bundled_prompt_registry):
        from llmcore.agents.cognitive.phases.reflect import _generate_reflection_messages

        messages = _generate_reflection_messages(
            reflect_input=ReflectInput(
                goal=SIMPLE_GOAL,
                plan=[],
                current_step_index=0,
                last_action=None,
                observation="tool output",
                iteration_number=1,
            ),
            prompt_registry=bundled_prompt_registry,
        )
        rendered = "\n".join(m.content for m in messages)
        assert "CURRENT PLAN:" in rendered
        assert "EVALUATION:" in rendered

    def test_think_messages_render_with_fallback_step(self, bundled_prompt_registry):
        from llmcore.agents.cognitive.phases.think import _generate_thinking_messages

        state = EnhancedAgentState(goal=SIMPLE_GOAL)
        messages = _generate_thinking_messages(
            think_input=ThinkInput(goal=SIMPLE_GOAL, current_step="Complete the goal"),
            agent_state=state,
            prompt_registry=bundled_prompt_registry,
        )
        rendered = "\n".join(m.content for m in messages)
        assert "Complete the goal" in rendered


# =============================================================================
# Config surface
# =============================================================================


class TestPlanningConfig:
    def test_defaults(self):
        config = AgentsConfig()
        assert isinstance(config.planning, PlanningConfig)
        assert config.planning.mode is PlanMode.COMPLEX_ONLY
        assert config.planning.max_replans == 3
        assert config.planning.plan_on_failure_escalation is True

    def test_plan_mode_members(self):
        assert {m.value for m in PlanMode} == {
            "always",
            "first",
            "complex_only",
            "on_failure",
        }
