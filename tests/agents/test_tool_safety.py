"""The calculator, typed tool failures, the per-manager tool registry and agent modes.

Four things an agent host relies on:

- the calculator computes arithmetic and nothing else;
- a tool that failed is reported as a failure (``is_error`` and ``error_type``),
  and a tool that succeeded is not, whatever its output says;
- a callable registered with one ``ToolManager`` cannot be run or replaced
  through another;
- a mode that is not implemented is refused when it is chosen, not at ``run``.
"""

from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from llmcore.agents import tools as tools_module
from llmcore.agents.manager import AgentMode, EnhancedAgentManager
from llmcore.agents.tools import ToolManager, calculator, episodic_search, semantic_search
from llmcore.exceptions import AgentModeNotAvailableError, LLMCoreError, ToolExecutionError
from llmcore.models import Tool, ToolCall, ToolFailure


def _tool(name: str) -> Tool:
    return Tool(name=name, description=name, parameters={"type": "object", "properties": {}})


def _manager() -> ToolManager:
    return ToolManager(MagicMock(), MagicMock())


# --------------------------------------------------------------------------- calculator


class TestCalculatorComputes:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("2 + 2 * 3", "8"),
            ("(2 + 2) * 3", "12"),
            ("7 // 2", "3"),
            ("7 % 4", "3"),
            ("-3 + +5", "2"),
            ("2 ** 10", "1024"),
            ("pow(2, 10)", "1024"),
            ("sqrt(16)", "4.0"),
            ("abs(-3)", "3"),
            ("round(3.14159, 2)", "3.14"),
            ("max(1, 5, 3)", "5"),
            ("sum([1, 2, 3])", "6"),
            ("min((4, 2, 9))", "2"),
            ("log10(1000)", "3.0"),
            ("log(8, 2)", "3.0"),
            ("1e3 / 4", "250.0"),
            ("1 < 2 <= 2", "True"),
            ("3 == 4", "False"),
        ],
    )
    def test_arithmetic(self, expression, expected):
        assert calculator(expression) == expected

    def test_constants(self):
        assert calculator("pi").startswith("3.14159")
        assert calculator("e").startswith("2.71828")
        assert float(calculator("sin(pi / 2)")) == pytest.approx(1.0)


class TestCalculatorRefuses:
    """Each of these ran, or could be made to run, under the filtered ``eval``."""

    @pytest.mark.parametrize(
        "expression",
        [
            # The old filter removed "__" and then "import", which rebuilt the
            # dunders in this one and reached every loaded class.
            "()._import_class_import_._import_name_import_",
            "[c for c in ()._import_class_import_._import_base_import_._import_subclasses_import_()]",
            "().__class__",
            "__import__('os').system('true')",
            "(1).real",
            "[1, 2][0]",
            "[x for x in (1, 2)]",
            "(lambda: 1)()",
            "'a' * 3",
            "open",
            "print(1)",
            "sqrt.__name__",
            "abs(x=1)",
            "True",
            "1 if 1 else 2",
            "1 and 2",
            "1; 2",
            "",
        ],
    )
    def test_anything_but_arithmetic(self, expression):
        with pytest.raises(ToolExecutionError) as caught:
            calculator(expression)
        assert caught.value.kind == "invalid_arguments"
        assert caught.value.tool_name == "calculator"
        assert str(caught.value).startswith("Calculation error:")

    def test_a_power_too_large_to_be_worth_computing(self):
        for expression in ("9 ** 9 ** 9", "pow(9, 10 ** 6)", "(9 ** 1000) ** 1000"):
            with pytest.raises(ToolExecutionError, match="too large"):
                calculator(expression)

    def test_powers_of_one_and_zero_are_not_refused(self):
        assert calculator("1 ** 10 ** 9") == "1"
        assert calculator("0 ** 10 ** 9") == "0"

    def test_an_expression_that_is_too_long(self):
        with pytest.raises(ToolExecutionError, match="longer than"):
            calculator("1+" * 600 + "1")

    def test_deep_nesting_is_refused_and_does_not_crash(self):
        with pytest.raises(ToolExecutionError):
            calculator("-" * 990 + "1")

    def test_failed_arithmetic_is_an_execution_failure(self):
        with pytest.raises(ToolExecutionError) as caught:
            calculator("1 / 0")
        assert caught.value.kind == "execution_failed"

    def test_no_eval_in_the_module(self):
        """The guarantee is structural: there is no ``eval`` call to filter."""
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(tools_module))
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert not called & {"eval", "exec", "compile"}


# ------------------------------------------------------------------ typed tool failures


class TestToolFailuresAreTyped:
    @pytest.mark.asyncio
    async def test_unknown_tool(self):
        result = await _manager().execute_tool(ToolCall(id="c1", name="nope", arguments={}))
        assert (result.is_error, result.error_type) == (True, "unknown_tool")
        assert result.content.startswith("ERROR:")

    @pytest.mark.asyncio
    async def test_arguments_that_do_not_fit(self):
        manager = _manager()
        manager.register_runtime_tool(_tool("add"), "tests.safety.add", lambda a, b: a + b)
        result = await manager.execute_tool(ToolCall(id="c1", name="add", arguments={"a": 1}))
        assert (result.is_error, result.error_type) == (True, "invalid_arguments")
        assert "Invalid arguments for tool 'add'" in result.content

    @pytest.mark.asyncio
    async def test_a_type_error_inside_the_tool_is_not_an_argument_error(self):
        manager = _manager()

        def concat(a):
            return a + 1  # TypeError for a string, raised while the tool runs

        manager.register_runtime_tool(_tool("concat"), "tests.safety.concat", concat)
        result = await manager.execute_tool(ToolCall(id="c1", name="concat", arguments={"a": "x"}))
        assert (result.is_error, result.error_type) == (True, "execution_failed")

    @pytest.mark.asyncio
    async def test_a_tool_that_raises(self):
        manager = _manager()

        async def boom():
            raise RuntimeError("disk on fire")

        manager.register_runtime_tool(_tool("boom"), "tests.safety.boom", boom)
        result = await manager.execute_tool(ToolCall(id="c1", name="boom", arguments={}))
        assert (result.is_error, result.error_type) == (True, "execution_failed")
        assert "disk on fire" in result.content

    @pytest.mark.asyncio
    async def test_a_tool_chooses_its_own_failure_kind(self):
        manager = _manager()

        def picky():
            raise ToolExecutionError("not like that", kind="invalid_arguments")

        manager.register_runtime_tool(_tool("picky"), "tests.safety.picky", picky)
        result = await manager.execute_tool(ToolCall(id="c1", name="picky", arguments={}))
        assert (result.is_error, result.error_type) == (True, "invalid_arguments")
        assert result.content == "ERROR: not like that"

    @pytest.mark.asyncio
    async def test_a_returned_tool_failure(self):
        manager = _manager()
        manager.register_runtime_tool(
            _tool("read"), "tests.safety.read", lambda: ToolFailure("ERROR: File not found: a.txt")
        )
        result = await manager.execute_tool(ToolCall(id="c1", name="read", arguments={}))
        assert (result.is_error, result.error_type) == (True, "tool_reported")
        assert result.content == "ERROR: File not found: a.txt"

    @pytest.mark.asyncio
    async def test_output_that_only_reads_like_an_error_is_a_success(self):
        """``grep ERROR: app.log`` succeeded. Its output is not a tool failure."""
        manager = _manager()
        manager.register_runtime_tool(
            _tool("shell"), "tests.safety.shell", lambda: "ERROR: line 3 of app.log"
        )
        result = await manager.execute_tool(ToolCall(id="c1", name="shell", arguments={}))
        assert (result.is_error, result.error_type) == (False, None)

    @pytest.mark.asyncio
    async def test_the_calculator_through_the_manager(self):
        manager = _manager()
        manager.load_default_tools()
        good = await manager.execute_tool(
            ToolCall(id="c1", name="calculator", arguments={"expression": "6 * 7"})
        )
        bad = await manager.execute_tool(
            ToolCall(id="c2", name="calculator", arguments={"expression": "().__class__"})
        )
        assert (good.content, good.is_error) == ("42", False)
        assert (bad.is_error, bad.error_type) == (True, "invalid_arguments")
        assert bad.content.startswith("ERROR: Calculation error:")

    @pytest.mark.asyncio
    async def test_a_failed_search_is_a_failure_and_not_a_result(self):
        memory = MagicMock()
        memory.search_semantic = AsyncMock(side_effect=RuntimeError("vector store down"))
        storage = MagicMock()
        storage.search_episodes = AsyncMock(side_effect=RuntimeError("database down"))

        with pytest.raises(ToolExecutionError, match="vector store down"):
            await semantic_search("q", memory)
        with pytest.raises(ToolExecutionError, match="database down"):
            await episodic_search("q", storage)

        manager = ToolManager(memory, storage)
        manager.load_default_tools()
        result = await manager.execute_tool(
            ToolCall(id="c1", name="semantic_search", arguments={"query": "q"})
        )
        assert (result.is_error, result.error_type) == (True, "execution_failed")
        assert result.content == "ERROR: Search error: vector store down"

    @pytest.mark.asyncio
    async def test_an_empty_search_is_still_a_success(self):
        memory = MagicMock()
        memory.search_semantic = AsyncMock(return_value=[])
        assert await semantic_search("q", memory) == "No relevant results found."

    def test_a_tool_failure_is_still_text(self):
        failure = ToolFailure("ERROR: nope")
        assert failure == "ERROR: nope"
        assert failure.startswith("ERROR:")
        assert failure.kind == "tool_reported"
        assert ToolFailure("x", kind="invalid_arguments").kind == "invalid_arguments"

    @pytest.mark.asyncio
    async def test_sandbox_tools_report_failures_as_tool_failures(self):
        from llmcore.agents.sandbox import tools as sandbox_tools

        sandbox_tools.clear_active_sandbox()
        outcome = await sandbox_tools.execute_shell("true")
        assert isinstance(outcome, ToolFailure)
        assert outcome.startswith("ERROR:")


# ------------------------------------------------------------ per-manager tool registry


class TestRuntimeToolsBelongToOneManager:
    @pytest.mark.asyncio
    async def test_two_managers_use_the_same_key_for_different_callables(self):
        first, second = _manager(), _manager()
        first.register_runtime_tool(_tool("who"), "tests.safety.shared", lambda: "first")
        second.register_runtime_tool(_tool("who"), "tests.safety.shared", lambda: "second")

        call = ToolCall(id="c1", name="who", arguments={})
        assert (await first.execute_tool(call)).content == "first"
        assert (await second.execute_tool(call)).content == "second"

    def test_nothing_is_added_to_the_shared_registry(self):
        before = dict(tools_module._IMPLEMENTATION_REGISTRY)
        _manager().register_runtime_tool(_tool("x"), "tests.safety.private", lambda: "x")
        assert tools_module._IMPLEMENTATION_REGISTRY == before
        assert "tests.safety.private" not in tools_module.get_registered_implementations()

    @pytest.mark.asyncio
    async def test_another_manager_cannot_run_it(self):
        owner, other = _manager(), _manager()
        owner.register_runtime_tool(_tool("secret"), "tests.safety.owned", lambda: "owner only")
        # The other manager maps a tool to the same key without the callable.
        other._tool_definitions.append(_tool("secret"))
        other._implementation_map["secret"] = "tests.safety.owned"

        result = await other.execute_tool(ToolCall(id="c1", name="secret", arguments={}))
        assert (result.is_error, result.error_type) == (True, "unknown_tool")
        assert "owner only" not in result.content

    @pytest.mark.asyncio
    async def test_a_built_in_key_can_be_replaced_for_one_manager_only(self):
        key = "llmcore.tools.calculation.calculator"
        builtin = tools_module._IMPLEMENTATION_REGISTRY[key]
        custom, plain = _manager(), _manager()
        plain.load_default_tools()
        custom.register_runtime_tool(_tool("calculator"), key, lambda expression: "custom")

        call = ToolCall(id="c1", name="calculator", arguments={"expression": "1 + 1"})
        assert (await custom.execute_tool(call)).content == "custom"
        assert (await plain.execute_tool(call)).content == "2"
        assert tools_module._IMPLEMENTATION_REGISTRY[key] is builtin

    def test_replace_false_still_refuses_a_built_in_key(self):
        with pytest.raises(ValueError, match="Implementation key"):
            _manager().register_runtime_tool(
                _tool("calc2"),
                "llmcore.tools.calculation.calculator",
                lambda expression: "x",
                replace=False,
            )

    @pytest.mark.asyncio
    async def test_reloading_tools_keeps_the_managers_own_callables(self):
        manager = _manager()
        manager.register_runtime_tool(_tool("mine"), "tests.safety.kept", lambda: "kept")
        manager.load_default_tools()  # replaces the definitions, not the callables
        manager.register_runtime_tool(_tool("mine"), "tests.safety.kept", lambda: "kept again")
        result = await manager.execute_tool(ToolCall(id="c1", name="mine", arguments={}))
        assert result.content == "kept again"

    @pytest.mark.asyncio
    async def test_database_rows_may_name_a_key_this_manager_owns(self):
        manager = _manager()
        manager.register_runtime_tool(_tool("host_tool"), "tests.safety.db", lambda: "from host")

        row = MagicMock()
        row.name = "host_tool"
        row.description = "A host tool"
        row.parameters_schema = {"type": "object", "properties": {}}
        row.implementation_key = "tests.safety.db"
        session = MagicMock()
        session.execute = AsyncMock(return_value=MagicMock(fetchall=lambda: [row]))

        await manager.load_tools_for_run(session)
        result = await manager.execute_tool(ToolCall(id="c1", name="host_tool", arguments={}))
        assert result.content == "from host"

        # A manager that does not own the key refuses the same row.
        with pytest.raises(LLMCoreError, match="invalid implementation key"):
            await _manager().load_tools_for_run(session)


# ------------------------------------------------------------------------- agent modes


class TestTheReservedAgentMode:
    @pytest.fixture
    def components(self):
        memory, storage = Mock(), Mock()
        memory.retrieve_relevant_context = AsyncMock(return_value=[])
        memory.store_memory = AsyncMock(return_value=None)
        storage.add_episode = AsyncMock(return_value=None)
        storage.get_episodes = AsyncMock(return_value=[])
        return {"provider_manager": Mock(), "memory_manager": memory, "storage_manager": storage}

    def test_available_modes(self):
        assert AgentMode.available() == [AgentMode.SINGLE, AgentMode.LEGACY]
        assert AgentMode.MULTI.is_available is False
        assert AgentMode.MULTI.value == "multi"  # the name stays importable

    def test_it_is_refused_when_the_manager_is_created(self, components):
        with pytest.raises(AgentModeNotAvailableError) as caught:
            EnhancedAgentManager(**components, default_mode=AgentMode.MULTI)
        assert caught.value.mode == "multi"
        assert caught.value.available == ["single", "legacy"]
        assert "single, legacy" in str(caught.value)

    def test_the_error_is_both_an_llmcore_error_and_not_implemented(self, components):
        """Callers written against the old behaviour caught ``NotImplementedError``."""
        with pytest.raises(NotImplementedError):
            EnhancedAgentManager(**components, default_mode=AgentMode.MULTI)
        with pytest.raises(LLMCoreError):
            EnhancedAgentManager(**components, default_mode=AgentMode.MULTI)

    def test_it_is_refused_as_a_new_default(self, components):
        manager = EnhancedAgentManager(**components)
        with pytest.raises(AgentModeNotAvailableError):
            manager.set_default_mode(AgentMode.MULTI)
        assert manager.default_mode == AgentMode.SINGLE

    @pytest.mark.asyncio
    async def test_it_is_refused_at_run_before_anything_starts(self, components):
        manager = EnhancedAgentManager(**components)
        manager.single_agent.run = AsyncMock()
        with pytest.raises(AgentModeNotAvailableError):
            await manager.run(goal="anything", mode=AgentMode.MULTI)
        manager.single_agent.run.assert_not_called()

    def test_capabilities_list_only_what_runs(self, components):
        capabilities = EnhancedAgentManager(**components).get_capabilities()
        assert capabilities["modes"] == ["single", "legacy"]
        assert capabilities["unavailable_modes"] == ["multi"]
