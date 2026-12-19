import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from llmcore.agents.tools import ToolManager
from llmcore.models import Tool, ToolCall


@pytest.mark.asyncio
async def test_catalog_restriction_is_task_local_and_cannot_widen():
    manager = ToolManager(MagicMock(), MagicMock())
    ran = []
    for name in ("read", "edit"):
        manager.register_runtime_tool(
            Tool(name=name, description=name, parameters={}),
            f"tests.scope.{name}", lambda selected=name: ran.append(selected) or selected,
        )
    allowed_ready = asyncio.Event()
    empty_checked = asyncio.Event()

    def project(tool):
        tool.parameters["required"] = ["path"]
        return tool.model_copy(update={"description": "Scoped read"})

    async def use_read_scope():
        with manager.restrict_tool_catalog(["read"]), manager.project_tool_definitions(project):
            assert not manager.allows_legacy_activities
            allowed_ready.set()
            await empty_checked.wait()
            assert manager.get_tool_names() == ["read"]
            assert [tool.name for tool in manager.get_tool_definitions(["edit", "read"])] == ["read"]
            assert manager.get_tool_definitions()[0].parameters == {"required": ["path"]}
            with manager.project_tool_definitions(lambda tool: tool.model_copy(update={"description": tool.description + " only"})):
                assert manager.get_tool_definitions()[0].description == "Scoped read only"
            assert [tool["name"] for tool in manager.get_tool_inventory()] == ["read"]
            assert not manager.is_tool_loaded("edit")
            with pytest.raises(RuntimeError), manager.restrict_tool_catalog(["edit"]):
                assert manager.get_tool_definitions() == []
                raise RuntimeError("exit nested scope")
            assert manager.get_tool_names() == ["read"]
            refused = await manager.execute_tool(ToolCall(id="1", name="edit", arguments={}))
            assert refused.is_error and refused.error_type == "unknown_tool"
            accepted = await manager.execute_tool(ToolCall(id="2", name="read", arguments={}))
            assert not accepted.is_error

    async def use_empty_scope():
        await allowed_ready.wait()
        assert [tool.parameters for tool in manager.get_tool_definitions()] == [{}, {}]
        with manager.restrict_tool_catalog([]):
            assert manager.get_tool_names() == []
            assert manager.get_tool_inventory() == []
        empty_checked.set()

    async with asyncio.timeout(5):
        await asyncio.gather(use_read_scope(), use_empty_scope())
    assert manager.get_tool_names() == ["read", "edit"]
    assert manager.get_tool_definitions()[0].parameters == {}
    assert manager.allows_legacy_activities
    assert ran == ["read"]


def test_registered_activity_protocol_uses_the_same_scoped_catalog():
    from llmcore.agents.cognitive.phases.think import _activity_protocol_names, _tool_call_from_activity_request

    manager = ToolManager(MagicMock(), MagicMock())
    manager.register_runtime_tool(
        Tool(name="web_search", description="Host-provided search", parameters={}),
        "tests.scope.web_search", lambda: "search",
    )
    request = SimpleNamespace(activity="web_search", parameters={})
    assert "file_delete" in _activity_protocol_names(manager)
    assert _tool_call_from_activity_request([request], manager) is None
    manager.registered_activities_only = True
    with manager.restrict_tool_catalog(["web_search"]):
        assert _activity_protocol_names(manager) == ["web_search"]
        assert _tool_call_from_activity_request([request], manager).name == "web_search"
    with manager.restrict_tool_catalog([]):
        assert _activity_protocol_names(manager) == []
        assert _tool_call_from_activity_request([request], manager) is None


@pytest.mark.asyncio
async def test_host_only_xml_cannot_reenable_legacy_activity_execution(bundled_prompt_registry):
    from llmcore.agents.cognitive.models import EnhancedAgentState, ThinkInput
    from llmcore.agents.cognitive.phases.think import _think_phase_with_activities
    from llmcore.config.agents_config import AgentsConfig

    manager = ToolManager(MagicMock(), MagicMock())
    state = EnhancedAgentState(goal="Answer from the evidence")
    state.set_working_memory("using_activity_fallback", True)
    provider = SimpleNamespace(
        chat_completion=AsyncMock(return_value={}),
        extract_response_content=lambda _: (
            "<activity_request><activity>file_read</activity>"
            "<parameters><path>draft.txt</path></parameters></activity_request>"
        ),
    )
    with manager.restrict_tool_catalog([]):
        output = await _think_phase_with_activities(
            state, ThinkInput(goal=state.goal, current_step="Answer"), object(), provider, "fixture",
            bundled_prompt_registry, manager, AgentsConfig(), None, None,
        )
    assert output.proposed_action is None and not output.using_activity_fallback
    assert state.get_working_memory("using_activity_fallback") is False
    wire_messages = provider.chat_completion.await_args.kwargs["context"]
    assert "file_read" not in "\n".join(message.content for message in wire_messages)


@pytest.mark.asyncio
async def test_register_runtime_tool_executes_async_callable():
    manager = ToolManager(MagicMock(), MagicMock())

    async def echo(value: str) -> str:
        return f"echo:{value}"

    manager.register_runtime_tool(
        Tool(
            name="echo",
            description="Echo a value",
            parameters={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
        ),
        "tests.runtime.echo",
        echo,
    )

    result = await manager.execute_tool(
        ToolCall(id="call-1", name="echo", arguments={"value": "x"})
    )

    assert result.is_error is False
    assert result.content == "echo:x"


def test_register_runtime_tool_rejects_duplicates_when_replace_false():
    manager = ToolManager(MagicMock(), MagicMock())
    tool = Tool(name="echo", description="Echo", parameters={})

    manager.register_runtime_tool(tool, "tests.runtime.duplicate", lambda: "one")

    with pytest.raises(ValueError, match="Implementation key"):
        manager.register_runtime_tool(
            tool,
            "tests.runtime.duplicate",
            lambda: "two",
            replace=False,
        )

    with pytest.raises(ValueError, match="Tool 'echo'"):
        manager.register_runtime_tool(
            tool,
            "tests.runtime.other",
            lambda: "two",
            replace=False,
        )


@pytest.mark.asyncio
async def test_register_runtime_tool_replaces_existing_tool_mapping():
    manager = ToolManager(MagicMock(), MagicMock())
    tool = Tool(name="echo", description="Echo", parameters={})

    manager.register_runtime_tool(tool, "tests.runtime.replace.one", lambda: "one")
    manager.register_runtime_tool(tool, "tests.runtime.replace.two", lambda: "two")

    result = await manager.execute_tool(ToolCall(id="call-1", name="echo", arguments={}))

    assert result.is_error is False
    assert result.content == "two"
    assert manager.get_implementation_key("echo") == "tests.runtime.replace.two"



def test_tool_inventory_is_lightweight_and_selects_full_schemas():
    manager = ToolManager(MagicMock(), MagicMock())
    tool = Tool(
        name="long_tool",
        description="A" * 240,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
    )
    manager.register_runtime_tool(tool, "tests.runtime.inventory", lambda: "ok")

    inventory = manager.get_tool_inventory(max_description_chars=60)

    assert inventory == [
        {
            "name": "long_tool",
            "description": "A" * 46 + "...[truncated]",
            "implementation_key": "tests.runtime.inventory",
            "parameter_names": ["path", "limit"],
            "required_parameters": ["path"],
        }
    ]
    assert manager.get_tool_definitions(["long_tool"]) == [tool]
    assert manager.get_tool_definitions(["missing"]) == []


def test_tool_inventory_can_include_full_parameters_on_request():
    manager = ToolManager(MagicMock(), MagicMock())
    parameters = {"type": "object", "properties": {"value": {"type": "string"}}}
    manager.register_runtime_tool(
        Tool(name="echo", description="Echo", parameters=parameters),
        "tests.runtime.inventory.parameters",
        lambda: "ok",
    )

    inventory = manager.get_tool_inventory(include_parameters=True)

    assert inventory[0]["parameters"] == parameters


def test_tool_inventory_includes_runtime_metadata_without_changing_tool_schema():
    manager = ToolManager(MagicMock(), MagicMock())
    tool = Tool(name="delete_file", description="Delete a file", parameters={})

    manager.register_runtime_tool(
        tool,
        "tests.runtime.inventory.metadata",
        lambda: "ok",
        metadata={
            "source": "wairu.plugin",
            "requires_approval": True,
            "risk_level": "high",
            "owasp": ["A01:2021-Broken Access Control"],
            "permissions": ["write_fs"],
            "execution_target": "local",
            "tags": ["filesystem"],
        },
    )

    inventory = manager.get_tool_inventory()

    assert manager.get_tool_definitions(["delete_file"]) == [tool]
    assert inventory[0]["requires_approval"] is True
    assert inventory[0]["risk_level"] == "high"
    assert inventory[0]["owasp"] == ["A01:2021-Broken Access Control"]
    assert inventory[0]["permissions"] == ["write_fs"]
    assert inventory[0]["execution_target"] == "local"
    assert inventory[0]["source"] == "wairu.plugin"
    assert inventory[0]["tags"] == ["filesystem"]
    assert inventory[0]["metadata"]["requires_approval"] is True
