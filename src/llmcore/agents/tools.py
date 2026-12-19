# src/llmcore/agents/tools.py
"""
Tool Management for LLMCore Agents.

This module provides the ToolManager which handles the registration, validation,
and execution of tools available to agents. Tools are the actions that agents
can take to interact with the external world.

UPDATED: Now supports dynamic registration of sandbox tools for isolated
code execution. Sandbox tools run inside Docker/VM containers.

Security Model:
    - Only registered functions can be executed: the built-in ones in
      _IMPLEMENTATION_REGISTRY, shared by the process, and the ones a host
      gave to one ToolManager with register_runtime_tool, which only that
      manager can run
    - Tool definitions are loaded from database per-tenant
    - Implementation keys map tool names to actual functions
    - Sandbox tools execute in isolated environments (when sandbox is active)

Failures:
    - A tool that cannot do its work raises ToolExecutionError or returns a
      ToolFailure. execute_tool reports either, and any other exception, as a
      ToolResult with is_error=True and an error_type.
"""

import ast
import asyncio
import inspect
import logging
import math
import operator
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ..exceptions import LLMCoreError, ToolExecutionError
from ..memory.manager import MemoryManager
from ..models import Tool, ToolCall, ToolFailure, ToolResult
from ..storage.manager import StorageManager

logger = logging.getLogger(__name__)


# =============================================================================
# BUILT-IN TOOL IMPLEMENTATIONS
# =============================================================================


async def semantic_search(
    query: str, memory_manager: MemoryManager, top_k: int = 5, collection_name: str | None = None
) -> str:
    """
    Search the knowledge base (vector store) for relevant information.

    Args:
        query: The search query
        memory_manager: MemoryManager instance for retrieval
        top_k: Number of results to return
        collection_name: Optional collection to search

    Returns:
        Formatted search results as a string

    Raises:
        ToolExecutionError: If the search could not be run.
    """
    logger.debug(f"Semantic search: {query}")

    try:
        results = await memory_manager.search_semantic(
            query=query, top_k=top_k, collection_name=collection_name
        )

        if not results:
            return "No relevant results found."

        formatted = []
        for i, result in enumerate(results, 1):
            content = result.get("content", "")[:500]
            score = result.get("score", 0)
            formatted.append(f"[{i}] (score: {score:.2f}) {content}")

        return "\n\n".join(formatted)

    except Exception as e:
        logger.error(f"Semantic search failed: {e}")
        raise ToolExecutionError(f"Search error: {e!s}", tool_name="semantic_search") from e


async def episodic_search(
    query: str, storage_manager: StorageManager, session_id: str | None = None, limit: int = 10
) -> str:
    """
    Search past experiences and interactions in episodic memory.

    Args:
        query: The search query
        storage_manager: StorageManager instance
        session_id: Optional session to filter by
        limit: Maximum results to return

    Returns:
        Formatted episodic memories as a string

    Raises:
        ToolExecutionError: If the search could not be run.
    """
    logger.debug(f"Episodic search: {query}")

    try:
        results = await storage_manager.search_episodes(
            query=query, session_id=session_id, limit=limit
        )

        if not results:
            return "No relevant past experiences found."

        formatted = []
        for i, episode in enumerate(results, 1):
            summary = episode.get("summary", "")[:300]
            timestamp = episode.get("timestamp", "unknown")
            formatted.append(f"[{i}] ({timestamp}) {summary}")

        return "\n\n".join(formatted)

    except Exception as e:
        logger.error(f"Episodic search failed: {e}")
        raise ToolExecutionError(f"Search error: {e!s}", tool_name="episodic_search") from e


# The calculator reads the expression as a syntax tree and computes only the
# node types listed here. Nothing is handed to eval(), so an expression cannot
# reach an attribute, a subscript, a comprehension or a name outside the tables.
_CALC_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}
_CALC_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}
_CALC_BINARY: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_CALC_UNARY: dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CALC_COMPARE: dict[type, Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_CALC_MAX_CHARS = 1000
# Integers are exact in Python, so 9**9**9 would be computed in full. A power
# whose result would need more bits than this is refused before it is computed.
_CALC_MAX_POWER_BITS = 10_000


class _CalculatorInputError(ValueError):
    """The expression uses something the calculator does not compute."""


def _calc_power(base: Any, exponent: Any) -> Any:
    if isinstance(base, int) and isinstance(exponent, int) and exponent > 0 and abs(base) > 1:
        if base.bit_length() * exponent > _CALC_MAX_POWER_BITS:
            raise _CalculatorInputError("the result of the power is too large")
    return base**exponent


def _calc_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise _CalculatorInputError(f"unsupported value {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in _CALC_CONSTANTS:
            return _CALC_CONSTANTS[node.id]
        raise _CalculatorInputError(f"unknown name '{node.id}'")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _CALC_UNARY:
        return _CALC_UNARY[type(node.op)](_calc_node(node.operand))
    if isinstance(node, ast.BinOp):
        left, right = _calc_node(node.left), _calc_node(node.right)
        if isinstance(node.op, ast.Pow):
            return _calc_power(left, right)
        if type(node.op) in _CALC_BINARY:
            return _CALC_BINARY[type(node.op)](left, right)
        raise _CalculatorInputError(f"unsupported operator {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _calc_node(node.left)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            if type(op) not in _CALC_COMPARE:
                raise _CalculatorInputError(f"unsupported comparison {type(op).__name__}")
            right = _calc_node(comparator)
            if not _CALC_COMPARE[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_calc_node(item) for item in node.elts]
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise _CalculatorInputError("only calls such as sqrt(2) are supported")
        arguments = [_calc_node(argument) for argument in node.args]
        if node.func.id == "pow":
            if len(arguments) != 2:
                raise _CalculatorInputError("pow takes two arguments")
            return _calc_power(*arguments)
        if node.func.id in _CALC_FUNCTIONS:
            return _CALC_FUNCTIONS[node.func.id](*arguments)
        raise _CalculatorInputError(f"unknown function '{node.func.id}'")
    raise _CalculatorInputError(f"unsupported expression ({type(node).__name__})")


def calculator(expression: str) -> str:
    """
    Evaluate an arithmetic expression.

    Supported: numbers, ``+ - * / // % **``, parentheses, comparisons, the
    constants ``pi`` and ``e``, and the functions ``abs round min max sum pow
    sqrt sin cos tan log log10 exp``. ``min``, ``max`` and ``sum`` also take a
    bracketed list. Anything else is refused: the expression is parsed and
    walked, never executed as Python.

    Args:
        expression: Mathematical expression to evaluate

    Returns:
        Result of the calculation as a string

    Raises:
        ToolExecutionError: If the expression is not supported
            (``kind="invalid_arguments"``) or the arithmetic fails, for
            example a division by zero (``kind="execution_failed"``).
    """
    logger.debug(f"Calculator: {expression}")

    def failure(reason: object, kind: str) -> ToolExecutionError:
        return ToolExecutionError(f"Calculation error: {reason}", tool_name="calculator", kind=kind)

    if not isinstance(expression, str):
        raise failure("the expression must be text", "invalid_arguments")
    if len(expression) > _CALC_MAX_CHARS:
        raise failure(
            f"the expression is longer than {_CALC_MAX_CHARS} characters", "invalid_arguments"
        )

    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return str(_calc_node(tree.body))
    except (SyntaxError, _CalculatorInputError, RecursionError, MemoryError) as e:
        reason = "the expression is nested too deeply" if isinstance(e, RecursionError) else e
        raise failure(reason, "invalid_arguments") from e
    except (ArithmeticError, TypeError, ValueError) as e:
        raise failure(e, "execution_failed") from e


def finish(answer: str) -> str:
    """
    Complete the agent task with a final answer.

    This tool signals that the agent has completed its task and provides
    the final result.

    Args:
        answer: The final answer/result to return

    Returns:
        The answer (passthrough)
    """
    logger.info(f"Agent finishing with answer: {answer[:100]}...")
    return answer


def human_approval(prompt: str, pending_action: str) -> str:
    """
    Request human approval before executing sensitive or irreversible actions.

    This tool does not perform any external action. Instead, it acts as a signal
    to the AgentManager to pause execution and request human approval.

    Args:
        prompt: The question/request to present to the human operator
        pending_action: JSON representation of the tool call that needs approval

    Returns:
        A placeholder message indicating approval is being requested
    """
    logger.info(f"Human approval requested: {prompt}")
    logger.debug(f"Pending action for approval: {pending_action}")
    return "Pausing for human approval."


# =============================================================================
# SECURE IMPLEMENTATION REGISTRY
# =============================================================================

# This is the security boundary - only functions registered here can be executed
_IMPLEMENTATION_REGISTRY: dict[str, Callable] = {
    # Core search tools
    "llmcore.tools.search.semantic": semantic_search,
    "llmcore.tools.search.episodic": episodic_search,
    # Calculation tools
    "llmcore.tools.calculation.calculator": calculator,
    # Flow control tools
    "llmcore.tools.flow.finish": finish,
    "llmcore.tools.flow.human_approval": human_approval,
    # NOTE: Sandbox tools are registered dynamically via register_sandbox_tools()
    # This keeps the sandbox system optional and modular
}

# Human-readable descriptions for the implementation keys
_IMPLEMENTATION_DESCRIPTIONS: dict[str, str] = {
    "llmcore.tools.search.semantic": "Search the knowledge base (vector store) for relevant information",
    "llmcore.tools.search.episodic": "Search past experiences and interactions in episodic memory",
    "llmcore.tools.calculation.calculator": "Perform mathematical calculations safely",
    "llmcore.tools.flow.finish": "Complete the agent task with a final answer",
    "llmcore.tools.flow.human_approval": "Request human approval before executing sensitive actions",
}


def register_implementation(key: str, func: Callable, description: str = "") -> None:
    """
    Register a new tool implementation.

    This is the approved way to add new tools to the registry.

    Args:
        key: Unique implementation key (e.g., "llmcore.tools.mypackage.mytool")
        func: The function to execute
        description: Human-readable description

    Raises:
        ValueError: If key already exists
    """
    if key in _IMPLEMENTATION_REGISTRY:
        raise ValueError(f"Implementation key '{key}' already registered")

    _IMPLEMENTATION_REGISTRY[key] = func
    if description:
        _IMPLEMENTATION_DESCRIPTIONS[key] = description

    logger.debug(f"Registered tool implementation: {key}")


def register_implementations(implementations: dict[str, Callable]) -> None:
    """
    Register multiple tool implementations at once.

    Args:
        implementations: Dict mapping keys to functions
    """
    for key, func in implementations.items():
        if key not in _IMPLEMENTATION_REGISTRY:
            _IMPLEMENTATION_REGISTRY[key] = func
            logger.debug(f"Registered tool implementation: {key}")


def get_registered_implementations() -> list[str]:
    """Get list of all registered implementation keys."""
    return list(_IMPLEMENTATION_REGISTRY.keys())


# =============================================================================
# TOOLMANAGER CLASS
# =============================================================================


class ToolManager:
    """
    Manages the registration, validation, and execution of tools available to agents.

    UPDATED: Now supports dynamic tool loading from database with secure implementation
    registry. Tools are loaded per-tenant and per-run rather than globally at startup.

    Also supports sandbox tools when sandbox integration is active.

    Attributes:
        _memory_manager: MemoryManager for memory-related tools
        _storage_manager: StorageManager for storage-related tools
        _tool_definitions: List of loaded tool definitions
        _implementation_map: Maps tool names to implementation keys
        _tool_metadata: Host/runtime metadata keyed by tool name
    """

    def __init__(
        self,
        memory_manager: MemoryManager,
        storage_manager: StorageManager,
        *,
        tool_catalog: Any | None = None,
    ):
        """
        Initialize the ToolManager with required dependencies.

        Args:
            memory_manager: The MemoryManager instance for memory-related tools.
            storage_manager: The StorageManager instance for storage-related tools.
            tool_catalog: Optional ``GrimoireToolCatalog`` (0.52.0 control
                plane). When present, ``load_default_tools`` sources the
                builtin tools from grimoire rune CONTRACTS (schema + policy)
                instead of the legacy hardcoded list.
        """
        self._memory_manager = memory_manager
        self._storage_manager = storage_manager
        self._tool_catalog = tool_catalog
        self._catalog_scope: ContextVar[frozenset[str] | None] = ContextVar("tool_catalog_scope", default=None)
        self._definition_projections: ContextVar[tuple[Callable[[Tool], Tool], ...]] = ContextVar(
            "tool_definition_projections", default=(),
        )
        self.registered_activities_only = False

        # These will be populated dynamically per run
        self._tool_definitions: list[Tool] = []
        self._implementation_map: dict[str, str] = {}  # tool_name -> implementation_key
        self._tool_metadata: dict[str, dict[str, Any]] = {}
        # Callables a host registered with this manager. They stay here: a
        # second manager in the same process must not run, or replace, them.
        self._runtime_implementations: dict[str, Callable] = {}

        logger.info("ToolManager initialized for dynamic tool loading")

    def register_runtime_tool(
        self,
        tool: Tool,
        implementation_key: str,
        implementation: Callable,
        *,
        replace: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Register an in-memory tool implementation with this manager.

        Runtime tools are useful for host applications that already own a
        callable tool registry, such as Wairu plugins. They do not require
        database-backed toolkit rows, but they still use ToolManager's normal
        execution path.

        The callable belongs to this manager only. It is not added to the
        registry the process shares, so two managers can use the same key for
        different callables, and neither can run the other's. When the key is
        also a built-in one, this manager runs the callable given here.

        Args:
            tool: Provider-agnostic tool schema exposed to the agent.
            implementation_key: Unique key for the callable implementation.
            implementation: Callable executed for this tool.
            replace: Whether to replace an existing tool/key mapping.
            metadata: Optional host/runtime metadata for inventories. This
                is not included in provider-native tool schemas.

        Raises:
            ValueError: If a duplicate key or tool exists and replace is False.
        """
        if not replace and self._resolve_implementation(implementation_key) is not None:
            raise ValueError(f"Implementation key '{implementation_key}' already registered")
        if not replace and tool.name in self._implementation_map:
            raise ValueError(f"Tool '{tool.name}' already registered")

        self._runtime_implementations[implementation_key] = implementation

        for index, existing in enumerate(self._tool_definitions):
            if existing.name == tool.name:
                self._tool_definitions[index] = tool
                break
        else:
            self._tool_definitions.append(tool)

        self._implementation_map[tool.name] = implementation_key
        if metadata:
            self._tool_metadata[tool.name] = dict(metadata)
        else:
            self._tool_metadata.pop(tool.name, None)
        logger.debug("Registered runtime tool: %s -> %s", tool.name, implementation_key)

    def _resolve_implementation(self, implementation_key: str) -> Callable | None:
        """Return the callable for a key: this manager's own first, then the built-in ones."""
        implementation = self._runtime_implementations.get(implementation_key)
        if implementation is not None:
            return implementation
        return _IMPLEMENTATION_REGISTRY.get(implementation_key)

    async def load_tools_for_run(
        self, db_session: AsyncSession, enabled_toolkits: list[str] | None = None
    ) -> None:
        """
        Load tool definitions from the database for a specific tenant and toolkits.

        This method queries the tenant's database schema to load the tools that are
        available for the current agent run. It supports filtering by toolkit names.

        Args:
            db_session: Tenant-scoped database session
            enabled_toolkits: List of toolkit names to enable (None = all tools)

        Raises:
            LLMCoreError: If database query fails or invalid implementation keys found
        """
        try:
            logger.debug(f"Loading tools for run with toolkits: {enabled_toolkits}")

            # Clear any existing tool definitions
            self._tool_definitions.clear()
            self._implementation_map.clear()
            self._tool_metadata.clear()

            # Build query based on whether toolkits are specified
            if enabled_toolkits:
                # Load tools from specific toolkits
                placeholders = ", ".join([f":toolkit_{i}" for i in range(len(enabled_toolkits))])
                query = text(f"""
                    SELECT DISTINCT t.name, t.description, t.parameters_schema, t.implementation_key
                    FROM tools t
                    JOIN toolkit_tools tt ON t.name = tt.tool_name
                    WHERE t.is_enabled = TRUE
                    AND tt.toolkit_name IN ({placeholders})
                    ORDER BY t.name
                """)
                params = {f"toolkit_{i}": name for i, name in enumerate(enabled_toolkits)}
            else:
                # Load all enabled tools
                query = text("""
                    SELECT name, description, parameters_schema, implementation_key
                    FROM tools
                    WHERE is_enabled = TRUE
                    ORDER BY name
                """)
                params = {}

            # Execute query and process results
            result = await db_session.execute(query, params)
            rows = result.fetchall()

            for row in rows:
                tool_name = row.name
                implementation_key = row.implementation_key

                # Security check: ensure implementation key exists in secure registry
                if self._resolve_implementation(implementation_key) is None:
                    logger.error(
                        f"Invalid implementation key '{implementation_key}' for tool '{tool_name}'"
                    )
                    raise LLMCoreError(
                        f"Tool '{tool_name}' has invalid implementation key: {implementation_key}"
                    )

                # Create Tool model from database data
                tool = Tool(
                    name=tool_name, description=row.description, parameters=row.parameters_schema
                )

                # Store the mappings
                self._tool_definitions.append(tool)
                self._implementation_map[tool_name] = implementation_key

            logger.info(f"Loaded {len(self._tool_definitions)} tools for agent run")

        except Exception as e:
            logger.error(f"Error loading tools for run: {e}", exc_info=True)
            raise LLMCoreError(f"Failed to load tools: {e!s}") from e

    def load_default_tools(self) -> None:
        """
        Load default built-in tools without database.

        Useful for testing or when running without database.
        """
        self._tool_definitions.clear()
        self._implementation_map.clear()
        self._tool_metadata.clear()

        # Control plane path (0.52.0): the builtin tools' schemas + policy
        # come from the bundled pack's rune CONTRACTS. A missing builtin rune
        # or unbound handler raises (pack-completeness enforcement).
        if self._tool_catalog is not None:
            registered = self._tool_catalog.apply_to(
                self, tags=["llmcore.builtin"], require_bound=True
            )
            logger.info(f"Loaded {len(registered)} default tools from grimoire catalog")
            return

        # Legacy path (no catalog — deprecated AgentManager construction).
        # Real parameter schemas: providers previously saw parameters={} —
        # models calling finish natively had no `answer` contract to fill.
        _STR = {"type": "string"}
        default_tools = [
            (
                "semantic_search",
                "Search the knowledge base for relevant information",
                "llmcore.tools.search.semantic",
                {
                    "type": "object",
                    "properties": {
                        "query": {**_STR, "description": "The search query"},
                        "top_k": {"type": "integer", "description": "Number of results"},
                        "collection_name": {**_STR, "description": "Optional collection"},
                    },
                    "required": ["query"],
                },
            ),
            (
                "episodic_search",
                "Search past experiences in episodic memory",
                "llmcore.tools.search.episodic",
                {
                    "type": "object",
                    "properties": {
                        "query": {**_STR, "description": "The search query"},
                        "session_id": {**_STR, "description": "Optional session filter"},
                        "limit": {"type": "integer", "description": "Maximum results"},
                    },
                    "required": ["query"],
                },
            ),
            (
                "calculator",
                "Perform mathematical calculations",
                "llmcore.tools.calculation.calculator",
                {
                    "type": "object",
                    "properties": {
                        "expression": {**_STR, "description": "The expression to evaluate"},
                    },
                    "required": ["expression"],
                },
            ),
            (
                "finish",
                "Complete the task with a final answer",
                "llmcore.tools.flow.finish",
                {
                    "type": "object",
                    "properties": {
                        "answer": {
                            **_STR,
                            "description": "The complete final answer to the goal",
                        },
                    },
                    "required": ["answer"],
                },
            ),
            (
                "human_approval",
                "Request human approval for sensitive actions",
                "llmcore.tools.flow.human_approval",
                {
                    "type": "object",
                    "properties": {
                        "prompt": {**_STR, "description": "Request shown to the human"},
                        "pending_action": {**_STR, "description": "JSON of the pending call"},
                    },
                    "required": ["prompt", "pending_action"],
                },
            ),
        ]

        for name, desc, impl_key, parameters in default_tools:
            if impl_key in _IMPLEMENTATION_REGISTRY:
                tool = Tool(name=name, description=desc, parameters=parameters)
                self._tool_definitions.append(tool)
                self._implementation_map[name] = impl_key

        logger.info(f"Loaded {len(self._tool_definitions)} default tools")

    @contextmanager
    def restrict_tool_catalog(self, allowed_names: Iterable[str]) -> Iterator[None]:
        """Limit discovery and dispatch for the current task without changing the registry.

        Nested restrictions can narrow an existing scope. An empty scope
        permits no tools. Exit restores the caller's scope.
        """
        requested = frozenset(allowed_names)
        outer = self._catalog_scope.get()
        token = self._catalog_scope.set(requested if outer is None else outer.intersection(requested))
        try:
            yield
        finally:
            self._catalog_scope.reset(token)

    @property
    def allows_legacy_activities(self) -> bool:
        return not self.registered_activities_only and self._catalog_scope.get() is None

    @contextmanager
    def project_tool_definitions(self, project: Callable[[Tool], Tool]) -> Iterator[None]:
        """Describe admitted tools for the current task while retaining their registered handlers.

        Nested projections compose in entry order. Each receives a copy, and
        the tool name must match the registry. The host still validates any
        constraints in the projected descriptions or schemas on dispatch.
        """
        token = self._definition_projections.set((*self._definition_projections.get(), project))
        try:
            yield
        finally:
            self._definition_projections.reset(token)

    def get_tool_definitions(self, tool_names: list[str] | None = None) -> list[Tool]:
        """
        Get loaded tool definitions for the current run.

        Args:
            tool_names: Optional subset of tool names. When provided, only full
                schemas for matching tools are returned, preserving loaded order.

        Returns:
            List of Tool definitions available for agent use.
        """
        selected = set(tool_names) if tool_names is not None else None
        scope = self._catalog_scope.get()
        tools = [
            tool for tool in self._tool_definitions
            if (scope is None or tool.name in scope) and (selected is None or tool.name in selected)
        ]
        projections = self._definition_projections.get()
        if not projections:
            return tools
        projected = []
        for definition in tools:
            view = definition.model_copy(deep=True)
            for project in projections:
                view = project(view)
                if view.name != definition.name:
                    raise ValueError("A tool definition projection must retain the registered tool name.")
            projected.append(view)
        return projected

    def get_tool_inventory(
        self,
        *,
        max_description_chars: int = 180,
        include_parameters: bool = False,
    ) -> list[dict[str, object]]:
        """Return lightweight tool summaries for prompt/tool selection.

        Inventory entries are intentionally smaller than full JSON schemas so an
        agent can inspect available capabilities before choosing which tool
        definitions to load into a provider call.
        """
        inventory = []
        max_chars = max(20, max_description_chars)
        for tool in self.get_tool_definitions():
            description = tool.description or ""
            if len(description) > max_chars:
                description = f"{description[: max_chars - 14]}...[truncated]"

            parameters = tool.parameters or {}
            properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
            required = parameters.get("required", []) if isinstance(parameters, dict) else []
            entry: dict[str, object] = {
                "name": tool.name,
                "description": description,
                "implementation_key": self._implementation_map.get(tool.name),
                "parameter_names": list(properties.keys()) if isinstance(properties, dict) else [],
                "required_parameters": list(required) if isinstance(required, list) else [],
            }
            metadata = self._tool_metadata.get(tool.name, {})
            if metadata:
                entry["metadata"] = dict(metadata)
                for key in (
                    "requires_approval",
                    "risk_level",
                    "owasp",
                    "permissions",
                    "execution_target",
                    "source",
                    "tags",
                ):
                    if key in metadata:
                        entry[key] = metadata[key]
            if include_parameters:
                entry["parameters"] = parameters
            inventory.append(entry)
        return inventory

    async def execute_tool(self, tool_call: ToolCall, session_id: str | None = None) -> ToolResult:
        """
        Execute a tool call and return the result.

        This method does not raise for a failed tool. A failure comes back as a
        ``ToolResult`` with ``is_error=True``, ``content`` starting with
        ``ERROR:`` and ``error_type`` set to one of:

        - ``"unknown_tool"``: the tool is not loaded for this run, or its
          implementation is not registered.
        - ``"invalid_arguments"``: the arguments do not fit the tool.
        - ``"execution_failed"``: the tool raised.
        - ``"tool_reported"``: the tool returned a ``ToolFailure``.

        A tool that raises ``ToolExecutionError`` chooses the type itself.

        Args:
            tool_call: The ToolCall object containing the tool name and arguments.
            session_id: Optional session ID for tools that need session context.

        Returns:
            ToolResult containing the execution result.
        """
        tool_name = tool_call.name

        def failed(message: str, error_type: str) -> ToolResult:
            return ToolResult(
                tool_call_id=tool_call.id,
                content=f"ERROR: {message}",
                is_error=True,
                error_type=error_type,
            )

        if not self.is_tool_loaded(tool_name):
            available_tools = self.get_tool_names()
            error_msg = (
                f"Tool '{tool_name}' not loaded for this run. Available tools: {available_tools}"
            )
            logger.error(error_msg)
            return failed(error_msg, "unknown_tool")

        implementation_key = self._implementation_map[tool_name]
        tool_func = self._resolve_implementation(implementation_key)
        if tool_func is None:
            error_msg = (
                f"Tool '{tool_name}' has no registered implementation (key: {implementation_key})"
            )
            logger.error(error_msg)
            return failed(error_msg, "unknown_tool")

        try:
            arguments = tool_call.arguments.copy()

            # Inject dependencies based on tool function signature
            sig = inspect.signature(tool_func)

            # Inject memory_manager if the tool needs it
            if "memory_manager" in sig.parameters:
                arguments["memory_manager"] = self._memory_manager

            # Inject storage_manager if the tool needs it
            if "storage_manager" in sig.parameters:
                arguments["storage_manager"] = self._storage_manager

            # Inject session_id if the tool needs it and we have one
            if "session_id" in sig.parameters and session_id:
                arguments["session_id"] = session_id

            # Arguments that do not fit the signature are the caller's mistake.
            # Checking before the call keeps them apart from a TypeError that
            # the tool raises while it runs.
            try:
                sig.bind(**arguments)
            except TypeError as e:
                error_msg = f"Invalid arguments for tool '{tool_name}': {e!s}"
                logger.error(error_msg)
                return failed(error_msg, "invalid_arguments")

            logger.debug(
                f"Executing tool '{tool_name}' (key: {implementation_key}) with arguments: {list(arguments.keys())}"
            )

            # Execute the tool function
            if asyncio.iscoroutinefunction(tool_func):
                result = await tool_func(**arguments)
            else:
                result = tool_func(**arguments)

            if isinstance(result, ToolFailure):
                logger.warning(f"Tool '{tool_name}' reported a failure: {result}")
                reported = str(result)
                return failed(reported.removeprefix("ERROR:").lstrip(), result.kind)

            logger.debug(f"Tool '{tool_name}' executed successfully")

            return ToolResult(tool_call_id=tool_call.id, content=str(result))

        except ToolExecutionError as e:
            logger.error(f"Tool '{tool_name}' failed: {e!s}")
            return failed(str(e), e.kind)
        except Exception as e:
            error_msg = f"Error executing tool '{tool_name}': {e!s}"
            logger.error(error_msg, exc_info=True)
            return failed(error_msg, "execution_failed")

    def get_tool_names(self) -> list[str]:
        """Get a list of all loaded tool names for the current run."""
        scope = self._catalog_scope.get()
        return [name for name in self._implementation_map if scope is None or name in scope]

    def is_tool_loaded(self, tool_name: str) -> bool:
        """Check if a tool is loaded for this run."""
        scope = self._catalog_scope.get()
        return tool_name in self._implementation_map and (scope is None or tool_name in scope)

    def get_implementation_key(self, tool_name: str) -> str | None:
        """Get the implementation key for a tool."""
        return self._implementation_map.get(tool_name)


# =============================================================================
# SANDBOX TOOL REGISTRATION (NEW)
# =============================================================================


def register_sandbox_tools_to_manager(tool_manager: ToolManager) -> None:
    """
    Register sandbox tools with a ToolManager instance.

    This adds the sandbox execution tools to the manager's available tools.
    Called when sandbox integration is initialized.

    Args:
        tool_manager: The ToolManager to register tools with
    """
    try:
        from .sandbox import SANDBOX_TOOL_IMPLEMENTATIONS, SANDBOX_TOOL_SCHEMAS

        # Register implementations in global registry
        register_implementations(SANDBOX_TOOL_IMPLEMENTATIONS)

        # Add tool definitions to manager
        for tool_name, schema in SANDBOX_TOOL_SCHEMAS.items():
            # Extract implementation key from the SANDBOX_TOOL_IMPLEMENTATIONS
            impl_key = f"llmcore.tools.sandbox.{tool_name}"

            if impl_key in _IMPLEMENTATION_REGISTRY:
                tool = Tool(
                    name=tool_name,
                    description=schema.get("description", ""),
                    parameters=schema.get("parameters", {}),
                )
                tool_manager._tool_definitions.append(tool)
                tool_manager._implementation_map[tool_name] = impl_key

        logger.info("Sandbox tools registered with ToolManager")

    except ImportError as e:
        logger.warning(f"Sandbox module not available: {e}")
    except Exception as e:
        logger.error(f"Failed to register sandbox tools: {e}")
