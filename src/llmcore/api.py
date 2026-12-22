# src/llmcore/api.py
"""
Core API Facade for the LLMCore library.

This module provides the main LLMCore class for interacting with Large Language Models,
managing conversation sessions, and performing Retrieval Augmented Generation (RAG).

UPDATED: Enhanced chat() method to support external RAG engines (like semantiscan) by
accepting pre-constructed context via explicitly_staged_items parameter.
"""

import asyncio
import inspect
import logging
import os
import pathlib
import re
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping
from contextlib import AsyncExitStack, aclosing, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from math import ceil, isfinite
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Optional,
    Protocol,
    runtime_checkable,
)

from ._cleanup import finish_cleanup
from .config import loader as config_loader
from .context.budgeting import (
    ContextReserves,
    ContextWindowEvidence,
    RenderedChatTokenCount,
    RenderedChatWindow,
    build_context_budget,
    estimate_tool_schema_tokens,
    validate_response_token_reserve,
)
from .context.guidance import prepend_request_guidance, validate_request_guidance
from .context.history_handoff import (
    HistoryHandoff,
    ResolvedHistoryHandoff,
    ToolResultProjection,
    project_tool_result_history,
    resolve_history_handoffs,
)
from .context.recovery import (
    ContextRecovery,
    ContextRequestRejected,
    ContextRetryRefused,
    GuardedPoolInputRecovery,
    LocalInputLimitRejection,
    PreparationInputRejected,
    PreparationInputRejection,
    local_input_refusal,
    supports_recovery_dispatch,
    verify_recovery_input,
)
from .context.tool_feedback import (
    TOOL_PROPOSAL_ISSUE,
    TOOL_PROPOSAL_REJECTION,
    ToolProposalIssue,
    ToolProposalIssueCode,
    ToolProposalRejection,
    ToolProposalValidator,
    reconcile_feedback,
    response_message,
    response_tool_calls,
    tool_proposal_rejection,
)
from .embedding.manager import EmbeddingManager
from .exceptions import (
    ConfigError,
    ContextError,
    ContextLengthError,
    InitializationError,
    LLMCoreError,
    NoTargetAvailableError,
    ProviderError,
    RequestScheduleError,
    RequiredContextOverflow,
    SessionInputChanged,
    SessionNotFoundError,
    StreamCompletionUnconfirmed,
    VectorStorageError,
)
from .memory.manager import MemoryManager, adapter_context_window
from .models import (
    ChatSession,
    ContextDocument,
    ContextItem,
    ContextItemType,
    ContextLengthInfo,
    ContextPreparationDetails,
    ContextPreset,
    CostEstimate,
    Message,
    ModelDetails,
    ModelValidationResult,
    PullProgress,
    PullResult,
    Role,
    SessionTokenStats,
    Tool,
)
from .providers.base import BaseProvider, adapter_name, chat_model_card_namespaces, find_chat_model_card
from .providers.manager import ProviderAPIKeyResolver, ProviderManager, startup_provider_names
from .providers.openrouter_spending import (
    OPENROUTER_CHARGE_METADATA, OPENROUTER_FINISH_REASON_METADATA, OpenRouterAccountingPending, OpenRouterTextQuote,
    generation_fingerprint, managed_charge_receipt, managed_spend_proof, openrouter_lookup_options,
)
from .search.base import BaseSearchProvider
from .search.manager import SearchProviderManager
from .search.models import (
    DatasetInfo,
    DatasetMetadata,
    DatasetSnapshot,
    DiscoverResult,
    ScrapeResult,
    WebSearchResult,
)
from .sessions.completion import (
    buffered_finish_reason,
    TRUNCATED_NATIVE_TOOL_STREAM,
    SavedChatCompletion,
    NativeStreamEvidence,
    pooled_spend_attempt,
    read_completion,
    seal_completion,
    validate_completion_key,
)
from .sessions.input_pin import SessionInputPin
from .sessions.manager import SessionManager
from .sessions.openai_pending import (
    admit_stored_openai_text, admit_stored_response, openai_text_checkpoint_options, restore_stored_response,
    stored_response_options,
)
from .sessions.openrouter_pending import OpenRouterStreamTerminal, restore_payload, stage_payload
from .sessions.pending_reply import restore_session, session_delta, snapshot_reply_input
from .sessions.usage_observation import (
    PROVIDER_USAGE_METADATA, StreamUsageObservation, observed_provider_usage, observed_usd,
)
from .storage.manager import StorageManager
from .usage import ChatUsage, NativeToolResultCapture, ObservedToolResult, observed_tool_results, tool_result_ids
from .routing.http_observation import ScheduledChatRequest

@dataclass
class _CompletionReceipt:
    session_id: str
    requested_buffered_results: frozenset[str] = frozenset()
    details: ContextPreparationDetails | None = None
    raw: Any = None
    provider_usage: dict | None = None
    assistant_message_id: str | None = None
    configured_instance: str | None = None
    adapter_provider: str | None = None
    tool_results: tuple[ObservedToolResult, ...] = ()
    pool: str | None = None
    spend_attempt_id: str | None = None
    destination_revision: str | None = None
    record_openai_text_response: Callable[[dict[str, Any]], Awaitable[None]] | None = None
    stream_finish_reason: str | None = None


@dataclass(frozen=True)
class _GuardedPoolMember:
    pool: str
    target: "Target"
    quote: "SpendQuote"
    spend_attempt_id: str
    observations: "ObservationRequest | None" = None
    retain_preparation_refusal: bool = False


@dataclass(frozen=True)
class _ChatInputAdmission:
    image_ids: tuple[str, ...]
    expected_destinations: Mapping[str, str] | None
    scheduled_destination: bool
    buffered_destination: bool
    timeout_target: "Target | None"
    provider_for_timeout: BaseProvider | None

    def buffered_dispatch_options(self, revision: str | None) -> dict[str, str | None]:
        return {"_buffered_destination": revision} if self.buffered_destination else {}


@dataclass(frozen=True)
class _ChatStreamAdmission:
    guarded: bool
    scheduled: bool
    result_ids: frozenset[str]
    scheduled_result_proof: bool
    effort_provider: BaseProvider | None
    keyed_tool_stream: bool


@dataclass(frozen=True)
class _PreparedChat:
    details: ContextPreparationDetails
    options: dict[str, Any]
    initial_rejection: RequiredContextOverflow | None
    observations: "ObservationRequest | None"
    tool_result_capture: NativeToolResultCapture | None
    guarded_attempt: "GuardedAttempt | None"
    pooled: bool


@dataclass(frozen=True)
class _ChatRouteBinding:
    instance: str | None
    destination_revision: str | None
    rendered_context_limit: int | None
    stream_receipt: bool
    native_scheduled_request: bool


# A caller-owned slot is also visible when a wrapper awaits chat in a child task.
_completion_receipt: ContextVar[_CompletionReceipt | None] = ContextVar(
    "llmcore_completion_receipt", default=None
)
_MAX_COOLDOWN_EPOCH_MS = 253402300799999

if TYPE_CHECKING:
    from .model_cards import ModelCard, ModelCardSummary
    from .providers.openai_provider import OpenAIProvider

try:
    from confy.loader import Config as ConfyConfig
except ImportError:
    ConfyConfig = dict[str, Any]  # type: ignore [no-redef]

# Routing types are used at runtime (this module has no `from __future__ import
# annotations`), and routing imports nothing from here, so a plain import is
# safe and keeps a missing-routing failure from silently reconfiguring
# ConfyConfig above.
from llmcore.routing import FailureKind, RoutingPlan, RoutingRequest, RoutingResult, RoutingSettings, Target
from llmcore.routing.context_manifest import AttemptContextPolicy
from llmcore.routing.destination import ChatDestination
from llmcore.routing.observations import AttemptObserver, ObservationRequest, ResolvedObservation
from llmcore.routing.reservations import (
    DestinationChanged,
    CardStreamTerminal, GuardedAttempt, GuardedPoolCooldownRecovery, SpendError, SpendGuard, SpendQuote, SpendUnconfirmed,
    pooled_fallback_error, reported_token_counts,
)
from llmcore.routing.scheduling import RequestSchedule, _resolved_slot, call_provider
from llmcore.tokens import EstimateCounter, estimate_generated_tool_tokens

try:
    import tomli_w
except ImportError:
    tomli_w = None  # type: ignore [assignment]

try:
    from deepdiff import DeepDiff
except ImportError:
    DeepDiff = None  # type: ignore [assignment]

logger = logging.getLogger(__name__)

# What a model's context window is taken to be when no model card and no
# provider can say. An assumption: see get_model_context_length_info().
_ASSUMED_CONTEXT_LENGTH = 4096


# ==============================================================================
# Protocol Definition for External RAG Engines
# ==============================================================================


@runtime_checkable
class LLMCoreProtocol(Protocol):
    """
    Protocol defining the minimal interface that external RAG engines
    (like semantiscan) should depend on when using LLMCore as an LLM backend.

    This protocol enables loose coupling and type safety without requiring
    direct import of the full LLMCore class.

    Example usage in external code:
        ```python
        from llmcore.api import LLMCoreProtocol

        def process_query(llm: LLMCoreProtocol, query: str) -> str:
            # Type checker knows llm has chat() method
            return  llm.chat(message=query, enable_rag=False)
        ```
    """

    async def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        stream: bool = False,
        save_session: bool = True,
        enable_rag: bool = False,
        rag_retrieval_k: int | None = None,
        rag_collection_name: str | None = None,
        rag_metadata_filter: dict[str, Any] | None = None,
        active_context_item_ids: list[str] | None = None,
        explicitly_staged_items: list[Message | ContextItem] | None = None,
        prompt_template_values: dict[str, str] | None = None,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        extra_messages: list[Message] | None = None,
        response_token_reserve: int | None = None,
        **provider_kwargs,
    ) -> str | AsyncGenerator[str, None]:
        """
        Send a message to an LLM and return the response.

        For external RAG engines:
        - Construct your full prompt (context + query)
        - Pass via 'message' parameter
        - Set enable_rag=False to prevent double-RAG
        - Optionally stage additional context via explicitly_staged_items

        For native tool-calling loops (R-2):
        - Submit an assistant-tool_calls + role="tool" results sequence via
          'extra_messages'; they are appended before this turn's user message.
        """
        ...


# ==============================================================================
# Main LLMCore Class
# ==============================================================================



def _validate_tool_projection_sources(
    projections: tuple[ToolResultProjection, ...], staged: tuple[ToolResultProjection, ...],
    extras: list[Message] | None, session_id: str | None,
) -> None:
    if not projections and not staged:
        return
    if not isinstance(projections, tuple) or not isinstance(staged, tuple):
        raise ContextError("Tool result projections must be tuples")
    if staged and not session_id:
        raise ContextError("Required staged projections need an explicit session ID")
    fresh_ids = {message.id for message in extras or ()}
    if any(isinstance(item, ToolResultProjection) and item.message_id in fresh_ids for item in projections):
        raise ContextError("Tool result projections cannot replace newly supplied feedback")
    if any(
        not isinstance(item, ToolResultProjection) or not isinstance(item.message_id, str) or item.message_id not in fresh_ids
        for item in staged
    ):
        raise ContextError("Required staged projections need newly supplied result occurrences")


def _card_capability(card: Any, flag: str) -> bool | None:
    """Read one capability flag, or None when the card never stated any.

    26% of packaged chat cards carry a capability block nobody filled in:
    `streaming=True` from the generator and every other flag False. Reading
    that as a negative is how llmcore came to report that current frontier
    models cannot call tools.
    """
    caps = getattr(card, "capabilities", None)
    if caps is None:
        return None
    probe = getattr(caps, "is_populated", None)
    if not callable(probe) or not probe():
        return None
    return bool(getattr(caps, flag, False))


class LLMCore:
    """
    Main class for interacting with Large Language Models.

    Provides methods for chat completions, session management, Retrieval Augmented
    Generation (RAG), and dynamic configuration. It is initialized asynchronously
    using the `LLMCore.create()` classmethod.

    This is a pure library implementation - no service components or async task queues.

    ## External RAG Engine Integration

    LLMCore can be used as an LLM backend by external RAG engines (e.g., semantiscan).
    The recommended integration pattern:

    1. External engine retrieves relevant documents using its own logic
    2. External engine constructs a full prompt combining context and query
    3. External engine calls `llm.chat(message=prompt, enable_rag=False, ...)`
    4. LLMCore generates response using only the provided prompt

    This pattern allows external engines to control RAG logic while leveraging
    LLMCore's provider abstraction, session management, and context handling.
    """

    supports_saved_text_streams = True
    supports_disabled_tool_catalog = True
    supports_scheduled_guarded_streams = True
    supports_managed_openrouter_streams = True
    supports_saved_managed_openrouter_streams = True
    supports_deferred_openrouter_accounting = True
    supports_deferred_openrouter_text_accounting = True
    supports_managed_openrouter_context_recovery = True
    supports_scheduled_recorded_streams = True
    supports_saved_guarded_streams = True
    supports_guarded_context_recovery = True
    supports_guarded_pool_context_recovery = True
    supports_guarded_chat_pools = True
    supports_optional_default_provider = True
    supports_scoped_provider_startup = True
    supports_guarded_pool_input_recovery = True
    supports_guarded_pool_cooldown_recovery = True
    supports_preparation_input_retry = True
    supports_guarded_pool_preparation_recovery = True
    supports_guarded_pool_window_recovery = True
    supports_saved_stream_tool_results = True
    supports_saved_buffered_tool_results = True
    supports_single_attempt_chat_read_timeout = True
    supports_tool_proposal_validation = True
    supports_tool_proposal_issues = True
    supports_tool_proposal_schema_limits = True
    supports_tool_proposal_schema_fields = True
    supports_tool_proposal_string_constraints = True
    supports_tool_proposal_enum_constraints = True
    supports_portable_session_imports = True

    config: ConfyConfig
    _storage_manager: StorageManager
    _provider_manager: ProviderManager
    _search_provider_manager: SearchProviderManager
    _session_manager: SessionManager
    _memory_manager: MemoryManager
    _embedding_manager: EmbeddingManager
    _transient_sessions_cache: dict[str, ChatSession]
    _transient_last_interaction_info_cache: dict[str, ContextPreparationDetails]
    _transient_last_raw_response_cache: dict[str, dict[str, Any]]
    _log_raw_payloads_enabled: bool
    _llmcore_log_level_str: str
    # Phase 7: Configuration Management state
    _config_file_path: str | None
    _runtime_config_dirty: bool
    _original_config_dict: dict[str, Any]
    _observability: Any | None

    def __init__(self):
        """
        Private constructor. Use `LLMCore.create()` for initialization.
        """
        self._transient_sessions_cache = {}
        self._transient_last_interaction_info_cache = {}
        self._transient_last_raw_response_cache: dict[str, dict[str, Any]] = {}
        # Phase 7: Initialize config tracking state
        self._config_file_path = None
        self._reload_config_options: dict[str, Any] = {"config_overrides": None, "env_prefix": "LLMCORE"}
        self._runtime_config_dirty = False
        self._original_config_dict = {}
        # Whether a .env file is looked for when configuration is loaded, and
        # the one that was found.
        self._load_dotenv_file = True
        self._dotenv_file_path: str | None = None
        # LLMCORE_* variables that were accepted and changed no setting.
        self._ignored_environment_variables: list[Any] = []
        # Models whose context window nobody knew, so the warning is logged once.
        self._unknown_context_reported: set[tuple[str, str]] = set()
        # (provider, model, window) -> where chat() found the window it sized a
        # prompt against. Keyed by the window too, so a provider that learns a
        # model's real limit later is asked again.
        self._observability = None
        self._provider_api_key_resolver: ProviderAPIKeyResolver | None = None
        self._require_default_provider = True
        self._startup_providers: frozenset[str] | None = None
        self._load_dotenv_file = True
        self._media_manager: Any | None = None
        self._runtime_manager: Any | None = None
        self._routing_manager: Any | None = None
        self._routing: Any | None = None
        # Grimoire control plane (populated by _initialize_from_config)
        self._grimoire: Any | None = None
        self._grimoire_config: Any | None = None
        self._prompt_registry: Any | None = None

    @property
    def grimoire(self) -> Any:
        """The composed Grimoire control-plane facade (read-only access).

        Hosts (e.g. wairu) use this to render their own spells and register
        runtime runes against the SAME instance the agent subsystem reads.
        """
        return self._grimoire

    @property
    def prompt_registry(self) -> Any:
        """The instance-level prompt registry (grimoire-backed adapter)."""
        return self._prompt_registry

    @property
    def media(self) -> Any:
        """The media subsystem: generative image, audio and video.

        Routers hang off this accessor::

            await llm.media.images.generate("an orange tabby")
            async for chunk in llm.media.audio.stream_tts("hello"):
                ...
            job = await llm.media.video.generate("a drone shot over dunes")
            result = await llm.media.wait(job)

        Adapters are the configured chat providers that implement the media
        protocols, so no separate credentials are needed. Capability discovery
        (``llm.media.capabilities()`` / ``llm.media.who_can(...)``) reports what
        the current configuration can actually do.

        Returns:
            The :class:`~llmcore.media.MediaManager` for this instance.

        Raises:
            ConfigError: If accessed before ``LLMCore.create()`` finished.
        """
        if self._media_manager is None:
            raise ConfigError(
                "The media subsystem is not initialized. Use 'await LLMCore.create()'."
            )
        return self._media_manager

    @property
    def routing(self) -> Any:
        """Routing: pools, lanes, failover and complexity-based destinations.

        Use the accessor to inspect routing, or to route host-prepared
        requests through a guarded pool. Normal chat accepts
        ``target=``, ``pool=``, ``lane=`` and ``profile=``::

            await llm.chat("hi", target="xai:grok-4.1?effort=high")
            await llm.chat("hi", pool="main")

            plan = await llm.routing.explain("summarise this file")
            print(await llm.routing.why("summarise this file"))
            llm.routing.health()

        ``explain()`` exists because a feature that silently changes which
        vendor served a request has to be able to answer "why did it pick
        that?" without anyone reading logs.

        Returns:
            The :class:`RoutingFacade` for this instance.

        Raises:
            ConfigError: If accessed before ``LLMCore.create()`` finished.
        """
        if self._routing is None:
            raise ConfigError(
                "The routing subsystem is not initialized. Use 'await LLMCore.create()'."
            )
        return self._routing

    @property
    def runtimes(self) -> Any:
        """The remote GPU runtime subsystem (Colab first).

        Provisions compute elsewhere, serves an open-weights model on it, and
        attaches the endpoint as a provider instance — so a remotely served
        model is reachable through the same ``llm.chat()`` as a hosted API::

            plan = await llm.runtimes.estimate("Qwen/Qwen3-30B-A3B-Instruct-2507")
            handle = await llm.runtimes.up(plan.spec.repo_id, name="qwen30",
                                           confirm_spend=True)
            answer = await llm.chat("Explain GQA briefly.", provider_name="qwen30")
            await llm.runtimes.down("qwen30")

        **Unlike every other provider, a runtime bills per minute from the
        moment it is assigned, whether or not anyone calls it.** So the
        subsystem is disabled unless ``[runtimes] enabled = true``, accessing
        this property provisions nothing, and ``up()`` refuses without explicit
        spend confirmation. ``estimate()`` is free and works while disabled.

        Returns:
            The :class:`~llmcore.runtimes.RuntimeManager` for this instance.

        Raises:
            ConfigError: If accessed before ``LLMCore.create()`` finished.
        """
        if self._runtime_manager is None:
            raise ConfigError(
                "The runtimes subsystem is not initialized. Use 'await LLMCore.create()'."
            )
        return self._runtime_manager

    @classmethod
    async def create(
        cls,
        config_overrides: dict[str, Any] | None = None,
        config_file_path: str | None = None,
        env_prefix: str | None = "LLMCORE",
        observability: Any | None = None,
        grimoire_instance: Any | None = None,
        defer_grimoire_rune_requirement: Callable[[str, Any], bool] | None = None,
        *,
        provider_api_key_resolver: ProviderAPIKeyResolver | None = None,
        load_dotenv_file: bool = True,
        validate_config: Callable[[ConfyConfig], None] | None = None,
        require_default_provider: bool = True,
        startup_providers: Iterable[str] | None = None,
    ) -> "LLMCore":
        """
        Asynchronously creates and initializes an LLMCore instance.

        This factory method is the recommended way to create LLMCore instances.
        It loads configuration from multiple sources (defaults, files, environment),
        initializes all managers, and prepares the instance for use.

        Args:
            config_overrides: Optional dictionary of configuration overrides
            config_file_path: Optional path to a TOML configuration file
            env_prefix: Environment variable prefix (default: "LLMCORE")
            observability: Optional observability object. If it or its ``logger``
                exposes ``log_event()``, provider and embedding lifecycle events
                are emitted through that logger.
            grimoire_instance: Optional pre-built ``grimoire.Grimoire`` facade
                (typically a LAYERED one from a host like wairu). When given it
                becomes this instance's control plane — the bundled pack must
                be one of its layers — and no separate grimoire is constructed.
                When omitted, llmcore composes its own from ``[grimoire]``
                config (bundled pack as the base layer; zero config works).
            defer_grimoire_rune_requirement: Optional predicate accepting a layer name and a
                typed unresolved required-rune diagnostic. An embedding host may provide it with
                ``grimoire_instance`` when it validates late-bound dependencies at admission.
            provider_api_key_resolver: Optional host callback that resolves missing provider API
                keys from a private store. The callback runs in a worker thread. The returned
                key is used only to construct that provider instance and is absent from the
                exported configuration.
            load_dotenv_file: Whether to discover dotenv files during construction and
                subsequent configuration reloads. The inherited environment remains available.
                get_dotenv_file_path() reports the file that was loaded.
            validate_config: Optional host check of the effective startup configuration.
                Raise ConfigError to stop before storage, providers or warm-up start.
            require_default_provider: When false, let explicitly routed operations use
                their own providers even if the configured default could not load.
                An unrouted request still requires its configured default.
            startup_providers: Initialize only these configured instances, including
                during reload. None loads all configured instances. To activate a
                deferred instance, use ensure_configured_provider_async().

        Returns:
            Fully initialized LLMCore instance

        Raises:
            ConfigError: If configuration is invalid or cannot be loaded
                (including a grimoire overlay that fails fail-loud startup
                validation)
            StorageError: If storage backends cannot be initialized
        """
        if defer_grimoire_rune_requirement is not None and grimoire_instance is None:
            raise ConfigError("Deferring a required rune needs an injected Grimoire instance")
        if type(require_default_provider) is not bool:
            raise ConfigError("require_default_provider must be a boolean")
        instance = cls()
        instance._provider_api_key_resolver = provider_api_key_resolver
        instance._require_default_provider = require_default_provider
        instance._startup_providers = startup_provider_names(startup_providers)
        instance._load_dotenv_file = load_dotenv_file
        instance._reload_config_options = {
            "config_overrides": deepcopy(config_overrides),
            "env_prefix": env_prefix,
            "observability": observability,
            "grimoire_instance": grimoire_instance,
            "defer_grimoire_rune_requirement": defer_grimoire_rune_requirement,
            "validate_config": validate_config,
        }
        try:
            await instance._initialize_from_config(
                config_file_path=config_file_path, **instance._reload_config_options,
            )
        except asyncio.CancelledError as cancellation:
            # The caller does not own a client yet. Finish releasing its
            # resources even if a second cancellation arrives during cleanup.
            await finish_cleanup(instance._close_managers(), cancellation=cancellation)
            raise
        return instance

    def describe_hosted_advice_engine(
        self, engine: str, *, replayable: bool = False, reflect_initial_context: bool = False,
    ) -> dict:
        """Describe a host-governed advice engine using the effective prompt registry."""
        from .agents.cognitive.hosted_advice import describe_hosted_darwin_advice

        if engine != "darwin":
            raise ValueError(f"Unknown hosted advice engine {engine!r}")
        if getattr(self, "_prompt_registry", None) is None:
            raise ValueError("Hosted Darwin requires an active Grimoire prompt registry")
        return describe_hosted_darwin_advice(
            self._prompt_registry, replayable=replayable, reflect_initial_context=reflect_initial_context,
        )

    async def run_hosted_advice_engine(self, engine: str, **admission: Any) -> Any:
        """Execute advice with a caller-provided model dispatcher and pinned descriptor."""
        from .agents.cognitive.hosted_advice import run_hosted_darwin_advice

        if engine != "darwin":
            raise ValueError(f"Unknown hosted advice engine {engine!r}")
        if getattr(self, "_prompt_registry", None) is None:
            raise ValueError("Hosted Darwin requires an active Grimoire prompt registry")
        return await run_hosted_darwin_advice(registry=self._prompt_registry, **admission)

    def describe_hosted_tool_engine(
        self, engine: str, *, replayable: bool = False, reflection_mode: str = "on_action",
        require_final_answer: bool = False, compact_context: bool = False,
        max_calls_per_reply: int = 1, history_limits: dict[str, int] | None = None,
        max_proposal_repairs: int = 0,
        compact_observation_actions: bool = False,
        finalize_on_tool_limit: bool = False,
        allow_host_handoff: bool = False,
        retry_history_iterations: int = 0,
        retry_excerpt_keep_tail: bool = False,
        reflect_initial_context: bool = False,
        project_history_results: bool = False,
        project_history_context: bool = False,
        prepare_history_results: bool = False,
    ) -> dict:
        """Describe an engine that submits native tool proposals to the host."""
        from .agents.cognitive.hosted_tools import describe_hosted_darwin_tools

        if engine != "darwin":
            raise ValueError(f"Unknown hosted tool engine {engine!r}")
        if getattr(self, "_prompt_registry", None) is None:
            raise ValueError("Hosted Darwin requires an active Grimoire prompt registry")
        return describe_hosted_darwin_tools(
            self._prompt_registry, replayable=replayable, reflection_mode=reflection_mode,
            require_final_answer=require_final_answer, compact_context=compact_context,
            max_calls_per_reply=max_calls_per_reply, history_limits=history_limits, max_proposal_repairs=max_proposal_repairs,
            compact_observation_actions=compact_observation_actions,
            finalize_on_tool_limit=finalize_on_tool_limit,
            allow_host_handoff=allow_host_handoff,
            retry_history_iterations=retry_history_iterations, retry_excerpt_keep_tail=retry_excerpt_keep_tail,
            reflect_initial_context=reflect_initial_context,
            project_history_results=project_history_results, project_history_context=project_history_context,
            prepare_history_results=prepare_history_results,
        )

    async def run_hosted_tool_engine(self, engine: str, **admission: Any) -> Any:
        """Execute with the host's pinned model and native tool dispatchers."""
        from .agents.cognitive.hosted_tools import run_hosted_darwin_tools

        if engine != "darwin":
            raise ValueError(f"Unknown hosted tool engine {engine!r}")
        if getattr(self, "_prompt_registry", None) is None:
            raise ValueError("Hosted Darwin requires an active Grimoire prompt registry")
        return await run_hosted_darwin_tools(registry=self._prompt_registry, **admission)

    def create_enhanced_agent_manager(
        self,
        *,
        prompt_registry: Any | None = None,
        tracer: Any | None = None,
        default_mode: Any | None = None,
        observability: Any | None = None,
        agents_config: Any | None = None,
        context_synthesizer: Any | None = None,
        memory_backend: Any | None = None,
    ) -> Any:
        """Create an ``EnhancedAgentManager`` backed by this LLMCore instance.

        ``LLMCore`` owns the provider, memory, and storage managers required by
        Darwin Layer 2. This factory exposes the supported construction path
        without making callers reach into private attributes.

        Args:
            prompt_registry: Optional prompt registry for Darwin prompt lookup.
            tracer: Optional tracer passed to the agent manager.
            default_mode: Optional ``AgentMode``. Defaults to ``AgentMode.SINGLE``.
            observability: Optional observability components.
            agents_config: Optional agents configuration object.
            context_synthesizer: Optional context synthesizer for Darwin PERCEIVE.
            memory_backend: Optional external memory backend. When provided without
                ``context_synthesizer``, llmcore creates a semantic context source
                from the backend.

        Returns:
            A configured ``EnhancedAgentManager``.

        Raises:
            RuntimeError: If this instance was not initialized via ``LLMCore.create()``.
        """
        # Control plane: the instance-level grimoire prompt registry is the
        # default — an explicit prompt_registry argument still wins (hosts may
        # inject a customized adapter).
        if prompt_registry is None:
            prompt_registry = getattr(self, "_prompt_registry", None)

        required_managers = {
            "provider_manager": getattr(self, "_provider_manager", None),
            "memory_manager": getattr(self, "_memory_manager", None),
            "storage_manager": getattr(self, "_storage_manager", None),
        }
        missing = [name for name, value in required_managers.items() if value is None]
        if missing:
            missing_text = ", ".join(missing)
            raise RuntimeError(
                "LLMCore is not initialized; call LLMCore.create() before "
                f"create_enhanced_agent_manager(). Missing: {missing_text}."
            )

        effective_agents_config = agents_config
        if effective_agents_config is None:
            config = getattr(self, "config", None)
            if config is not None:
                try:
                    from .config.agents_config import load_agents_config

                    effective_agents_config = load_agents_config(config=config)
                except Exception as exc:
                    logger.debug("Falling back to default agent config loading: %s", exc)

        from .agents import AgentMode, EnhancedAgentManager

        return EnhancedAgentManager(
            provider_manager=required_managers["provider_manager"],
            memory_manager=required_managers["memory_manager"],
            storage_manager=required_managers["storage_manager"],
            prompt_registry=prompt_registry,
            grimoire=getattr(self, "_grimoire", None),
            tracer=tracer,
            default_mode=default_mode or AgentMode.SINGLE,
            observability=observability,
            agents_config=effective_agents_config,
            context_synthesizer=context_synthesizer,
            memory_backend=memory_backend,
        )

    async def __aenter__(self) -> "LLMCore":
        """Context manager entry - instance is already initialized."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - clean up resources."""
        await self.close()

    @staticmethod
    def _load_package_defaults() -> dict[str, Any]:
        return config_loader._load_package_defaults()

    @classmethod
    def load_config(
        cls,
        config_file_path: str | None = None,
        *,
        config_overrides: dict[str, Any] | None = None,
        env_prefix: str | None = "LLMCORE",
        load_dotenv_file: bool = True,
    ) -> ConfyConfig:
        """Read effective configuration without opening providers or storage.

        Pass `load_dotenv_file=False` to use the inherited environment
        without discovering a dotenv file or adding its entries to the process.
        """
        return config_loader._load_config(
            cls._config_sources(config_file_path),
            config_overrides=config_overrides,
            env_prefix=env_prefix,
            load_dotenv_file=load_dotenv_file,
        )

    @classmethod
    def _config_sources(cls, config_file_path: str | None) -> dict[str, Any]:
        """Supply the same file layers and defaults to inspection and startup."""
        return config_loader._config_sources(config_file_path, defaults=cls._load_package_defaults())

    async def _initialize_from_config(
        self,
        config_overrides: dict[str, Any] | None,
        config_file_path: str | None,
        env_prefix: str | None,
        observability: Any | None = None,
        grimoire_instance: Any | None = None,
        defer_grimoire_rune_requirement: Callable[[str, Any], bool] | None = None,
        validate_config: Callable[[ConfyConfig], None] | None = None,
    ) -> None:
        """
        Initializes or re-initializes all components from a configuration.

        This method is used by both ``create`` and ``reload_config``.
        It sets up all managers (providers, storage, sessions, memory, embeddings)
        based on the loaded configuration.

        Uses confy's multi-file loading and app-defaults capabilities to build a
        single unified configuration object.  The merge order (lowest → highest
        precedence) is:

        1. Package defaults (``default_config.toml``)
        2. Downstream app defaults (e.g. semantiscan ``DEFAULT_CONFIG``)
        3. User config file (``~/.config/llmcore/config.toml``, if present)
        4. Custom config file (``config_file_path`` argument)
        5. Environment variables (``LLMCORE_*``, ``SEMANTISCAN_*``, …)
        6. ``config_overrides`` dict

        Args:
            config_overrides: Optional configuration overrides
            config_file_path: Optional path to config file
            env_prefix: Environment variable prefix
            observability: Optional observability object for lifecycle telemetry
        """
        logger.debug("Initializing LLMCore components from configuration...")
        stage = "configuration"
        try:
            from confy.loader import Config as ActualConfyConfig

            sources = self._config_sources(config_file_path)
            self._dotenv_file_path = self._find_dotenv_file() if self._load_dotenv_file else None
            if self._dotenv_file_path:
                logger.info("Loading environment variables from %s", self._dotenv_file_path)
            self.config = ActualConfyConfig(
                **sources,
                prefix=env_prefix,
                overrides_dict=config_overrides,
                load_dotenv_file=self._load_dotenv_file,
            )
            selected_path = None
            if config_file_path:
                # Confy can populate path variables from dotenv while loading the file.
                expanded_path = os.path.expanduser(os.path.expandvars(config_file_path))
                selected_path = str(pathlib.Path(expanded_path).absolute())
            if validate_config is not None:
                validate_config(self.config)
            self._ignored_environment_variables = self._find_ignored_environment_variables(
                ActualConfyConfig, env_prefix, **sources,
            )
            for ignored in self._ignored_environment_variables:
                logger.warning("%s", ignored.describe())

            # Phase 7: Track configuration state for diff/sync operations
            self._config_file_path = selected_path
            self._original_config_dict = self.config.as_dict().copy()
            self._runtime_config_dirty = False

            # Set log level and raw payload logging
            self._llmcore_log_level_str = self.config.get("llmcore.log_level", "INFO")
            llmcore_logger = logging.getLogger("llmcore")
            llmcore_logger.setLevel(self._llmcore_log_level_str.upper())

            self._log_raw_payloads_enabled = self.config.get("llmcore.log_raw_payloads", False)
            if self._log_raw_payloads_enabled:
                logger.info("Raw payload logging is ENABLED for this LLMCore instance")

            if observability is not None:
                self._observability = observability
            event_logger = self._resolve_observability_event_logger(self._observability)

            # Initialize managers
            stage = "storage"
            logger.debug("Initializing StorageManager...")
            self._storage_manager = StorageManager(self.config)
            await self._storage_manager.initialize_storages()

            stage = "providers"
            logger.debug("Initializing ProviderManager...")
            provider_options = {"event_logger": event_logger, "model_card_lookup": self.get_model_card}
            if not self._require_default_provider:
                provider_options["require_default_provider"] = False
            if self._startup_providers is not None:
                provider_options["startup_providers"] = self._startup_providers
            if self._provider_api_key_resolver is None:
                self._provider_manager = ProviderManager(self.config, self._log_raw_payloads_enabled, **provider_options)
            else:
                self._provider_manager = await ProviderManager.create(
                    self.config, self._log_raw_payloads_enabled,
                    api_key_resolver=self._provider_api_key_resolver, **provider_options,
                )
            await self._provider_manager.initialize()

            stage = "search"
            logger.debug("Initializing SearchProviderManager...")
            # Search is an optional capability: the manager loads zero or more
            # providers from [search_providers] and never fails when the section
            # is absent, so existing configs are unaffected.
            self._search_provider_manager = SearchProviderManager(
                self.config, self._log_raw_payloads_enabled
            )
            await self._search_provider_manager.initialize()

            stage = "media"
            logger.debug("Initializing MediaManager...")
            # Media is an optional capability layered on the SAME provider
            # instances as chat: any provider implementing the media protocols
            # becomes an adapter, so there is one credential per vendor. Never
            # fails when [media] is absent, so existing configs are unaffected.
            from llmcore.media import MediaManager

            self._media_manager = MediaManager.from_provider_manager(
                self._provider_manager, self.config.get
            )

            # Runtimes are the one subsystem that can spend money just by
            # existing, so construction deliberately only builds the manager:
            # no backend is contacted, nothing is provisioned, and the whole
            # thing stays inert unless [runtimes] enabled = true.
            stage = "runtimes"
            from llmcore.runtimes import RuntimeManager

            self._runtime_manager = RuntimeManager(
                provider_manager=self._provider_manager,
                config_get=self.config.get,
            )

            # Routing is inert until [routing] names a pool, a lane or a
            # classifier chain: with none of those, every call resolves exactly
            # as it did before. Constructing it is free -- it reads config and
            # contacts nothing.
            stage = "routing"
            from llmcore.routing import RoutingManager

            self._routing_manager = RoutingManager(
                self._provider_manager,
                config=self.config,
                ask=self._routing_ask,
            )
            self._routing = RoutingFacade(self)

            stage = "sessions"
            logger.debug("Initializing SessionManager...")
            self._session_manager = SessionManager(self._storage_manager.session_storage)

            stage = "embedding"
            logger.debug("Initializing EmbeddingManager...")
            self._embedding_manager = EmbeddingManager(
                self.config,
                self._storage_manager,
                event_logger=event_logger,
            )
            await self._embedding_manager.initialize()

            stage = "memory"
            logger.debug("Initializing MemoryManager...")
            self._memory_manager = MemoryManager(
                config=self.config,
                provider_manager=self._provider_manager,
                embedding_manager=self._embedding_manager,
                storage_manager=self._storage_manager,
            )

            # --- Grimoire control plane (0.52.0: hard dependency) ---
            # ALL agent prompts come from grimoire spells. The bundled pack is
            # the base layer (zero-config startup); [grimoire] config adds
            # overlays; a host (wairu) may inject its own layered instance.
            # Fail-loud: a configured overlay that breaks a required template
            # aborts init here — never a silent fallback.
            stage = "grimoire"
            logger.debug("Initializing Grimoire control plane...")
            from llmcore.config.grimoire_config import load_grimoire_config
            from llmcore.grimoire_runtime import (
                build_grimoire,
                build_prompt_registry,
                validate_grimoire_startup,
            )

            grimoire_cfg = load_grimoire_config(config=self.config)
            self._grimoire_config = grimoire_cfg
            if grimoire_instance is not None:
                self._grimoire = grimoire_instance
            else:
                self._grimoire = build_grimoire(grimoire_cfg)
            self._prompt_registry = build_prompt_registry(self._grimoire, grimoire_cfg)
            overlays_present = bool(
                grimoire_instance is not None
                or grimoire_cfg.user_repo_paths
                or grimoire_cfg.admin_repo_path
                or grimoire_cfg.extra_pack_paths
            )
            validate_grimoire_startup(
                self._grimoire,
                self._prompt_registry,
                grimoire_cfg,
                overlays_present=overlays_present,
                defer_rune_requirement=defer_grimoire_rune_requirement,
            )

            logger.debug("LLMCore initialization complete")

        except Exception as e:
            logger.error("LLMCore initialization failed during %s (%s)", stage, type(e).__name__)
            if stage != "configuration":
                await self._close_managers()
            raise InitializationError(stage, e) from e

    async def _close_managers(self) -> Exception | None:
        """Close every opened manager and retain the first error for the caller."""
        failure = None
        # Media can report unfinished jobs before the provider clients close.
        # RuntimeManager.close detaches local handles and leaves remote compute running.
        # SQLite must be drained even after an earlier failure so its worker can exit.
        for attribute, method in (
            ("_media_manager", "close"),
            ("_runtime_manager", "close"),
            ("_embedding_manager", "close"),
            ("_provider_manager", "close_all"),
            ("_search_provider_manager", "close_all"),
            ("_storage_manager", "close"),
        ):
            manager = getattr(self, attribute, None)
            if manager is None:
                continue
            closer = getattr(manager, method, None)
            if not callable(closer):
                continue
            try:
                result = closer()
                if inspect.isawaitable(result):
                    await result
            except Exception as cleanup_error:
                if failure is None:
                    failure = cleanup_error
                logger.debug(
                    "%s while closing %s",
                    type(cleanup_error).__name__,
                    attribute,
                )
        return failure

    @staticmethod
    def _resolve_observability_event_logger(observability: Any | None) -> Any | None:
        """Return a sync log_event-capable logger from an observability object."""

        if observability is None:
            return None

        log_event = getattr(observability, "log_event", None)
        if callable(log_event):
            return observability

        logger_obj = getattr(observability, "logger", None)
        log_event = getattr(logger_obj, "log_event", None)
        if callable(log_event):
            return logger_obj

        return None

    async def close(self) -> None:
        """
        Closes all connections and cleans up resources.

        This method should be called when the LLMCore instance is no longer needed,
        or use the async context manager (async with) for automatic cleanup.
        """
        logger.info("Closing LLMCore instance...")
        if (failure := await finish_cleanup(self._close_managers())) is not None:
            logger.error("LLMCore close failed (%s)", type(failure).__name__)
            raise failure
        logger.info("LLMCore instance closed and resources released")

    async def reload_config(self) -> None:
        """
        Performs a live, state-aware reload of the configuration.

        This method re-reads all configuration sources, re-initializes all
        managers (providers, storage, etc.), and restores transient state
        like in-memory chat sessions. This allows for dynamic updates to a
        long-running LLMCore instance without a full restart.

        **Enhanced Implementation Notes:**
        - Preserves transient sessions cache to prevent loss of non-persistent chat sessions
        - Preserves context preparation details cache for consistency
        - Implements proper error handling with state restoration on failure
        - Follows strict sequence: Preserve -> Shutdown -> Reload -> Restore
        - Logs detailed information for operational visibility

        **State Preservation:**
        The most critical aspect is preserving `_transient_sessions_cache` which contains
        active, non-persistent chat sessions. Losing this data would terminate ongoing
        conversations for users who haven't explicitly saved their sessions.
        """
        logger.info("Beginning configuration reload with state preservation...")

        # Step 1: Preserve transient state
        saved_sessions = self._transient_sessions_cache.copy()
        saved_context_info = self._transient_last_interaction_info_cache.copy()
        logger.debug(
            f"Preserved {len(saved_sessions)} transient sessions and {len(saved_context_info)} context info entries"
        )

        # Step 2: Attempt to reload configuration
        old_config = self.config
        try:
            # Re-read the original profile with the original host settings.
            await self._initialize_from_config(
                config_file_path=self._config_file_path, **self._reload_config_options,
            )
            logger.info("Configuration reloaded successfully")

        except Exception as e:
            # Critical: Restore previous configuration on failure
            logger.error("Configuration reload failed (%s). Restoring previous configuration.", type(e).__name__)
            self.config = old_config
            if isinstance(e, InitializationError) and e.stage == "configuration":
                raise ConfigError("Failed to reload the selected configuration.", fields=e.fields) from None
            raise ConfigError(f"Failed to reload configuration: {e}") from e

        # Step 3: Restore transient state
        self._transient_sessions_cache = saved_sessions
        self._transient_last_interaction_info_cache = saved_context_info
        logger.info(
            f"Restored {len(saved_sessions)} transient sessions and {len(saved_context_info)} context info entries"
        )

        logger.info("Configuration reload complete with full state restoration")

    def ensure_configured_provider(
        self, name: str, *, api_key_resolver: ProviderAPIKeyResolver | None = None
    ) -> bool:
        """Retry a configured provider unavailable at startup, without replacing live clients."""
        return self._provider_manager.ensure_configured_provider(name, api_key_resolver=api_key_resolver)

    async def ensure_configured_provider_async(
        self, name: str, *, api_key_resolver: ProviderAPIKeyResolver | None = None
    ) -> bool:
        """Retry a configured provider while any private credential is read off the event loop.

        Returns true for an existing provider or a successful registration. An in-flight
        lookup is discarded if the manager closes, the client is reconfigured, or another
        call registers the provider first. Cancellation prevents publication of its result.
        """
        manager = self._provider_manager
        config = self.config
        return await manager.ensure_configured_provider_async(
            name, api_key_resolver=api_key_resolver,
            _is_current=lambda: manager is self._provider_manager and config is self.config,
        )

    def get_available_providers(self) -> list[str]:
        """
        Returns a list of provider names that are currently configured and available.

        Returns:
            List of provider names (e.g., ['openai', 'anthropic', 'ollama'])
        """
        return self._provider_manager.get_available_providers()

    def get_provider(self, provider_name: str | None = None) -> BaseProvider:
        """Return an LLM-provider instance by name, or the default.

        Public accessor mirroring :meth:`get_search_provider`. It exposes the
        configured provider object so callers (e.g. the llmcore bridge's Tier-2
        AudioService) can invoke provider-level multimodal / live-audio methods
        such as ``transcribe_stream`` / ``stream_speech`` / ``run_voice_agent``
        and the one-shot ``generate_speech`` / ``transcribe_audio`` without
        reaching into provider-manager internals.

        Supports the same alias resolution as the underlying manager (e.g.
        ``"google"`` resolves to a configured ``"gemini"`` instance).

        Args:
            provider_name: Provider instance (config section) name. If ``None``,
                returns the configured default provider.

        Returns:
            The requested :class:`~llmcore.providers.base.BaseProvider`.

        Raises:
            ConfigError: If the requested/default provider is not configured or
                failed to load.
        """
        return self._provider_manager.get_provider(provider_name)

    def get_openai_provider(self, provider_name: str = "openai") -> "OpenAIProvider":
        """Return a configured native OpenAI provider for typed SDK and OpenAPI calls.

        The returned provider shares this client's lifetime. Its direct APIs bypass
        chat routing, session storage, spending guards and automatic tool handling.
        """
        from .providers.openai_provider import OpenAIProvider

        provider = self.get_provider(provider_name)
        if type(provider) is not OpenAIProvider or not provider.is_native_openai:
            raise ConfigError(f"Provider '{provider_name}' does not target the native OpenAI API")
        return provider

    # ==========================================================================
    # Web / Data Search Providers
    # ==========================================================================
    # These methods mirror the LLM-provider surface above, but route to the
    # optional search subsystem (see ``llmcore.search``).  They let consuming
    # applications run web searches, scrape URLs, perform AI-ranked discovery,
    # and collect structured datasets "just like" they call LLM providers.
    # All methods raise ``ConfigError`` when no search provider is configured.

    def get_available_search_providers(self) -> list[str]:
        """Return the names of configured, available search-provider instances.

        Returns:
            List of search-provider instance names (e.g. ``["brightdata"]``).
            Empty when no ``[search_providers.*]`` section is configured.
        """
        return self._search_provider_manager.get_available_search_providers()

    def get_search_provider(self, provider_name: str | None = None) -> BaseSearchProvider:
        """Return a search-provider instance by name, or the default.

        Args:
            provider_name: Search-provider instance name.  If ``None``, returns
                the configured default search provider.

        Returns:
            The requested :class:`~llmcore.search.base.BaseSearchProvider`.

        Raises:
            ConfigError: If the requested/default provider is not available.
        """
        return self._search_provider_manager.get_search_provider(provider_name)

    async def web_search(
        self,
        query: str,
        *,
        provider: str | None = None,
        count: int = 10,
        country: str | None = None,
        language: str = "en",
        device: str = "desktop",
        engine: str | None = None,
        mode: str = "sync",
        **kwargs: Any,
    ) -> WebSearchResult:
        """Run a web search (SERP) via a configured search provider.

        Args:
            query: The search query string.
            provider: Search-provider instance name; ``None`` uses the default.
            count: Desired number of organic results.
            country: Two-letter ISO country code for geolocated results.
            language: Two-letter language code (e.g. ``"en"``).
            device: ``"desktop"`` or ``"mobile"``.
            engine: Engine to use (provider-specific, e.g. ``"google"``).
            mode: ``"sync"`` (blocking) or ``"async"`` (trigger + poll).
            **kwargs: Provider-specific extras (e.g. ``safe_search``,
                ``time_range``).

        Returns:
            A :class:`~llmcore.search.models.WebSearchResult`.

        Raises:
            ConfigError: If no search provider is configured.
            NotImplementedError: If the provider does not support web search.
            SearchProviderError: On transport/configuration faults.
        """
        p = self._search_provider_manager.get_search_provider(provider)
        return await p.web_search(
            query,
            count=count,
            country=country,
            language=language,
            device=device,
            engine=engine,
            mode=mode,
            **kwargs,
        )

    async def batch_web_search(
        self,
        queries: list[Any],
        *,
        provider: str | None = None,
        count: int = 10,
        country: str | None = None,
        language: str = "en",
        search_type: str = "search",
        **kwargs: Any,
    ) -> list[WebSearchResult]:
        """Run multiple web searches in a single batched call (provider-specific).

        Only providers that advertise the ``batch_search`` capability support
        this (e.g. Serper). For others it raises ``NotImplementedError``.

        Args:
            queries: A list of query strings, or a list of provider-specific
                per-query parameter dicts.
            provider: Search-provider instance name; ``None`` uses the default.
            count: Default result count applied to string queries.
            country: Default ISO country code applied to string queries.
            language: Default ISO language code applied to string queries.
            search_type: Search vertical for the batch (provider-specific).
            **kwargs: Provider-specific extras applied to the batch.

        Returns:
            A list of :class:`~llmcore.search.models.WebSearchResult`, one per
            input query, in order.

        Raises:
            ConfigError: If no search provider is configured.
            NotImplementedError: If the provider does not support batch search.
            SearchProviderError: On transport/configuration faults.
        """
        p = self._search_provider_manager.get_search_provider(provider)
        return await p.batch_search(
            queries,
            count=count,
            country=country,
            language=language,
            search_type=search_type,
            **kwargs,
        )

    async def scrape_url(
        self,
        url: str,
        *,
        provider: str | None = None,
        response_format: str = "raw",
        country: str | None = None,
        method: str = "GET",
        mode: str = "sync",
        **kwargs: Any,
    ) -> ScrapeResult:
        """Scrape a single URL through a search provider's unlocking proxy.

        Args:
            url: The target URL.
            provider: Search-provider instance name; ``None`` uses the default.
            response_format: ``"raw"`` (HTML/text) or ``"json"`` (structured).
            country: Two-letter ISO country code for the exit node.
            method: Upstream HTTP method.
            mode: ``"sync"`` (blocking) or ``"async"`` (trigger + poll).
            **kwargs: Provider-specific extras.

        Returns:
            A :class:`~llmcore.search.models.ScrapeResult`.

        Raises:
            ConfigError: If no search provider is configured.
            NotImplementedError: If the provider does not support scraping.
            SearchProviderError: On transport/configuration faults.
        """
        p = self._search_provider_manager.get_search_provider(provider)
        return await p.scrape(
            url,
            response_format=response_format,
            country=country,
            method=method,
            mode=mode,
            **kwargs,
        )

    async def discover(
        self,
        query: str,
        *,
        provider: str | None = None,
        intent: str | None = None,
        include_content: bool = False,
        country: str | None = None,
        city: str | None = None,
        language: str | None = None,
        filter_keywords: list[str] | None = None,
        count: int | None = None,
        timeout: int = 60,
        poll_interval: int = 2,
        **kwargs: Any,
    ) -> DiscoverResult:
        """Run an AI-relevance-ranked Discover search via a search provider.

        Args:
            query: The search query string.
            provider: Search-provider instance name; ``None`` uses the default.
            intent: Why you are searching — guides AI relevance ranking.
            include_content: If ``True``, include full-page content (markdown).
            country: Country code for localized results.
            city: City for localized results.
            language: Language code for localized results.
            filter_keywords: Keywords used to filter results.
            count: Number of results to return.
            timeout: Maximum seconds to wait for the async task.
            poll_interval: Seconds between status polls.
            **kwargs: Provider-specific extras.

        Returns:
            A :class:`~llmcore.search.models.DiscoverResult`.

        Raises:
            ConfigError: If no search provider is configured.
            NotImplementedError: If the provider does not support discovery.
            SearchProviderError: On transport/configuration faults.
        """
        p = self._search_provider_manager.get_search_provider(provider)
        return await p.discover(
            query,
            intent=intent,
            include_content=include_content,
            country=country,
            city=city,
            language=language,
            filter_keywords=filter_keywords,
            count=count,
            timeout=timeout,
            poll_interval=poll_interval,
            **kwargs,
        )

    async def list_datasets(self, *, provider: str | None = None) -> list[DatasetInfo]:
        """List datasets available through a search provider.

        Args:
            provider: Search-provider instance name; ``None`` uses the default.

        Returns:
            A list of :class:`~llmcore.search.models.DatasetInfo`.

        Raises:
            ConfigError: If no search provider is configured.
            NotImplementedError: If the provider does not support datasets.
        """
        p = self._search_provider_manager.get_search_provider(provider)
        return await p.list_datasets()

    async def get_dataset_metadata(
        self, dataset_id: str, *, provider: str | None = None
    ) -> DatasetMetadata:
        """Return the field schema for a dataset.

        Args:
            dataset_id: The dataset identifier.
            provider: Search-provider instance name; ``None`` uses the default.

        Returns:
            A :class:`~llmcore.search.models.DatasetMetadata`.

        Raises:
            ConfigError: If no search provider is configured.
            NotImplementedError: If the provider does not support datasets.
        """
        p = self._search_provider_manager.get_search_provider(provider)
        return await p.dataset_metadata(dataset_id)

    async def dataset_search(
        self,
        dataset_id: str,
        filter: dict[str, Any],
        *,
        provider: str | None = None,
        records_limit: int | None = None,
        format: str = "jsonl",
        timeout: int = 300,
        poll_interval: int = 5,
        **kwargs: Any,
    ) -> DatasetSnapshot:
        """Filter a dataset, wait for the snapshot, and download records.

        Args:
            dataset_id: The dataset to filter.
            filter: Filter criteria (provider-specific schema).
            provider: Search-provider instance name; ``None`` uses the default.
            records_limit: Maximum number of records to collect.
            format: Download format (``"json"``, ``"jsonl"``, or ``"csv"``).
            timeout: Maximum seconds to wait for the snapshot to be ready.
            poll_interval: Seconds between status polls.
            **kwargs: Provider-specific extras forwarded to the filter step.

        Returns:
            A :class:`~llmcore.search.models.DatasetSnapshot` with ``records``
            populated.

        Raises:
            ConfigError: If no search provider is configured.
            NotImplementedError: If the provider does not support datasets.
            SearchProviderError: On transport/configuration faults.
        """
        p = self._search_provider_manager.get_search_provider(provider)
        return await p.dataset_search(
            dataset_id,
            filter,
            records_limit=records_limit,
            format=format,
            timeout=timeout,
            poll_interval=poll_interval,
            **kwargs,
        )

    def get_provider_details(self, provider_name: str | None = None) -> ModelDetails:
        """
        Gets detailed information about a specific provider or the default provider.

        Args:
            provider_name: Optional provider name. If None, returns default provider details.

        Returns:
            ModelDetails object containing provider information

        Raises:
            ProviderError: If the specified provider is not found
        """
        provider = self._provider_manager.get_provider(provider_name)
        return ModelDetails(
            id=provider.default_model,
            provider_name=provider.get_name(),
            context_length=provider.get_max_context_length(provider.default_model),
            supports_streaming=getattr(provider, "supports_streaming", True),
            supports_tools=getattr(provider, "supports_tools", False),
        )

    async def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        stream: bool = False,
        save_session: bool = True,
        enable_rag: bool = False,
        rag_retrieval_k: int | None = None,
        rag_collection_name: str | None = None,
        rag_metadata_filter: dict[str, Any] | None = None,
        active_context_item_ids: list[str] | None = None,
        explicitly_staged_items: list[Message | ContextItem] | None = None,
        prompt_template_values: dict[str, str] | None = None,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        extra_messages: list[Message] | None = None,
        native_search: bool = False,
        target: str | None = None,
        pool: str | None = None,
        lane: str | None = None,
        profile: str | None = None,
        complexity: str | None = None,
        effort: str | None = None,
        routing: dict[str, Any] | None = None,
        spend_guard: SpendGuard | None = None,
        require_guarded_context: bool = False,
        openrouter_quote: OpenRouterTextQuote | None = None,
        request_schedule: RequestSchedule | None = None,
        attempt_observer: AttemptObserver | None = None,
        attempt_context: AttemptContextPolicy | None = None,
        retain_tool_requests: bool = False,
        validate_tool_proposal: ToolProposalValidator | None = None,
        accept_truncated_tool_stream: bool = False,
        accept_tools_disabled_stream_rejection: bool = False,
        required_tool_result_ids: tuple[str, ...] = (),
        require_inline_images: bool = False,
        history_handoff: HistoryHandoff | None = None,
        active_history_handoff: HistoryHandoff | None = None,
        tool_result_projections: tuple[ToolResultProjection, ...] = (),
        required_staged_tool_result_projections: tuple[ToolResultProjection, ...] = (),
        request_guidance: str | None = None,
        response_token_reserve: int | None = None,
        context_reserves: ContextReserves | None = None,
        rendered_context_window: RenderedChatWindow | None = None,
        context_recovery: ContextRecovery | None = None,
        guarded_pool_input_recovery: GuardedPoolInputRecovery | None = None,
        guarded_pool_cooldown_recovery: GuardedPoolCooldownRecovery | None = None,
        session_input_pin: SessionInputPin | None = None,
        completion_key: str | None = None,
        observe_tool_results: tuple[str, ...] = (),
        expected_destinations: Mapping[str, str] | None = None,
        http_read_timeout: int | None = None,
        record_openai_response: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        _guarded_pool_member: _GuardedPoolMember | None = None,
        **provider_kwargs,
    ) -> str | AsyncGenerator[str, None]:
        """
        Sends a message to an LLM and returns the response.

        This is the primary method for interacting with LLMs. It handles session management,
        context preparation, RAG integration, and both streaming and non-streaming responses.

        ## Standard Usage

        ```python
        # Simple chat
        response = await llm.chat("What is the capital of France?")

        # With session for conversation history
        response = await llm.chat(
            message="Who wrote 1984?",
            session_id="my_session",
            save_session=True
        )
        ```

        ## Routing

        Any provider+model is reachable by spec string, whether or not it has a
        `[providers.*]` section, as long as its credential is in the
        environment. Config is a set of presets, not an allow-list:

        ```python
        await llm.chat("hi", target="xai:grok-4.1-20251117?effort=high")
        ```

        With `[routing]` configured, a call can name a pool (failover across
        interchangeable targets), a lane (a named destination), or a parameter
        profile — or say nothing and let a classifier decide:

        ```python
        await llm.chat("hi", pool="main")        # failover across the pool
        await llm.chat("hi", lane="deep")        # a named destination
        await llm.chat("hi", profile="frugal")   # a parameter bundle
        await llm.chat("refactor this", complexity="high")   # a hint
        await llm.chat("hi", routing={"max_attempts": 5})    # per-call policy
        ```

        Every `[routing]` setting is overridable per call through `routing=`,
        because config is a warm-up rather than a cage.

        **Streaming caveat:** a target is chosen for a streaming call as
        normal, but there is no failover once bytes have been emitted — a
        half-delivered stream cannot be retracted. A stream that fails before
        its first chunk does fail over.

        See `llm.routing.explain()` to find out where a message would go
        without sending it, and the routing subsystem design spec for the
        design.

        ## External RAG Engine Integration

        External RAG engines (like semantiscan) should use this pattern:

        ```python
        # Step 1: External engine retrieves documents
        relevant_docs = await semantiscan_retrieve(query)

        # Step 2: External engine constructs full prompt
        context = format_documents(relevant_docs)
        full_prompt = f"Context:\\n{context}\\n\\nQuestion: {query}\\n\\nAnswer:"

        # Step 3: Call LLMCore with constructed prompt
        response = await llm.chat(
            message=full_prompt,
            enable_rag=False,  # CRITICAL: Prevent double-RAG
            session_id=session_id,
            save_session=True
        )
        ```

        ### Alternative: Using explicitly_staged_items

        For more structured context passing:

        ```python
        # Pass retrieved context as structured items
        context_items = [
            ContextItem(
                type=ContextItemType.USER_TEXT,
                content=doc.content,
                metadata=doc.metadata
            )
            for doc in relevant_docs
        ]

        response = await llm.chat(
            message=query,  # Just the query
            explicitly_staged_items=context_items,
            enable_rag=False,
            session_id=session_id
        )
        ```

        Args:
            message: The user's input message or fully-constructed prompt

            session_id: Optional session ID for conversation continuity. If None,
                creates a temporary session for this interaction only.

            system_message: Initial system message for a session without one.
                Sets the role and personality for this conversation.

            target: A routing spec string -- `"provider:model?params#instance"`.
                Bypasses pools, lanes and classification entirely, which is the
                documented way to reproduce a result. Reachable whether or not
                the provider has a config section.
            pool: Route through this pool, with failover across its members.
            lane: Route to this lane, skipping classification.
            profile: Apply a named parameter profile from
                `[routing.profiles.*]`.
            complexity: A hint for the classifier chain. Names a lane if one
                exists by that name; otherwise read as an effort level.
            effort: Reasoning effort -- one of `none`, `minimal`, `low`,
                `medium`, `high`, `xhigh`, `max`. Folded to the nearest rung
                the target supports, or dropped where it has no reasoning mode.
            routing: Per-call overrides for any `[routing]` setting, e.g.
                `{"max_attempts": 5, "on_refusal": "failover"}`. These win over
                config and environment.
            provider_name: Optional provider override (e.g., 'openai', 'anthropic', 'ollama').
                If None, uses the default provider from configuration.

            model_name: Optional model override (e.g., 'gpt-4', 'claude-3-opus').
                If None, uses the provider's default model.

            stream: If True, returns an async generator for streaming responses.
                If False, waits for complete response before returning.

            save_session: If True and session_id is provided, saves the conversation
                turn to storage. Useful for maintaining conversation history.

            enable_rag: If True, performs internal RAG retrieval before generating response.
                **IMPORTANT FOR EXTERNAL RAG**: Set to False when using external RAG engines
                to prevent double-RAG scenarios.

            rag_retrieval_k: Number of documents to retrieve for internal RAG.
                Only used if enable_rag=True.

            rag_collection_name: Vector store collection name for internal RAG.
                Only used if enable_rag=True.

            rag_metadata_filter: Optional metadata filter for internal RAG queries.
                Only used if enable_rag=True.

            active_context_item_ids: List of context item IDs from the session's workspace
                to include in the prompt. Useful for explicitly referencing stored context.

            explicitly_staged_items: List of Message or ContextItem objects to include
                in the prompt with high priority. **This is the recommended parameter for
                external RAG engines** to pass retrieved context in a structured way.

            prompt_template_values: Dictionary of custom values for RAG prompt template
                placeholders. Allows dynamic prompt customization (e.g., {"project_name": "LLMCore"}).

            tools: Optional list of tools available to the LLM for function calling.

            tool_choice: Optional tool choice strategy ('auto', 'required', or specific tool name).

            retain_tool_requests: Persist a recognized nonstreaming function request with the
                actual assistant message. On feedback, supply one tool result per call, optionally
                preceded by an echo of the saved request. Defaults to additive history.

            validate_tool_proposal: Optional synchronous whole-group predicate for retained native
                function calls. Rejected groups leave a typed assistant observation with no tool calls.
                Return True to accept, False to reject, or a ToolProposalIssue to save a bounded diagnosis.
                A ToolProposalSchemaIssue can include declared constraints from the advertised tool.
            response_token_reserve: Output space to retain in an unguarded model context window.
            context_reserves: Pin the default output reserve and safety margin for unguarded preparation.
            rendered_context_window: A serving tokenizer measurement for the exact direct
                buffered route, as returned by :meth:`measure_rendered_chat_window`.
                This overrides the default reserve for one request and makes the current query
                mandatory. Use the adapter's own generation limit to constrain output.

            extra_messages: Optional list of fully-formed Message objects appended to the
                session history *before* this turn's user message. This is the additive
                hook for native tool-calling loops (R-2): after executing tool calls, a
                caller (e.g. wairu) submits the assistant message carrying ``tool_calls``
                plus the matching ``role="tool"`` result messages here, and lets
                ``message`` carry the follow-up user text. Example::

                    await llm.chat(
                        message="Answer using the tool results above.",
                        session_id=sid,
                        extra_messages=[
                            Message(role=Role.ASSISTANT, content="",
                                    tool_calls=[{"id": "call_1", "type": "function",
                                                 "function": {"name": "f",
                                                              "arguments": "{}"}}]),
                            Message(role=Role.TOOL, content='{"ok": true}',
                                    tool_call_id="call_1"),
                        ],
                    )

                The extra messages are stored in the session like any others (and
                persisted when ``save_session=True``). Providers with a native tool
                protocol (OpenAI-compatible, Anthropic, Gemini, Mistral, Ollama) map
                them to their wire format; others render tool results as user-role
                text. Note the prepared payload always ends with this turn's user
                message, so ``message`` should be non-empty.

            native_search: If ``True``, request that the provider attach its
                *native* server-side web-search / grounding config to this call
                (plan §4/F9 dependency): OpenAI's ``web_search_options``, Google
                Gemini's Google Search grounding tool, or xAI Live Search. This
                is fully additive and conservative — it is only honoured when the
                resolved provider exposes such a surface
                (``provider.supports_native_search(model)``); for every other
                provider it is a silent no-op (logged at debug level), never an
                error. Use :func:`llmcore.model_cards.model_supports_native_search`
                on the resolved model card to decide whether to set it. Defaults
                to ``False`` (today's behaviour, byte-identical).

            request_schedule: Acquire a caller-owned slot for the actual provider
                and model on each non-streaming generation attempt, including failover.
                Guarded text streams acquire on first pull and hold the selected
                slot through provider close and budget settlement.
                Unguarded native streams require a saved completion bound to a
                session input pin. They acquire before opening the adapter and
                hold their slot until the provider stream closes.
            attempt_observer: Optional synchronous sink for call-local provider
                metadata. Returning False records a dropped observation. The
                sink receives no prompt, tool arguments or transport bodies.
            attempt_context: Optional policy for a bounded prepared-context
                manifest delivered to the observer. The equality key is private.
            required_tool_result_ids: Exact result-message IDs for one complete
                native feedback exchange that must fit before dispatch. IDs refer
                to llmcore messages in the reconciled session.
            history_handoff: Optional literal replacement for a verified interval
                of saved messages. Preparation pins the handoff on each route.
            active_history_handoff: Optional later replacement starting after
                the saved user task, which remains required on each route.
                The original interval remains in the stored transcript.
            tool_result_projections: Replace verified, optional native result
                text for preparation only. The native exchange and stored result are preserved.
            required_staged_tool_result_projections: Replace mandatory results from extra_messages
                for preparation only. Supply a session ID and compute each source digest after
                assigning that session ID to the original message.
            request_guidance: User-role guidance prepended only to the prepared
                query. It is required on every route and stays out of saved messages.
            session_input_pin: Require the saved session to match before routing.
            completion_key: Save a verified completion with this attempt on buffered chats
                or on a supported native stream with a confirmed terminal frame.
                A guarded pool records the serving member's separate reservation ID.
            accept_truncated_tool_stream: In a supported pinned native tool stream, save text and
                discard tool fragments after a verified output-limit ending and clean drain.
                Guarded DeepSeek Chat Completions also requires `expected_destinations`.
            accept_tools_disabled_stream_rejection: Seal an unsolicited function proposal
                from a recorded, direct, unguarded native stream when tool use is
                disabled, including a declared catalog with `tool_choice="none"`.
                Nothing callable is persisted or published.
            observe_tool_results: Fingerprint requested tool-result message IDs actually sent
                in a pinned guarded stream. Read the evidence from the saved completion.
            context_recovery: Opt in to a native context rejection receipt.
                A prior receipt permits a smaller retry on the original route.
                A canonical configured recovery target enables the larger-window
                path and pins any bound follow-up calls to that route.
            spend_guard: Atomically admit each text dispatch against
                a caller-owned budget. Requires a priced card and a provider that
                implements guarded transport. A guarded stream uses an explicit
                native Chat Completions target or named pool and requires a provider
                usage trailer. Each pool member reserves at its own tariff. A verified
                HTTP 429 before response opening can select a separately reserved peer.
                A guarded tool stream also requires a pinned completion with retained
                tools. Unconfirmed usage retains its allocation.
            require_guarded_context: Preserve the full system and current query in a
                guarded request. Use the priced ceiling and any smaller verified serving
                window. A local refusal occurs before any spend hold for that candidate.
            expected_destinations: Optional map from canonical resolved target specs to the
                approved revisions returned by preview_chat_destination. A guarded pool must
                supply the complete map. Native dispatch rechecks the selected SDK destination.
                A saved direct buffered request uses preview_buffered_retry_destination and
                supplies one exact target, a completion key and a session input pin.
            guarded_pool_input_recovery: For an initial saved guarded pool stream with a native
                input limit, commit each unsent local refusal before selecting another member. Supply only
                verified previous refusals for the same input on recovery. Opt into
                preparation refusals separately from serialized native input limits.
            guarded_pool_cooldown_recovery: Retain verified pre-answer 429 cooldown deadlines
                and restore them from the same destination-bound saved pool. Cooldowns do not
                count as dispatches or extend on recovery.
            http_read_timeout: Per-request HTTP read timeout in seconds for a supported
                direct unguarded route. The provider instance and model must be explicit.
                The call dispatches once and leaves automatic retries to the caller.
            record_openai_response: Opt into upstream storage and background execution on a saved,
                direct OpenAI Responses stream with an input pin and expected destination. Persist
                the private checkpoint before this async callback returns. It includes the local
                prepared session delta and provider operation identity required by recover_openai_completion.
            **provider_kwargs: Additional provider-specific parameters (e.g., temperature=0.7,
                max_tokens=1000). These vary by provider - see provider documentation.

        Returns:
            For non-streaming (stream=False): The complete response string
            For streaming (stream=True): An async generator yielding response chunks

        Raises:
            ProviderError: If provider interaction fails
            ContextLengthError: If context exceeds model's maximum length
            SessionStorageError: If session save/load fails
            VectorStorageError: If internal RAG retrieval fails
            ValueError: If unsupported provider_kwargs are passed

        Examples:
            Basic chat:
                >>> response = await llm.chat("Hello!")

            With session:
                >>> response = await llm.chat(
                ...     message="Continue our discussion",
                ...     session_id="chat_123"
                ... )

            Streaming:
                >>> async for chunk in await llm.chat(
                ...     message="Tell me a story",
                ...     stream=True
                ... ):
                ...     print(chunk, end="", flush=True)

            External RAG (semantiscan pattern):
                >>> # Semantiscan retrieves and formats context
                >>> context_prompt = semantiscan.build_prompt(query, docs)
                >>> response = await llm.chat(
                ...     message=context_prompt,
                ...     enable_rag=False,  # Critical!
                ...     session_id=session_id
                ... )
        """
        _validate_tool_projection_sources(tool_result_projections, required_staged_tool_result_projections,
                                          extra_messages, session_id)
        # Routing decides the target when asked to, and otherwise stays out of
        # the way: with no routing argument and no pool, lane or classifier
        # chain configured, `routing_plan` is None and resolution below is
        # byte-for-byte what it was before routing existed.
        routing_overrides = (pool, lane, profile, complexity, routing)
        stored_response = admit_stored_response(
            record_openai_response, target=target, stream=stream, save_session=save_session,
            completion_key=completion_key, session_input_pin=session_input_pin,
            expected_destinations=expected_destinations,
            incompatible=(*routing_overrides, spend_guard, context_recovery, http_read_timeout,
                          enable_rag or native_search or None),
        )
        text_recorder = self._openai_text_recorder(session_id)
        stored_text = text_recorder is not None
        if type(require_guarded_context) is not bool or (require_guarded_context and spend_guard is None):
            raise ValueError("require_guarded_context must be boolean and requires a spend guard when enabled")
        admission = self._admit_chat_input(
            target, provider_name, model_name,
            routing_overrides=routing_overrides, pool=pool, effort=effort, provider_kwargs=provider_kwargs,
            stream=stream, save_session=save_session, enable_rag=enable_rag, native_search=native_search,
            tools=tools, tool_choice=tool_choice, retain_tool_requests=retain_tool_requests,
            request_schedule=request_schedule, completion_key=completion_key, session_input_pin=session_input_pin,
            request_guidance=request_guidance, response_token_reserve=response_token_reserve, context_reserves=context_reserves,
            context_recovery=context_recovery, rendered_context_window=rendered_context_window,
            spend_guard=spend_guard, openrouter_quote=openrouter_quote, expected_destinations=expected_destinations,
            http_read_timeout=http_read_timeout, require_inline_images=require_inline_images, extra_messages=extra_messages,
            accept_truncated_tool_stream=accept_truncated_tool_stream,
            accept_tools_disabled_stream_rejection=accept_tools_disabled_stream_rejection,
            stored_response=stored_response or stored_text,
        )
        expected_destinations = admission.expected_destinations
        image_ids = admission.image_ids
        if guarded_pool_input_recovery is not None and not (
            isinstance(guarded_pool_input_recovery, GuardedPoolInputRecovery)
            and spend_guard is not None and pool is not None and stream and completion_key and session_input_pin
            and expected_destinations and isinstance(context_recovery, ContextRecovery)
            and context_recovery.checks_input_limit and context_recovery.retry_after is None
            and context_recovery.target is None and context_recovery.image_limits is None
            and self._routing_manager.settings.reroute_on_context_overflow
        ):
            raise SpendError("Input fallback requires a saved guarded pool stream with an initial native input limit")
        if guarded_pool_cooldown_recovery is not None and not (
            isinstance(guarded_pool_cooldown_recovery, GuardedPoolCooldownRecovery)
            and spend_guard is not None and pool is not None and stream and completion_key and expected_destinations
        ):
            raise SpendError("Cooldown recovery requires a saved guarded stream with pinned pool destinations")
        if spend_guard is not None and pool is not None:
            if not isinstance(pool, str) or not pool or any(value is not None for value in (
                target, provider_name, model_name, lane, profile, complexity, effort, routing,
                _guarded_pool_member,
            )) or native_search or enable_rag:
                raise SpendError("Guarded pooling requires one explicit pool and caller-provided text inputs")
            if completion_key is not None and not stream:
                raise SpendError("Saved guarded pooled completions require native streaming")
            if context_recovery is not None and not (
                isinstance(context_recovery, ContextRecovery) and stream and completion_key and session_input_pin
                and expected_destinations and context_recovery.target is None and context_recovery.image_limits is None
            ):
                raise SpendError("Guarded pool context recovery requires a saved text stream and pinned destinations")
            return await self._chat_guarded_pool(
                pool, message, stream, spend_guard, session_id, system_message, tools, provider_kwargs,
                expected_destinations=expected_destinations, context_recovery=context_recovery,
                input_recovery=guarded_pool_input_recovery,
                cooldown_recovery=guarded_pool_cooldown_recovery,
                options={
                    "save_session": save_session, "tool_choice": tool_choice, "extra_messages": extra_messages,
                    "active_context_item_ids": active_context_item_ids,
                    "explicitly_staged_items": explicitly_staged_items,
                    "prompt_template_values": prompt_template_values, "request_schedule": request_schedule,
                    "attempt_observer": attempt_observer, "attempt_context": attempt_context,
                    "retain_tool_requests": retain_tool_requests, "required_tool_result_ids": required_tool_result_ids,
                    "validate_tool_proposal": validate_tool_proposal,
                    "history_handoff": history_handoff, "active_history_handoff": active_history_handoff,
                    "tool_result_projections": tool_result_projections,
                    "required_staged_tool_result_projections": required_staged_tool_result_projections,
                    "request_guidance": request_guidance,
                    **({"require_guarded_context": True} if require_guarded_context else {}),
                    "session_input_pin": session_input_pin, "completion_key": completion_key,
                    "observe_tool_results": observe_tool_results,
                },
            )
        if spend_guard is None and isinstance(context_recovery, ContextRecovery) and not context_recovery.target:
            if prior := context_recovery.retry_after:
                original = Target(provider=prior.provider, instance=prior.instance, model=prior.model)
                if target is not None:
                    requested = Target.parse(target)
                    if self.preview_chat_target(replace(requested, params={}).spec()) != original:
                        raise ContextRetryRefused("The authorized context recovery route changed")
                    original = replace(original, params=requested.params)
                target = original.spec()
                model_name = prior.model
        # Declarations still count toward context and are sent for prefix
        # caching, but "none" leaves no tools available to the response.
        proposal_tools = None if tool_choice == "none" else tools
        stream_admission = self._admit_chat_recording(
            stream, proposal_tools, target, provider_name, model_name,
            routing_overrides=routing_overrides, effort=effort, provider_kwargs=provider_kwargs,
            request_schedule=request_schedule, spend_guard=spend_guard, completion_key=completion_key,
            session_input_pin=session_input_pin, save_session=save_session, native_search=native_search,
            retain_tool_requests=retain_tool_requests, validate_tool_proposal=validate_tool_proposal,
            observe_tool_results=observe_tool_results,
        )
        guarded_stream = stream_admission.guarded
        scheduled_recorded_stream = stream_admission.scheduled
        result_ids = stream_admission.result_ids
        stage_native_card = bool(
            guarded_stream and openrouter_quote is None and save_session and session_input_pin is not None
            and callable(getattr(spend_guard, "stage_card_native_completion", None))
        )
        stage_native_openrouter = bool(
            guarded_stream and openrouter_quote is not None and openrouter_quote.local_tools
            and callable(getattr(spend_guard, "stage_openrouter_native_completion", None))
        )
        chat_session = None
        reply_input = None
        if session_input_pin is not None:
            if not isinstance(session_input_pin, SessionInputPin) or session_input_pin.session_id != session_id:
                raise ValueError("The input pin must name the selected persistent session")
            # Verify the actual loaded object before routing or context preparation.
            chat_session = await self._session_manager.load_or_create_session(
                session_id, system_message, input_pin=session_input_pin,
            )
            reply_input = snapshot_reply_input(
                chat_session, session_input_pin, retain=any((stage_native_card, stage_native_openrouter, stored_response)),
            )
        target, model_name, bound_recovery, recorded_context_stream = self._authorize_chat_recovery(
            target, provider_name, model_name, context_recovery,
            routing_overrides=routing_overrides, stream=stream, guarded_stream=guarded_stream,
            scheduled_recorded_stream=scheduled_recorded_stream, spend_guard=spend_guard,
            completion_key=completion_key, session_input_pin=session_input_pin,
            expected_destinations=expected_destinations, enable_rag=enable_rag, native_search=native_search,
            tools=tools, tool_choice=tool_choice, stored_text=stored_text,
        )

        if spend_guard is not None and target is None:
            # Preserve the configured provider instance, including its endpoint
            # and credentials, while bypassing pool fallback and classification.
            routing_settings, routing_plan, routing_params = self._routing_manager.settings, None, {}
        else:
            routing_settings, routing_plan, routing_params = await self._resolve_routing(
                message,
                system_message=system_message,
                session_id=session_id,
                tools=tools,
                target=target,
                pool=pool,
                lane=lane,
                profile=profile,
                complexity=complexity,
                effort=effort,
                routing=routing,
                provider_kwargs=provider_kwargs,
            )

        if routing_plan is not None and routing_plan.chosen is not None:
            try:
                active_provider = self._provider_manager.resolve_target(
                    routing_plan.chosen,
                    autoprovision=routing_settings.autoprovision and not (
                        bound_recovery or guarded_stream or _guarded_pool_member or recorded_context_stream or openrouter_quote
                    ),
                    cache=routing_settings.autoprovision_cache,
                )
            except ConfigError as exc:
                if bound_recovery:
                    raise ContextRetryRefused("The authorized context recovery route is unavailable") from exc
                raise
            actual_model = (
                model_name or routing_plan.chosen.model or active_provider.default_model
            )
        else:
            active_provider = self._provider_manager.get_provider(provider_name)
            actual_model = model_name or active_provider.default_model

        bound_route = self._bind_chat_route(
            active_provider, actual_model, routing_plan, target, provider_name,
            stream=stream, completion_key=completion_key, guarded_stream=guarded_stream,
            scheduled_recorded_stream=scheduled_recorded_stream, scheduled_result_proof=stream_admission.scheduled_result_proof,
            scheduled_destination=admission.scheduled_destination, expected_destinations=expected_destinations,
            buffered_destination=admission.buffered_destination,
            effort_provider=stream_admission.effort_provider, keyed_tool_stream=stream_admission.keyed_tool_stream,
            accept_tools_disabled_stream_rejection=accept_tools_disabled_stream_rejection,
            accept_truncated_tool_stream=accept_truncated_tool_stream,
            routing_overrides=(pool, lane, profile, complexity, routing),
            context_recovery=context_recovery, recorded_context_stream=recorded_context_stream,
            bound_recovery=bound_recovery, openrouter_quote=openrouter_quote,
            rendered_context_window=rendered_context_window, timeout_target=admission.timeout_target,
            provider_for_timeout=admission.provider_for_timeout, stage_native_card=stage_native_card,
            stored_text=stored_text,
        )
        active_instance = bound_route.instance
        destination_revision = bound_route.destination_revision
        self._require_stored_openai_route(stored_response or stored_text, active_provider, active_instance, actual_model)
        rendered_context_limit = bound_route.rendered_context_limit
        stream_receipt = bound_route.stream_receipt
        native_scheduled_request = bound_route.native_scheduled_request

        # Routing parameters sit *under* an explicit keyword argument, so a
        # caller's own value always wins (spec 6.1).
        if routing_params:
            provider_kwargs = {**routing_params, **provider_kwargs}

        if image_ids:
            card = self.get_chat_model_card(active_provider, actual_model)
            if (card is None or card.capabilities.vision is not True
                    or getattr(active_provider, "supports_inline_chat_image_data", False) is not True):
                raise ValueError("The selected model has no verified vision capability")

        provider_kwargs = self._filter_provider_kwargs(
            active_provider,
            actual_model,
            provider_kwargs,
            settings=routing_settings,
            from_pool=bool(_guarded_pool_member or (routing_plan is not None and routing_plan.pool)),
        )
        measured_input_count = None
        if rendered_context_window is not None and rendered_context_window.uses_measured_input:
            if response_token_reserve is None or tools or tool_choice is not None or enable_rag or native_search:
                raise ValueError("Measured context requires a standalone text request with a response reserve")
            rendered_context_window.require_bounded_generation(provider_kwargs, response_token_reserve)
            measured_input_count = partial(
                rendered_context_window.require_input, response_format=provider_kwargs.get("response_format"),
            )

        if stream_receipt and (receipt_options := getattr(active_provider, "stream_receipt_options", None)):
            provider_kwargs.update(receipt_options())
        if (stream_receipt and accept_truncated_tool_stream
                and getattr(active_provider, "supports_native_tool_cutoff_receipts", False) is True):
            provider_kwargs["accept_truncated_native_tools"] = True

        guarded_attempt = self._admit_chat_spending(
            active_provider, actual_model, provider_kwargs, spend_guard,
            target=target, active_instance=active_instance, destination_revision=destination_revision,
            completion_key=completion_key, validate_tool_proposal=validate_tool_proposal,
            accept_truncated_tool_stream=accept_truncated_tool_stream,
            openrouter_quote=openrouter_quote, pool_member=_guarded_pool_member, stream=stream,
            stage_native_card=bool(stage_native_card and stream_receipt and active_instance and destination_revision),
            stage_native_openrouter=stage_native_openrouter,
        )

        # Load or create session
        if chat_session is None:
            chat_session = await self._session_manager.load_or_create_session(session_id, system_message)
        if _guarded_pool_member is not None or require_guarded_context:
            # A candidate can fail before dispatch. Keep the pinned session untouched even
            # with a storage implementation that returns shared objects.
            chat_session = chat_session.model_copy(deep=True)
        handoff, active_handoff = resolve_history_handoffs(chat_session, history_handoff, active_history_handoff)
        if handoff is not None or active_handoff is not None or tool_result_projections or required_staged_tool_result_projections:
            chat_session = chat_session.model_copy(update={"messages": list(chat_session.messages)})
        chat_session = self._with_initial_system_message(chat_session, system_message)
        if not session_id:  # If it was a temporary session, cache it
            self._transient_sessions_cache[chat_session.id] = chat_session

        # Build user message metadata (Issue 3 fix: track context info for user messages)
        user_message_metadata: dict[str, Any] = {
            "provider": active_provider.get_name(),
            "model": actual_model,
        }
        if enable_rag:
            user_message_metadata["rag_enabled"] = True
            if rag_collection_name:
                user_message_metadata["rag_collection"] = rag_collection_name
            if rag_retrieval_k:
                user_message_metadata["rag_k"] = rag_retrieval_k
        if active_context_item_ids:
            user_message_metadata["active_context_item_ids"] = active_context_item_ids
        if explicitly_staged_items:
            user_message_metadata["staged_items_count"] = len(explicitly_staged_items)
        if prompt_template_values:
            user_message_metadata["prompt_template_values"] = list(prompt_template_values.keys())

        # R-2 tool-role protocol: append caller-provided turn messages (e.g. an
        # assistant message carrying tool_calls plus the matching role="tool"
        # results) to the session before this turn's user message. They are
        # stored — and persisted via save_session — like any other message.
        if extra_messages:
            if retain_tool_requests or required_staged_tool_result_projections:
                extra_messages = reconcile_feedback(chat_session.messages, extra_messages)
            for extra in extra_messages:
                if extra.session_id != chat_session.id:
                    extra = extra.model_copy(update={"session_id": chat_session.id})
                chat_session.messages.append(extra)
            chat_session.updated_at = datetime.now(UTC)

        # Add user message to session with metadata
        current_query = chat_session.add_message(message, Role.USER, metadata=user_message_metadata)

        prepared = await self._prepare_chat_dispatch(
            chat_session, active_provider, actual_model, active_instance, current_query,
            message=message, stream=stream, tools=tools, enabled_rag=enable_rag, rag_k=rag_retrieval_k,
            rag_collection=rag_collection_name, rag_metadata_filter=rag_metadata_filter,
            active_context_item_ids=active_context_item_ids, explicitly_staged_items=explicitly_staged_items,
            prompt_template_values=prompt_template_values, required_tool_result_ids=required_tool_result_ids,
            image_ids=image_ids, handoff=handoff, active_handoff=active_handoff,
            tool_result_projections=tool_result_projections,
            required_staged_tool_result_projections=required_staged_tool_result_projections,
            request_guidance=request_guidance,
            response_token_reserve=response_token_reserve, context_reserves=context_reserves, extra_messages=extra_messages,
            rendered_context_limit=rendered_context_limit, measured_input_count=measured_input_count,
            context_recovery=context_recovery, bound_recovery=bound_recovery, routing_plan=routing_plan,
            guarded_attempt=guarded_attempt, pool_member=_guarded_pool_member, result_ids=result_ids,
            attempt_observer=attempt_observer, attempt_context=attempt_context,
            require_guarded_context=require_guarded_context,
        )
        context_details = prepared.details
        context_payload = context_details.prepared_messages
        observations = prepared.observations
        guarded_attempt = prepared.guarded_attempt
        tool_result_capture = prepared.tool_result_capture

        def verify_rendered_context():
            rendered_context_window.require(active_provider, actual_model, active_instance)
            if measured_input_count is not None:
                measured_input_count(context_payload)

        # F9 dependency: provider-native web-search routing. Additive and
        # conservative — only forwarded to providers that expose a native search
        # surface, so it is a clean no-op (never an error) everywhere else.
        native_search_call_kwargs: dict[str, Any] = {}
        if native_search:
            if active_provider.supports_native_search(actual_model):
                native_search_call_kwargs["native_search"] = True
            else:
                logger.debug(
                    "native_search requested but provider '%s' (model '%s') has "
                    "no native search surface; ignoring.",
                    active_provider.get_name(),
                    actual_model,
                )

        # Call provider. When routing chose from a pool, this goes through the
        # attempt loop so a 429 or an empty wallet moves to a peer; a 400 or a
        # refusal does not, since those fail everywhere.
        #
        # Streaming is deliberately excluded: once bytes have reached the
        # caller the call cannot be retracted, so there is nothing honest to
        # fail over to. A stream that fails before its first chunk is still
        # covered, because that failure happens inside this await.
        if prepared.pooled:
            response_data, active_provider, actual_model, active_instance = await self._call_with_failover(
                plan=routing_plan,
                request_schedule=request_schedule,
                observations=observations,
                **({"context_recovery": context_recovery} if context_recovery is not None else {}),
                initial_rejection=prepared.initial_rejection,
                settings=routing_settings,
                provider=active_provider,
                model=actual_model,
                context_payload=context_payload,
                context_details=context_details,
                chat_session=chat_session,
                tools=tools,
                tool_choice=tool_choice,
                native_search=native_search,
                native_search_call_kwargs=native_search_call_kwargs,
                provider_kwargs=provider_kwargs,
                # Reuse the first preparation's inputs on a failover route.
                **prepared.options,
            )
        else:
            dispatch = partial(
                call_provider, active_provider, schedule=request_schedule, instance=active_instance,
                observations=observations, observed_context=context_details,
                **({"before_dispatch": verify_rendered_context} if rendered_context_window is not None else {}),
                **({"deferred_stream_open": True} if scheduled_recorded_stream else {}),
                **({"scheduled_request": ScheduledChatRequest(
                    destination_revision, tool_result_capture, stored_openai_response=stored_response or stored_text,
                    expected_model=actual_model,
                )}
                   if native_scheduled_request else {}),
                **({"context_recovery": context_recovery} if context_recovery is not None else {}),
                **({"http_read_timeout": http_read_timeout} if http_read_timeout is not None else {}),
                context=context_payload,
                model=actual_model,
                stream=stream,
                tools=tools,
                tool_choice=tool_choice,
                **({"guarded_attempt": guarded_attempt} if guarded_attempt else {}),
                **native_search_call_kwargs,
                **stored_response_options(
                    record_openai_response, session=chat_session, prior=reply_input, pin=session_input_pin,
                    key=completion_key, target=target, destination=destination_revision, context=context_details,
                    tools=proposal_tools, retain=retain_tool_requests, accept_truncated=accept_truncated_tool_stream,
                    accept_disabled=accept_tools_disabled_stream_rejection, scheduled=native_scheduled_request,
                    tool_result_capture=tool_result_capture,
                ),
                **openai_text_checkpoint_options(text_recorder, target=target, destination=destination_revision,
                                                scheduled=scheduled_recorded_stream),
                **{**provider_kwargs, **admission.buffered_dispatch_options(destination_revision)},
            )

            if all(owner is None for owner in (
                request_schedule, completion_key, context_recovery, guarded_attempt, rendered_context_window,
                http_read_timeout, text_recorder,
            )):
                response_data = await self._provider_manager._run_chat_attempts(
                    active_provider, actual_model, stream, dispatch, raise_unexpected=True,
                )
            else:
                response_data = await dispatch()

        # Handle response
        if stream:
            stream_completion = (
                (session_input_pin, completion_key)
                if session_input_pin is not None and completion_key is not None
                and stream_receipt else None
            )
            named_tool_stop = getattr(active_provider, "named_tool_stream_stop", None) if stream_completion else None
            return self._stream_response_wrapper_with_introspection(
                response_data,
                active_provider,
                chat_session,
                save_session,
                context_details,  # Pass context_details for post-stream update
                actual_model,
                observation=observations.latest if observations else None,
                guarded=guarded_stream,
                pinned_publication=stored_response,
                stored_text=stored_text,
                **({"managed_openrouter": True} if openrouter_quote is not None else {}),
                **({"native_openrouter_attempt": guarded_attempt}
                   if guarded_attempt and guarded_attempt.stage_native_openrouter else {}),
                **({"native_card_attempt": guarded_attempt}
                   if guarded_attempt and guarded_attempt.stage_native_card else {}),
                reply_input=reply_input,
                destination_revision=destination_revision,
                instance=active_instance,
                **({"deferred_open": True} if scheduled_recorded_stream else {}),
                **({"pool_member": _guarded_pool_member} if _guarded_pool_member else {}),
                **({"tool_result_capture": tool_result_capture} if tool_result_capture is not None else {}),
                **({
                    "completion": stream_completion,
                    "retain_stream_replay": retain_tool_requests, "allow_stream_tools": bool(proposal_tools),
                    "validate_tool_proposal": validate_tool_proposal,
                    "proposal_tools": proposal_tools,
                    "named_tool_stop": named_tool_stop(tool_choice, proposal_tools) if callable(named_tool_stop) else None,
                    "accept_truncated_tool_stream": accept_truncated_tool_stream,
                    "accept_tools_disabled_stream_rejection": accept_tools_disabled_stream_rejection,
                } if stream_completion else {}),
            )
        return await self._finish_buffered_chat(
            response_data, active_provider, actual_model, chat_session, context_details,
            active_instance=active_instance, destination_revision=destination_revision,
            retain_tool_requests=retain_tool_requests, validate_tool_proposal=validate_tool_proposal, tools=proposal_tools,
            save_session=save_session, completion_key=completion_key, session_input_pin=session_input_pin,
            spend_guard=spend_guard, guarded_attempt=guarded_attempt, openrouter_quote=openrouter_quote,
            pool_member=_guarded_pool_member,
        )

    def _admit_chat_input(
        self,
        target: str | None,
        provider_name: str | None,
        model_name: str | None,
        *,
        routing_overrides: tuple[Any, ...],
        pool: str | None,
        effort: str | None,
        provider_kwargs: dict[str, Any],
        stream: bool,
        save_session: bool,
        enable_rag: bool,
        native_search: bool,
        tools: list[Tool] | None,
        tool_choice: str | None,
        retain_tool_requests: bool,
        request_schedule: RequestSchedule | None,
        completion_key: str | None,
        session_input_pin: SessionInputPin | None,
        request_guidance: str | None,
        response_token_reserve: int | None,
        context_reserves: ContextReserves | None,
        context_recovery: ContextRecovery | None,
        rendered_context_window: RenderedChatWindow | None,
        spend_guard: SpendGuard | None,
        openrouter_quote: OpenRouterTextQuote | None,
        expected_destinations: Mapping[str, str] | None,
        http_read_timeout: int | None,
        require_inline_images: bool,
        extra_messages: list[Message] | None,
        accept_truncated_tool_stream: bool,
        accept_tools_disabled_stream_rejection: bool,
        stored_response: bool = False,
    ) -> _ChatInputAdmission:
        """Validate call-level constraints before loading a session or selecting a route."""
        validate_request_guidance(request_guidance)
        validate_response_token_reserve(response_token_reserve)
        timeout_target = None
        provider_for_timeout = None
        if http_read_timeout is not None:
            if (native_search or any(value is not None for value in (*routing_overrides, spend_guard))
                    or (target is None and (not provider_name or not model_name))):
                raise ValueError("A read-timeout override requires one explicit unguarded provider instance and model")
            pinned = target or Target(provider_name, model_name, instance=provider_name).spec()
            provider_for_timeout = self._pinned_chat_provider(pinned, provider_name, model_name)
            if getattr(provider_for_timeout, "supports_chat_read_timeout", False) is not True:
                raise ConfigError("The selected route does not support a per-request HTTP read timeout")
            timeout_target = Target.parse(pinned)
        if response_token_reserve is not None and spend_guard is not None:
            raise ValueError("A per-request response reserve requires an unguarded model context window")
        if context_reserves is not None and (not isinstance(context_reserves, ContextReserves) or spend_guard is not None):
            raise ValueError("Context reserves require an unguarded chat request")
        if rendered_context_window is not None and (
            not isinstance(rendered_context_window, RenderedChatWindow)
            or stream or spend_guard is not None or context_recovery is not None
            or any(value is not None for value in routing_overrides)
        ):
            raise ValueError("A rendered context window requires a direct buffered request")
        if openrouter_quote is not None:
            if (
                not isinstance(openrouter_quote, OpenRouterTextQuote) or spend_guard is None or not target
                or not expected_destinations or enable_rag or native_search
                or any(value is not None for value in (*routing_overrides, effort))
                or provider_kwargs.keys() - {"response_format"}
                or ("response_format" in provider_kwargs and not openrouter_quote.structured_outputs)
            ):
                raise SpendError("Managed OpenRouter spending requires a pinned request with its quoted cap")
            if openrouter_quote.local_tools:
                if not (stream and save_session and completion_key and session_input_pin and retain_tool_requests
                        and tool_choice in (None, "auto")):
                    raise SpendError("Managed OpenRouter function tools require a pinned saved stream")
            elif save_session or tools or tool_choice is not None or completion_key is not None or context_recovery is not None:
                raise SpendError("An OpenRouter text quote only admits a transient text request")
        image_ids = ()
        if require_inline_images:
            from .providers.inline_media import inline_image_data_url

            images = [m for m in extra_messages or () if m.role == Role.USER and m.metadata.get("inline_images")]
            image_ids = tuple(m.id for m in images)
            if not image_ids or len(set(image_ids)) != len(image_ids):
                raise ValueError("Required inline images need unique extra user messages with image metadata")
            if any(
                "content_parts" in message.metadata
                or not isinstance(message.metadata["inline_images"], list)
                or any(not inline_image_data_url(image) or "url" in image or "image_url" in image or "type" in image
                       for image in message.metadata["inline_images"])
                for message in images
            ):
                raise ValueError("Required inline images need local base64 data and an image media type")
            if any(value is not None for value in routing_overrides) or (
                target is None and self._uses_default_routing(self._routing_manager.settings)
            ):
                raise ValueError("Required inline images need a direct vision route")
            if effort is not None and self._pinned_chat_provider(target, provider_name, model_name) is None:
                raise ValueError("Reasoning effort with required inline images needs one pinned provider and model")
        scheduled_destination = bool(
            spend_guard is None and stream and request_schedule is not None and completion_key and target
            and all(value is None for value in routing_overrides)
        )
        buffered_destination = False
        if expected_destinations is not None:
            buffered_destination = bool(
                not stream and spend_guard is None and save_session and completion_key and session_input_pin
                and not (enable_rag or native_search) and all(value is None for value in routing_overrides)
                and self._pinned_chat_provider(target, provider_name, model_name)
            )
            if (
                (spend_guard is None and not (scheduled_destination or buffered_destination or stored_response))
                or bool(target) == bool(pool)
                or not isinstance(expected_destinations, Mapping) or not expected_destinations
                or any(not isinstance(key, str) or not isinstance(revision, str)
                       or not re.fullmatch(r"[0-9a-f]{64}", revision)
                       for key, revision in expected_destinations.items())
            ):
                raise SpendError(
                    "Destination binding requires a guarded target or pool, a saved scheduled stream or a saved direct buffered target"
                )
            expected_destinations = dict(expected_destinations)
        if type(accept_truncated_tool_stream) is not bool or (accept_truncated_tool_stream and not (
            stream and tools and completion_key and session_input_pin is not None and (spend_guard is None or target)
        )):
            raise ValueError("Truncated tool recovery requires a pinned native tool stream")
        if type(accept_tools_disabled_stream_rejection) is not bool or (
            accept_tools_disabled_stream_rejection and not (
                stream and (tool_choice == "none" or (not tools and tool_choice is None)) and completion_key
                and session_input_pin is not None and spend_guard is None
            )
        ):
            raise ValueError(
                "Tools-disabled stream rejection requires an unguarded, pinned recorded native stream with tool use disabled"
            )
        return _ChatInputAdmission(
            image_ids, expected_destinations, scheduled_destination, buffered_destination, timeout_target, provider_for_timeout,
        )

    def _admit_chat_recording(
        self,
        stream: bool,
        tools: list[Tool] | None,
        target: str | None,
        provider_name: str | None,
        model_name: str | None,
        *,
        routing_overrides: tuple[Any, ...],
        effort: str | None,
        provider_kwargs: dict[str, Any],
        request_schedule: RequestSchedule | None,
        spend_guard: SpendGuard | None,
        completion_key: str | None,
        session_input_pin: SessionInputPin | None,
        save_session: bool,
        native_search: bool,
        retain_tool_requests: bool,
        validate_tool_proposal: ToolProposalValidator | None,
        observe_tool_results: tuple[str, ...],
    ) -> _ChatStreamAdmission:
        """Admit recording modes before any call can affect a pinned session."""
        keyed_tool_stream = bool(completion_key is not None and stream and tools)
        if validate_tool_proposal is not None and (not callable(validate_tool_proposal) or not retain_tool_requests or not tools):
            raise ValueError("Tool proposal validation requires an advertised, retained tool catalog")
        guarded_stream = stream and spend_guard is not None
        scheduled_recorded_stream = request_schedule is not None and stream and not guarded_stream
        result_ids = tool_result_ids(observe_tool_results)
        scheduled_result_proof = bool(result_ids and scheduled_recorded_stream)
        if result_ids and (
            completion_key is None or not (guarded_stream or scheduled_recorded_stream)
            or (scheduled_result_proof and (not target or any(
                value is not None for value in routing_overrides
            )))
        ):
            raise ValueError("Stream tool result observations require a pinned guarded completion or a direct scheduled completion")
        if completion_key is not None:
            validate_completion_key(completion_key)
            if (
                session_input_pin is None or not save_session or (spend_guard is not None and not stream)
                or (tools and not retain_tool_requests)
                or (stream and native_search)
            ):
                raise ValueError("Saved completions require pinned, persistent chat with retained tools and a supported transport")
        effort_provider = None
        if stream and completion_key is not None and not guarded_stream and (
            effort is not None or provider_kwargs.get("reasoning_effort") is not None
        ):
            effort_provider = self._pinned_chat_provider(target, provider_name, model_name)
            if effort_provider is None or any(
                value is not None for value in routing_overrides
            ):
                raise ValueError("Recorded effort requires one pinned provider instance and model")
        if keyed_tool_stream and (
            any(value is not None for value in routing_overrides)
            or (effort is not None and effort_provider is None)
            or (target is None and self._uses_default_routing(self._routing_manager.settings))
        ):
            raise ValueError("A recorded tool stream requires a direct configured route")
        return _ChatStreamAdmission(
            guarded_stream, scheduled_recorded_stream, result_ids, scheduled_result_proof, effort_provider, keyed_tool_stream,
        )

    def _authorize_chat_recovery(
        self,
        target: str | None,
        provider_name: str | None,
        model_name: str | None,
        context_recovery: ContextRecovery | None,
        *,
        routing_overrides: tuple[Any, ...],
        stream: bool,
        guarded_stream: bool,
        scheduled_recorded_stream: bool,
        spend_guard: SpendGuard | None,
        completion_key: str | None,
        session_input_pin: SessionInputPin | None,
        expected_destinations: Mapping[str, str] | None,
        enable_rag: bool,
        native_search: bool,
        tools: list[Tool] | None,
        tool_choice: str | None,
        stored_text: bool = False,
    ) -> tuple[str | None, str | None, str | None, bool]:
        """Check the retry authorization and guarded route after input-pin verification."""
        recorded_context_stream = stream and not guarded_stream and context_recovery is not None
        bound_recovery = context_recovery.target if isinstance(context_recovery, ContextRecovery) else None
        if context_recovery is not None:
            if not isinstance(context_recovery, ContextRecovery):
                raise ValueError("Invalid native context recovery policy")
            if spend_guard is not None:
                if not (
                    guarded_stream and target and completion_key and session_input_pin and expected_destinations
                    and not bound_recovery and context_recovery.image_limits is None
                ):
                    raise ValueError("Guarded context recovery requires a saved stream on one pinned text destination")
            if bound_recovery:
                if enable_rag or native_search:
                    raise ContextRetryRefused("A bound context recovery call requires caller-provided inputs")
                try:
                    selected = self.preview_context_retry_target(bound_recovery)
                except (ValueError, ConfigError) as exc:
                    raise ContextRetryRefused("The authorized context recovery route is unavailable") from exc
                if selected.spec() != bound_recovery:
                    raise ContextRetryRefused("The authorized context recovery route changed")
                target, model_name = bound_recovery, selected.model
            if recorded_context_stream:
                if (
                    not (completion_key and session_input_pin)
                    or bound_recovery or context_recovery.image_limits or enable_rag or native_search
                    or any(value is not None for value in routing_overrides)
                ):
                    raise ValueError("Recorded stream context recovery requires a saved stream on one direct text route")
                if not self.can_record_context_stream(provider_name, target=target, model_name=model_name):
                    raise ConfigError("The selected adapter cannot recover a recorded stream's context")
        if scheduled_recorded_stream and completion_key is None and not stored_text:
            raise ValueError("Scheduled streaming requires a guarded or saved native completion")
        if spend_guard is not None:
            if native_search or enable_rag or any(routing_overrides):
                raise SpendError("A shared spending guard requires an exact text route")
            if guarded_stream and target is None:
                raise SpendError("Guarded streams require an explicit target")
            if guarded_stream and (tools or tool_choice is not None) and completion_key is None:
                raise SpendError("Guarded tool streams require a pinned completion")
            if target is not None:
                pinned = Target.parse(target)
                if not pinned.model or (model_name and pinned.model != model_name):
                    raise SpendError("Shared spending requires one explicit model")
        return target, model_name, bound_recovery, recorded_context_stream

    def _bind_chat_route(
        self,
        active_provider: BaseProvider,
        actual_model: str,
        routing_plan: RoutingPlan | None,
        target: str | None,
        provider_name: str | None,
        *,
        stream: bool,
        completion_key: str | None,
        guarded_stream: bool,
        scheduled_recorded_stream: bool,
        scheduled_result_proof: bool,
        scheduled_destination: bool,
        expected_destinations: Mapping[str, str] | None,
        buffered_destination: bool,
        effort_provider: BaseProvider | None,
        keyed_tool_stream: bool,
        accept_tools_disabled_stream_rejection: bool,
        accept_truncated_tool_stream: bool,
        routing_overrides: tuple[Any, ...],
        context_recovery: ContextRecovery | None,
        recorded_context_stream: bool,
        bound_recovery: str | None,
        openrouter_quote: OpenRouterTextQuote | None,
        rendered_context_window: RenderedChatWindow | None,
        timeout_target: Target | None,
        provider_for_timeout: BaseProvider | None,
        stage_native_card: bool = False,
        stored_text: bool = False,
    ) -> _ChatRouteBinding:
        """Bind the selected provider's native capabilities and destination to this request."""
        stream_receipt = stream and (completion_key is not None or stored_text) and self._can_seal_native_stream(active_provider, actual_model)
        if scheduled_recorded_stream and not stream_receipt:
            raise ValueError("Scheduled recorded streaming requires an adapter with terminal stream receipts")
        native_scheduled_request = scheduled_result_proof or (stored_text and scheduled_recorded_stream) or (
            scheduled_destination and expected_destinations is not None
        )
        if native_scheduled_request and not self._can_observe_scheduled_stream_results(active_provider, actual_model):
            raise ConfigError("The selected adapter cannot confirm tool results on a scheduled stream")
        if effort_provider is not None and (not stream_receipt or active_provider is not effort_provider):
            raise ValueError("The original pinned effort route cannot save a stream receipt")
        if stream and completion_key is not None and not stream_receipt and (
            keyed_tool_stream or callable(getattr(active_provider, "supports_recorded_stream", None))
        ):
            raise ValueError("A recorded stream requires an adapter with terminal stream receipts")
        if accept_tools_disabled_stream_rejection and (
            any(value is not None for value in routing_overrides)
            or not stream_receipt
        ):
            raise ValueError("A recorded tools-disabled stream rejection requires a direct native stream")
        if guarded_stream:
            if openrouter_quote is None:
                self._require_guarded_stream_provider(active_provider, actual_model)
            if accept_truncated_tool_stream and not (target and self._can_recover_guarded_tool_cutoff(
                active_provider, actual_model, destination_bound=expected_destinations is not None,
            )):
                raise SpendError("Guarded tool cutoff recovery requires a supported pinned stream and destination binding")
            if completion_key is not None and not stream_receipt:
                raise SpendError("The selected adapter cannot save a guarded stream")
            if (context_recovery is not None
                    and getattr(active_provider, "supports_guarded_context_recovery", False) is not True):
                raise ConfigError("The selected adapter cannot recover a guarded stream's context")

        chosen = routing_plan.chosen if routing_plan else None
        preferred = (chosen.instance or chosen.provider) if chosen else provider_name
        active_instance = self._provider_manager.configured_name(active_provider, preferred)
        rendered_context_limit = None
        if rendered_context_window is not None:
            if routing_plan is not None and routing_plan.pool:
                raise ValueError("A rendered context window cannot size a pool")
            rendered_context_limit = rendered_context_window.require(active_provider, actual_model, active_instance)
        if timeout_target is not None and (
            (routing_plan is not None and (routing_plan.pool is not None or target is None))
            or (active_provider is not provider_for_timeout)
            or (active_instance, actual_model) != (timeout_target.instance, timeout_target.model)
        ):
            raise ConfigError("The read-timeout override no longer matches the selected provider instance and model")
        if recorded_context_stream and (
            not stream_receipt or not active_instance
            or not supports_recovery_dispatch(active_provider, actual_model, stream=True)
        ):
            raise ConfigError("The selected adapter cannot recover a recorded stream's context")
        destination_revision = None
        if expected_destinations is not None or native_scheduled_request:
            resolved = Target(provider=adapter_name(active_provider), instance=active_instance, model=actual_model)
            if buffered_destination:
                destination_revision = active_provider.buffered_chat_destination_for_model(actual_model)
            else:
                destination_revision = active_provider.chat_destination_for_model(actual_model)
            if not destination_revision or (
                expected_destinations is not None and expected_destinations != {resolved.spec(): destination_revision}
            ):
                raise DestinationChanged()
        elif stage_native_card and stream_receipt and active_instance:
            destination_revision = active_provider.chat_destination_for_model(actual_model)
        if bound_recovery and Target(
            provider=adapter_name(active_provider), instance=active_instance, model=actual_model,
        ).spec() != bound_recovery:
            raise ContextRetryRefused("The authorized context recovery route changed")
        return _ChatRouteBinding(
            active_instance, destination_revision, rendered_context_limit, stream_receipt, native_scheduled_request,
        )

    def _admit_chat_spending(
        self,
        active_provider: BaseProvider,
        actual_model: str,
        provider_kwargs: dict[str, Any],
        spend_guard: SpendGuard | None,
        *,
        target: str | None,
        active_instance: str | None,
        destination_revision: str | None,
        completion_key: str | None,
        validate_tool_proposal: ToolProposalValidator | None,
        openrouter_quote: OpenRouterTextQuote | None,
        pool_member: _GuardedPoolMember | None,
        stream: bool,
        accept_truncated_tool_stream: bool = False,
        stage_native_card: bool = False,
        stage_native_openrouter: bool = False,
    ) -> GuardedAttempt | None:
        """Bind spending to the selected model, tariff and expected destination."""
        guarded_attempt = None
        if spend_guard is not None:
            limit = provider_kwargs.get("max_output_tokens", provider_kwargs.get(
                "max_completion_tokens", provider_kwargs.get("max_tokens", spend_guard.output_limit),
            ))
            if type(limit) is not int or type(spend_guard.output_limit) is not int:
                raise SpendError("Invalid shared output-token limit")
            if openrouter_quote is not None:
                if (getattr(active_provider, "requires_explicit_managed_quote", False) is not True
                    or (active_instance, actual_model) != (openrouter_quote.configured_instance, openrouter_quote.model)
                    or Target.parse(target).params or openrouter_quote.output_limit > spend_guard.output_limit):
                    raise SpendError("The managed OpenRouter request differs from its pinned quote")
                quote = openrouter_quote
            else:
                quote = self._quote_chat_request(
                    active_provider, actual_model, min(limit, spend_guard.output_limit), stream=stream,
                    in_pool=pool_member is not None,
                )
                quote = replace(quote, configured_instance=active_instance)
            spend_attempt = completion_key
            if pool_member:
                expected = pool_member
                if (
                    (adapter_name(active_provider), active_instance, actual_model) != (
                        expected.target.provider, expected.target.instance, expected.target.model,
                    )
                    or quote.price_revision != expected.quote.price_revision
                    or quote.ceiling_nusd > expected.quote.ceiling_nusd
                ):
                    raise SpendError("The guarded pool member changed after local preview")
                spend_attempt = expected.spend_attempt_id
            guarded_attempt = GuardedAttempt(
                spend_guard, quote, completion_key=spend_attempt,
                expected_destination_revision=destination_revision,
                allow_tool_proposal_rejection=validate_tool_proposal is not None,
                accept_truncated_tool_stream=accept_truncated_tool_stream,
                stage_native_card=stage_native_card,
                stage_native_openrouter=stage_native_openrouter,
            )
        return guarded_attempt

    async def _prepare_chat_dispatch(
        self,
        chat_session: ChatSession,
        active_provider: BaseProvider,
        actual_model: str,
        active_instance: str | None,
        current_query: Message,
        *,
        message: str,
        stream: bool,
        tools: list[Tool] | None,
        enabled_rag: bool,
        rag_k: int | None,
        rag_collection: str | None,
        rag_metadata_filter: dict[str, Any] | None,
        active_context_item_ids: list[str] | None,
        explicitly_staged_items: list[Message | ContextItem] | None,
        prompt_template_values: dict[str, str] | None,
        required_tool_result_ids: tuple[str, ...],
        image_ids: tuple[str, ...],
        handoff: ResolvedHistoryHandoff | None,
        active_handoff: ResolvedHistoryHandoff | None,
        tool_result_projections: tuple[ToolResultProjection, ...],
        required_staged_tool_result_projections: tuple[ToolResultProjection, ...],
        request_guidance: str | None,
        response_token_reserve: int | None,
        context_reserves: ContextReserves | None,
        extra_messages: list[Message] | None,
        rendered_context_limit: int | None,
        measured_input_count: Callable[[list[Message]], int] | None,
        context_recovery: ContextRecovery | None,
        bound_recovery: str | None,
        routing_plan: RoutingPlan | None,
        guarded_attempt: GuardedAttempt | None,
        pool_member: _GuardedPoolMember | None,
        result_ids: frozenset[str],
        attempt_observer: AttemptObserver | None,
        attempt_context: AttemptContextPolicy | None,
        require_guarded_context: bool,
    ) -> _PreparedChat:
        """Prepare the first attempt and pass the same inputs to eligible fallback routes."""
        prior = context_recovery.retry_after if context_recovery is not None else None
        preparation_retry = prior if isinstance(prior, PreparationInputRejection) else None
        route = (adapter_name(active_provider), active_instance, actual_model)
        if preparation_retry is not None and route != (
            preparation_retry.provider, preparation_retry.instance, preparation_retry.model,
        ):
            raise ContextRetryRefused("The preparation retry route changed")
        local_limit = guarded_attempt.quote.input_limit if guarded_attempt else None
        if bound_recovery:
            local_limit = await self._memory_manager._get_precise_context_length(active_provider, actual_model)
            if type(local_limit) is not int or local_limit <= 0:
                raise ContextRetryRefused("The authorized route has no usable context window")
        guarded_window = None
        if require_guarded_context:
            guarded_window = await self._memory_manager.guarded_context_window(active_provider, actual_model, local_limit)
            local_limit = guarded_window.tokens
            response_token_reserve = max(self.default_response_token_reserve, guarded_attempt.quote.output_limit)
        elif guarded_attempt is not None and response_token_reserve is None:
            # Guarded preparation must preserve the current query and refuse an
            # oversized mandatory payload before the adapter admits spending.
            reserves = context_reserves or self.default_context_reserves
            response_token_reserve = reserves.reserved_response_tokens
        tool_schema_tokens = (
            estimate_tool_schema_tokens(tools, model=actual_model, counter=EstimateCounter())
            if local_limit is not None else estimate_tool_schema_tokens(tools, model=actual_model)
        )

        preparation_options: dict[str, Any] = {
            "rag_enabled": enabled_rag,
            "rag_k": rag_k,
            "rag_collection": rag_collection,
            "rag_metadata_filter": rag_metadata_filter,
            "active_context_item_ids": active_context_item_ids,
            "explicitly_staged_items": explicitly_staged_items,
            "prompt_template_values": prompt_template_values,
            "tool_schema_tokens": tool_schema_tokens,
        }
        if attempt_observer is not None and attempt_context is not None and (
            attempt_context.capture_manifest or attempt_context.capture_preparation
        ):
            preparation_options["observe_preparation"] = True
        if required_tool_result_ids:
            preparation_options["required_tool_result_ids"] = required_tool_result_ids
        if image_ids:
            preparation_options["required_inline_image_ids"] = image_ids
        if handoff is not None:
            preparation_options["history_handoff"] = handoff
        if active_handoff is not None:
            preparation_options["active_history_handoff"] = active_handoff
        if tool_result_projections:
            preparation_options["tool_result_projections"] = tool_result_projections
        if required_staged_tool_result_projections:
            preparation_options["required_staged_tool_result_projections"] = required_staged_tool_result_projections
        if request_guidance is not None:
            preparation_options["request_guidance"] = request_guidance
        if response_token_reserve is not None:
            preparation_options["response_token_reserve"] = response_token_reserve
        if context_reserves is not None:
            preparation_options["context_reserves"] = context_reserves
        if rendered_context_limit is not None:
            preparation_options["rendered_context_limit"] = rendered_context_limit
        if measured_input_count is not None:
            preparation_options["measured_input_count"] = measured_input_count
        observations = None
        if pool_member is not None:
            observations = pool_member.observations
        elif attempt_observer is not None:
            observations = ObservationRequest(attempt_observer, routing_plan.pool if routing_plan else None, attempt_context)
        pooled = routing_plan is not None and routing_plan.pool and not stream
        initial_rejection = None
        try:
            context_details = await self._memory_manager.prepare_context(
                session=chat_session,
                provider_name=active_instance or active_provider.get_name(),
                model_name=actual_model,
                **preparation_options,
                **({"local_context_limit": local_limit} if local_limit is not None else {}),
            )
        except RequiredContextOverflow as error:
            if guarded_window is not None:
                error.context_window_evidence = guarded_window
            if not pooled:
                error.request_not_sent = True
                if observations is not None:
                    observations.reject_required_context(adapter_name(active_provider), active_instance, actual_model,
                                                         streaming=stream, error=error)
                retain_refusal = (
                    context_recovery is not None and context_recovery.checks_input_limit
                    and context_recovery.image_limits is None and context_recovery.target is None
                    and (pool_member is None or preparation_retry is not None)
                ) or (pool_member is not None and pool_member.retain_preparation_refusal)
                if (retain_refusal and active_instance and measured_input_count is None
                        and error.model_name == actual_model and error.required_input > error.available_input
                        and error.source != "inline_images"):
                    proof = PreparationInputRejection(
                        *route, error.required_input, error.available_input,
                        error.limit, error.actual - error.required_input, error.source,
                    )
                    refusal = PreparationInputRejected(proof)
                    refusal.context_window_evidence = error.context_window_evidence
                    raise refusal from error
                raise
            initial_rejection = error
            context_details = ContextPreparationDetails(max_tokens_for_model=error.limit)
        context_payload = context_details.prepared_messages

        tool_result_capture = None
        if result_ids:
            tool_result_capture = NativeToolResultCapture(context_details, result_ids)
            if guarded_attempt is not None:
                guarded_attempt = replace(guarded_attempt, tool_result_capture=tool_result_capture)

        # Pre-populate introspection fields that are known before the LLM call
        context_details.provider = active_provider.get_name()
        context_details.model = actual_model
        context_details.rag_used = enabled_rag
        context_details.max_context_length = (
            context_details.max_tokens_for_model
            or active_provider.get_max_context_length(actual_model)
        )
        if context_details.max_context_length_source is None:
            context_details.max_context_length_source = self._context_window_source(
                active_provider, actual_model, context_details.max_context_length,
            )
        context_details.tool_schema_tokens = tool_schema_tokens
        context_details.prompt_tokens = context_details.final_token_count + tool_schema_tokens

        if "context_truncation_applied" not in context_details.model_fields_set:
            context_details.context_truncation_applied = bool(
                context_details.truncation_actions_taken.get("details")
            )

        # Count RAG documents if present
        if context_details.rag_documents_used:
            context_details.rag_documents_retrieved = len(context_details.rag_documents_used)
        else:
            context_details.rag_documents_retrieved = 0 if enabled_rag else None

        # Calculate available context tokens
        reserves = context_reserves or self.default_context_reserves
        prepared_fields = context_details.model_fields_set
        budget = build_context_budget(
            context_window_tokens=context_details.max_context_length,
            reserved_output_tokens=(
                context_details.reserved_response_tokens if "reserved_response_tokens" in prepared_fields
                else (response_token_reserve if response_token_reserve is not None else reserves.reserved_response_tokens)
            ),
            tool_schema_tokens=tool_schema_tokens,
            safety_margin_tokens=(
                context_details.safety_margin_tokens if "safety_margin_tokens" in prepared_fields
                else reserves.safety_margin_tokens
            ),
        )
        context_details.reserved_response_tokens = budget.reserved_output_tokens
        context_details.safety_margin_tokens = budget.safety_margin_tokens
        context_details.available_context_tokens = budget.prompt_tokens_available
        if bound_recovery or (context_recovery is not None and context_recovery.checks_input_limit):
            required = [m for m in chat_session.messages if m.role == Role.SYSTEM]
            required.extend(m for m in extra_messages or () if m.role in (Role.USER, Role.TOOL))
            if required_staged_tool_result_projections:
                # Verify against the admitted staged projection while the session keeps its original tool results.
                projected_ids = {item.message_id for item in required_staged_tool_result_projections}
                projected = project_tool_result_history(
                    chat_session.messages, (), protected_ids=set(), required_result_ids=required_tool_result_ids,
                    required_projections=required_staged_tool_result_projections,
                )
                expected = {m.id: m for m in projected if m.id in projected_ids}
                required = [expected.get(m.id, m) for m in required]
            query_text = prepend_request_guidance(message, request_guidance)
            verify_recovery_input(context_payload, current_query.id, query_text, required)
            if bound_recovery and context_details.final_token_count > budget.prompt_tokens_available:
                raise ContextRetryRefused("The prepared input exceeds the authorized route's budget")
        return _PreparedChat(
            details=context_details, options=preparation_options, initial_rejection=initial_rejection,
            observations=observations, tool_result_capture=tool_result_capture, guarded_attempt=guarded_attempt,
            pooled=bool(pooled),
        )

    async def _finish_buffered_chat(
        self,
        response_data: dict[str, Any],
        active_provider: BaseProvider,
        actual_model: str,
        chat_session: ChatSession,
        context_details: ContextPreparationDetails,
        *,
        active_instance: str | None,
        destination_revision: str | None,
        retain_tool_requests: bool,
        validate_tool_proposal: ToolProposalValidator | None,
        tools: list[Tool] | None,
        save_session: bool,
        completion_key: str | None,
        session_input_pin: SessionInputPin | None,
        spend_guard: SpendGuard | None,
        guarded_attempt: GuardedAttempt | None,
        openrouter_quote: OpenRouterTextQuote | None,
        pool_member: _GuardedPoolMember | None,
    ) -> str:
        """Publish buffered text, native tool proposals and their saved receipt."""
        received_calls = response_message(response_data).get("tool_calls")
        proposed = received_calls if retain_tool_requests and tools else None
        cutoff = None
        choices = response_data.get("choices")
        if proposed and isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish = choices[0].get("finish_reason")
            if finish in ("length", "content_filter"):
                if not (finish == "length" and len(choices) == 1 and isinstance(proposed, list)
                        and validate_tool_proposal is not None and completion_key and session_input_pin is not None
                        and save_session and spend_guard is None):
                    raise ProviderError(active_provider.get_name(), f"Native tool proposal ended with {finish}",
                                        retryable=False)
                cutoff = ToolProposalRejection("rejected", ToolProposalIssue(ToolProposalIssueCode.OUTPUT_LIMIT, 1))

        full_content = self._extract_full_content(response_data, active_provider)

        # Cache raw response for tool-call inspection by callers
        caller_response = response_data
        if cutoff:
            caller_response = {"choices": [{
                "message": {"role": "assistant", "content": full_content}, "finish_reason": "length",
            }]}
        self._transient_last_raw_response_cache[chat_session.id] = caller_response

        # Post-completion: Update token counts from actual response
        if guarded_attempt or cutoff:
            # The SDK receipt is the settlement authority. When usage is
            # missing keep local introspection estimates, never a remote count.
            usage = (response_data[OPENROUTER_CHARGE_METADATA]["usage"] if openrouter_quote is not None
                     else reported_token_counts(response_data))
            completion_tokens = EstimateCounter().count(full_content)
            if usage is not None:
                context_details.prompt_tokens = usage["prompt_tokens"]
                completion_tokens = usage["completion_tokens"]
            else:
                completion_tokens += estimate_generated_tool_tokens(received_calls)
        else:
            completion_tokens = await self._count_completion_tokens(
                full_content, active_provider, actual_model
            )
            completion_tokens += estimate_generated_tool_tokens(received_calls)
        context_details.completion_tokens = completion_tokens
        context_details.total_tokens = context_details.prompt_tokens + completion_tokens

        # Cache AFTER all fields are populated
        self._transient_last_interaction_info_cache[chat_session.id] = context_details

        # Build assistant message metadata (Issue 3 fix: track provider/model)
        assistant_metadata: dict[str, Any] = {
            **(active_provider.assistant_replay_metadata(response_data) if retain_tool_requests and not cutoff else {}),
            "provider": active_provider.get_name(),
            "model": actual_model,
            "prompt_tokens": context_details.prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": context_details.total_tokens,
        }
        if active_instance:
            assistant_metadata["configured_instance"] = active_instance
        if destination_revision:
            assistant_metadata["destination_revision"] = destination_revision
        reported = response_data.get("model") if isinstance(response_data, dict) else None
        if isinstance(reported, str) and reported.strip():
            assistant_metadata["reported_model"] = reported
        if guarded_attempt or cutoff:
            assistant_metadata["token_usage_source"] = "provider" if usage is not None else "local_estimate"
        if context_details.rag_used:
            assistant_metadata["rag_used"] = True
            if context_details.rag_documents_retrieved:
                assistant_metadata["rag_docs_count"] = context_details.rag_documents_retrieved

        assistant_metadata.pop(PROVIDER_USAGE_METADATA, None)
        observed_usage = observed_provider_usage(
            response_data, adapter_name(active_provider),
            default_currency=getattr(active_provider, "usage_cost_currency", None),
        )
        if observed_usage is not None:
            assistant_metadata[PROVIDER_USAGE_METADATA] = observed_usage
        self._record_chat_interaction(
            chat_session, active_provider.get_name(), actual_model, observed_usage,
            context_details.prompt_tokens, completion_tokens,
        )
        assistant_metadata.pop(TOOL_PROPOSAL_REJECTION, None)
        assistant_metadata.pop(TOOL_PROPOSAL_ISSUE, None)
        assistant = chat_session.add_message(full_content, Role.ASSISTANT, metadata=assistant_metadata)
        rejection = None
        if retain_tool_requests and tools:
            calls = response_tool_calls(caller_response)
            rejection = cutoff or tool_proposal_rejection(proposed, calls, validate_tool_proposal, tools=tools)
            if rejection:
                # Native Anthropic replay can contain the rejected tool_use blocks.
                assistant.metadata.pop("anthropic_content", None)
                assistant.metadata.update(rejection.metadata())
            else:
                assistant.tool_calls = calls
        receipt = _completion_receipt.get()
        if receipt is not None and receipt.session_id != chat_session.id:
            receipt = None
        observed = (
            observed_tool_results(context_details, receipt.requested_buffered_results)
            if receipt is not None and receipt.requested_buffered_results else None
        )
        if save_session:
            if completion_key is not None and session_input_pin is not None and (
                not tools or not response_message(response_data).get("tool_calls") or assistant.tool_calls or rejection
            ):
                seal_completion(
                    chat_session, session_input_pin, completion_key, adapter_name(active_provider),
                    buffered_reason=buffered_finish_reason(caller_response) if openrouter_quote is None else None,
                    tool_results=observed,
                )
            await self._session_manager.save_session(chat_session)
        if receipt is not None:
            receipt.details = context_details
            receipt.tool_results = observed or ()
            receipt.raw = caller_response
            receipt.provider_usage = observed_usage
            receipt.configured_instance = active_instance
            receipt.destination_revision = destination_revision
            receipt.adapter_provider = adapter_name(active_provider)
            receipt.assistant_message_id = assistant.id if save_session else None
            if pool_member:
                receipt.pool = pool_member.pool
                receipt.spend_attempt_id = pool_member.spend_attempt_id
        return full_content


    # =========================================================================
    # Routing helpers
    # =========================================================================

    def _configured_chat_provider(self, target: Target) -> BaseProvider:
        if target.instance is None:
            return self._provider_manager.get_provider(target.provider)
        return self._provider_manager.resolve_target(target, autoprovision=False)

    def preview_guarded_pool(
        self, pool: str, *, guarded_output_tokens: int, stream: bool = False, context_recovery: bool = False,
    ) -> tuple[tuple[Target, SpendQuote], ...]:
        """Resolve and quote every explicit member of a guarded pool locally."""
        specs = self._routing_manager.pools().get(pool)
        if not specs:
            raise SpendError("Unknown guarded chat pool")
        members = []
        seen = set()
        for spec in specs:
            member = Target.parse(spec)
            if not member.model:
                raise SpendError("Guarded pool members require explicit models")
            provider = self._configured_chat_provider(member)
            instance = self._provider_manager.configured_name(provider, member.instance or member.provider)
            if not instance or (instance, member.model) in seen:
                raise SpendError("Guarded pool members require distinct configured instance and model pairs")
            seen.add((instance, member.model))
            if stream:
                self._require_guarded_stream_provider(provider, member.model)
            if context_recovery and (
                not stream or getattr(provider, "supports_guarded_context_recovery", False) is not True
            ):
                raise SpendError("Every pool member must support guarded stream context recovery")
            quote = self._quote_chat_request(provider, member.model, guarded_output_tokens, stream=stream, in_pool=True)
            members.append((
                Target(provider=adapter_name(provider), instance=instance, model=member.model),
                replace(quote, configured_instance=instance),
            ))
        return tuple(members)

    async def _chat_guarded_pool(
        self, pool, message, stream, spend_guard, session_id, system_message, tools, provider_kwargs, *,
        options, expected_destinations, context_recovery=None, input_recovery=None, cooldown_recovery=None,
    ):
        key = options["completion_key"]
        if key is not None:
            validate_completion_key(key)
        request_id = key or uuid.uuid4().hex
        observations = None
        if observer := options["attempt_observer"]:
            observations = ObservationRequest(observer, pool, options["attempt_context"])
        limit = provider_kwargs.get("max_completion_tokens", provider_kwargs.get("max_tokens", spend_guard.output_limit))
        if type(limit) is not int or type(spend_guard.output_limit) is not int:
            raise SpendError("Invalid guarded pool output-token limit")
        members = {
            (target.instance, target.model): _GuardedPoolMember(
                pool, target, quote, pooled_spend_attempt(request_id, pool, target.instance, target.model), observations,
                retain_preparation_refusal=bool(input_recovery and input_recovery.include_preparation),
            )
            for target, quote in self.preview_guarded_pool(
                pool, guarded_output_tokens=min(limit, spend_guard.output_limit), stream=stream,
                context_recovery=context_recovery is not None,
            )
        }
        cooldown_specs = {}
        if cooldown_recovery is not None:
            cooldown_specs = await self._restore_guarded_pool_cooldowns(
                pool, cooldown_recovery.previous, expected_destinations,
            )
        elif expected_destinations is not None:
            current = {
                member.target.spec(): self.preview_chat_destination(member.target.spec()).revision
                for member in members.values()
            }
            if expected_destinations != current:
                raise DestinationChanged()
        if input_recovery is not None:
            for proof in input_recovery.previous:
                selected = members.get((proof.instance, proof.model))
                limit = context_recovery.input_limit(proof.context_window, proof.reserved_tokens)
                if (selected is None or selected.target.provider != proof.provider
                        or (isinstance(proof, LocalInputLimitRejection) and proof.input_limit != limit)):
                    raise ContextRetryRefused("A saved local input refusal differs from its pool or input limit")
        retry_member = None
        if context_recovery is not None and (proof := context_recovery.retry_after):
            retry_member = members.get((proof.instance, proof.model))
            if retry_member is None or retry_member.target.provider != proof.provider:
                raise ContextRetryRefused("The rejected route is outside the guarded pool")
        request = self._build_routing_request(
            message, system_message=system_message, session_id=session_id, tools=tools,
        )
        schedule_cooldowns = self._guarded_pool_schedule_cooldowns(pool, options["request_schedule"])

        async def record_cooldown(target, until):
            # The configured pool target may use an alias. Persist the resolved
            # adapter and instance that passed destination admission.
            await cooldown_recovery.record(cooldown_specs[target.key], until)

        async def select(stack=None):
            async def run(provider, target, params):
                instance = self._provider_manager.configured_name(provider, target.instance or target.provider)
                member = members.get((instance, target.model))
                if member is None or adapter_name(provider) != member.target.provider:
                    raise SpendError("The selected route is outside the guarded pool preview")
                if retry_member is not None and member is not retry_member:
                    raise ContextRetryRefused("The guarded pool retry selected a different member")
                try:
                    reply = await self.chat(
                        message, session_id=session_id, system_message=system_message, tools=tools,
                        target=member.target.spec(), stream=stream, spend_guard=spend_guard,
                        _guarded_pool_member=member,
                        expected_destinations={member.target.spec(): expected_destinations[member.target.spec()]}
                        if expected_destinations is not None else None,
                        **({"context_recovery": context_recovery} if context_recovery is not None else {}),
                        **options, **params,
                    )
                    if stack is None:
                        return reply
                    source = await stack.enter_async_context(aclosing(reply))
                    # Keep the same iterator and slot once any text is exposed.
                    first = await anext(source, None)
                    return first, source
                except (ContextRequestRejected, PreparationInputRejected) as exc:
                    if input_recovery is not None and (proof := local_input_refusal(
                        exc, member.target.provider, instance, target.model,
                    )):
                        try:
                            await input_recovery.record_refusal(proof)
                        except Exception as error:
                            raise SpendError("Could not retain the guarded pool input refusal before fallback") from error
                    raise

            try:
                return await self._routing_manager.execute(
                    request, run, pool=pool, call_params=provider_kwargs, guarded_pool=True,
                    guarded_member_key=retry_member.target.key if retry_member else None,
                    guarded_input_limit_failover=input_recovery is not None,
                    guarded_input_rejections=input_recovery.previous if input_recovery is not None else (),
                    guarded_record_cooldown=record_cooldown if cooldown_recovery is not None else None,
                    guarded_schedule_cooldowns=schedule_cooldowns,
                )
            except NoTargetAvailableError as exc:
                if retry_member is None:
                    raise
                raise ContextRetryRefused("The rejected guarded pool member is unavailable") from exc

        async def consume():
            async with AsyncExitStack() as stack:
                (first, source) = (await select(stack)).value
                if first is not None:
                    yield first
                async for part in source:
                    yield part

        if stream:
            return consume()
        return (await select()).value

    def _guarded_pool_schedule_cooldowns(self, pool: str, schedule: RequestSchedule | None):
        read_cooldowns = getattr(schedule, "pool_cooldowns", None)
        if not callable(read_cooldowns):
            return None
        instances = {}
        for spec in self._routing_manager.pools()[pool]:
            target = Target.parse(spec)
            resolved = self.preview_chat_target(replace(target, params={}).spec())
            instances[target.key] = resolved.instance
        instance_names = tuple(dict.fromkeys(instances.values()))

        async def read():
            try:
                deadlines = await read_cooldowns(instance_names)
                if not isinstance(deadlines, Mapping) or any(
                    instance not in instance_names or type(deadline) not in (int, float)
                    or not isfinite(deadline) or deadline < 0
                    for instance, deadline in deadlines.items()
                ):
                    raise ValueError("Invalid caller schedule cooldowns")
            except Exception as exc:
                raise RequestScheduleError("Could not read provider cooldowns from the request schedule") from exc
            return {key: deadlines[instance] for key, instance in instances.items() if instance in deadlines}

        return read

    async def _restore_guarded_pool_cooldowns(self, pool, previous, expected_destinations):
        cooldown_routes = {}
        destinations = {}
        for spec in self._routing_manager.pools().get(pool, ()):
            target = Target.parse(spec)
            destination = self.preview_chat_destination(replace(target, params={}).spec())
            resolved = Target(destination.provider, destination.model, instance=destination.instance).spec()
            cooldown_routes[resolved] = target.key
            destinations[resolved] = destination.revision
        if not destinations or None in destinations.values() or expected_destinations != destinations:
            raise DestinationChanged()
        previous = dict(previous)
        if not previous.keys() <= cooldown_routes.keys() or any(
            type(deadline) is not int or not 0 < deadline <= _MAX_COOLDOWN_EPOCH_MS for deadline in previous.values()
        ):
            raise SpendError("A saved cooldown differs from its guarded pool")
        now = datetime.now(UTC)
        for spec, deadline in previous.items():
            await self._routing_manager.state.restore_cooldown(
                cooldown_routes[spec], datetime.fromtimestamp(deadline / 1000, UTC), now=now,
            )
        return {key: spec for spec, key in cooldown_routes.items()}

    def preview_chat_target(
        self, target: str, *, guarded_output_tokens: int | None = None, guarded_stream: bool = False,
    ) -> Target:
        """Resolve a configured, exact text route locally. An optional cap validates its tariff.

        The returned provider is the native adapter identity in ChatUsage.adapter_provider. The instance
        pins dispatch to the selected configuration. Guarded stream preview also checks the
        transport and requires an output cap. This makes no network or ledger calls.
        """
        requested = Target.parse(target)
        if not requested.model or requested.params:
            raise ValueError("An exact chat target requires a model and no routing parameters")
        instance = requested.instance or requested.provider
        provider = self._configured_chat_provider(requested)
        if guarded_stream:
            if guarded_output_tokens is None:
                raise SpendError("Guarded stream preview requires an output cap")
            self._require_guarded_stream_provider(provider, requested.model)
        if guarded_output_tokens is not None:
            self._quote_chat_request(provider, requested.model, guarded_output_tokens, stream=guarded_stream)
        return Target(provider=adapter_name(provider), model=requested.model,
                      instance=self._provider_manager.configured_name(provider, instance))

    def preview_chat_destination(self, target: str) -> ChatDestination:
        """Resolve the configured native chat destination without transport or ledger use."""
        selected = self.preview_chat_target(target)
        provider = self._provider_manager.resolve_target(selected, autoprovision=False)
        revision = provider.chat_destination_for_model(selected.model)
        return ChatDestination(
            provider=selected.provider, instance=selected.instance, model=selected.model,
            status="resolved" if revision is not None else "unsupported", revision=revision,
        )

    @staticmethod
    def _require_stored_openai_route(enabled, provider, instance, model):
        if enabled:
            from .providers.openai_provider import OpenAIProvider

            if type(provider) is not OpenAIProvider or not instance or not provider.chat_destination_for_model(model):
                raise ConfigError("Stored response recovery requires a configured official OpenAI Responses route")

    def preview_stored_response_destination(
        self, provider_name: str | None = None, *, target: str | None = None, model_name: str | None = None,
    ) -> ChatDestination | None:
        """Assess a direct background Responses route without contacting a provider."""
        from .providers.openai_provider import OpenAIProvider

        if target is not None:
            provider = self._pinned_chat_provider(target, provider_name, model_name)
            selected = Target.parse(target)
            instance, model = selected.instance, selected.model
        else:
            if self._uses_default_routing(self._routing_manager.settings):
                return None
            provider = self._provider_manager.get_provider(provider_name)
            instance = self._provider_manager.configured_name(provider, provider_name)
            model = model_name or provider.default_model
        if type(provider) is not OpenAIProvider or not instance or not model:
            return None
        try:
            revision, _ = provider._stored_response_binding(model)
        except ConfigError:
            return None
        return ChatDestination("openai", instance, model, "resolved", revision)

    def preview_buffered_retry_destination(
        self, provider_name: str | None = None, *, target: str | None = None, model_name: str | None = None,
    ) -> ChatDestination | None:
        """Find a configured direct buffered route that can certify an unsent request."""
        if target is not None:
            provider = self._pinned_chat_provider(target, provider_name, model_name)
            if provider is None:
                return None
            selected = Target.parse(target)
            instance, model = selected.instance, selected.model
        else:
            if self._uses_default_routing(self._routing_manager.settings):
                return None
            provider = self._provider_manager.get_provider(provider_name)
            instance = self._provider_manager.configured_name(provider, provider_name)
            model = model_name or provider.default_model
        if instance and model and (revision := provider.buffered_chat_destination_for_model(model)):
            return ChatDestination(adapter_name(provider), instance, model, "resolved", revision)
        return None

    def preview_context_retry_target(self, target: str, *, guarded: bool = False) -> Target:
        """Resolve an already configured target that supports native context recovery."""
        selected = self.preview_chat_target(target)
        provider = self._provider_manager.resolve_target(selected, autoprovision=False)
        if (
            not selected.instance or not supports_recovery_dispatch(provider, selected.model)
            or (guarded and getattr(provider, "supports_guarded_context_recovery", False) is not True)
        ):
            raise ConfigError("The configured route does not support native context recovery")
        return selected

    def _quote_chat_request(
        self, provider: BaseProvider, model: str, limit: int, *, stream: bool = False, in_pool: bool = False,
    ) -> SpendQuote:
        name = provider.get_name()
        if getattr(provider, "requires_explicit_managed_quote", False) is True:
            raise SpendError(f"Provider {name} lacks guarded transport without an explicit managed OpenRouter quote")
        if "guarded_attempt" not in inspect.signature(provider.chat_completion).parameters:
            raise SpendError(f"Provider {name} lacks guarded transport")
        if not stream and getattr(provider, "supports_guarded_buffered_chat", True) is not True:
            direct = getattr(provider, "supports_guarded_buffered_chat_for_model", None)
            if in_pool or not callable(direct) or direct(model) is not True:
                raise SpendError(f"Provider {name} lacks guarded transport")
        card = self.get_chat_tariff_card(provider, model)
        return SpendQuote.from_card(card.provider if card else name, model, card, limit)

    def _build_routing_request(
        self,
        message: str,
        *,
        system_message: str | None = None,
        session_id: str | None = None,
        tools: list[Tool] | None = None,
        hints: dict[str, Any] | None = None,
    ) -> RoutingRequest:
        """Build the read-only view classifiers and transforms get.

        A copy rather than the live session, so a classifier cannot mutate the
        request it is being asked about. Tools are passed as names only: a
        classifier wanting to know "is this an agent turn?" needs the names,
        not the schemas, and sending schemas to a classifier API would be
        expensive for no gain.
        """
        return RoutingRequest(
            prompt=message,
            system=system_message,
            session_id=session_id,
            tools=tuple(getattr(tool, "name", str(tool)) for tool in (tools or ())),
            hints={key: value for key, value in (hints or {}).items() if value is not None},
        )

    @staticmethod
    def _can_seal_native_stream(provider: BaseProvider, model: str | None = None) -> bool:
        capability = getattr(provider, "supports_recorded_stream", None)
        if callable(capability):
            return capability(model) is True
        return (
            getattr(provider, "supports_stream_completion_receipts", False) is True
            and getattr(provider, "responses_api", None) != "always"
        )

    @classmethod
    def _require_guarded_stream_provider(cls, provider: BaseProvider, model: str) -> None:
        by_model = getattr(provider, "supports_guarded_stream_for_model", None)
        supported = getattr(provider, "supports_guarded_chat_stream", False) is True or (
            callable(by_model) and by_model(model) is True
        )
        if not supported or not cls._can_seal_native_stream(provider, model):
            raise SpendError("Guarded streams require a native Chat Completions or Responses adapter")

    @staticmethod
    def _uses_default_routing(settings: RoutingSettings) -> bool:
        return bool(settings.enabled and (settings.default_pool or settings.default_lane or settings.classifier_chain))

    def _pinned_chat_provider(
        self, target: str | None, provider_name: str | None, model_name: str | None,
    ) -> BaseProvider | None:
        if target is None:
            return None
        try:
            pinned = Target.parse(target)
        except (AttributeError, TypeError, ValueError):
            return None
        if (
            not pinned.instance or not pinned.model or pinned.params
            or (provider_name and provider_name != pinned.instance)
            or (model_name and model_name != pinned.model)
            or pinned.instance not in self._provider_manager.get_available_providers()
        ):
            return None
        provider = self._provider_manager.get_provider(pinned.instance)
        return provider if pinned.provider in (pinned.instance, adapter_name(provider)) else None

    def can_record_tool_stream(
        self, provider_name: str | None = None, *, target: str | None = None, model_name: str | None = None,
    ) -> bool:
        """Check direct stream receipts without planning, dispatching or provisioning a target."""
        if target is not None:
            provider = self._pinned_chat_provider(target, provider_name, model_name)
            return provider is not None and self._can_seal_native_stream(provider, Target.parse(target).model)
        return (
            not self._uses_default_routing(self._routing_manager.settings)
            and self._can_seal_native_stream(self._provider_manager.get_provider(provider_name), model_name)
        )

    @classmethod
    def _can_observe_scheduled_stream_results(cls, provider: BaseProvider, model: str) -> bool:
        destination = getattr(provider, "chat_destination_for_model", None)
        return (
            cls._can_seal_native_stream(provider, model)
            and getattr(provider, "supports_chat_http_observation", False) is True
            and callable(destination) and bool(destination(model))
        )

    def can_observe_scheduled_stream_results(self, target: str) -> bool:
        """Check for terminal receipts and a pinned native request boundary."""
        provider = self._pinned_chat_provider(target, None, None)
        return provider is not None and self._can_observe_scheduled_stream_results(provider, Target.parse(target).model)

    @classmethod
    def _can_recover_guarded_tool_cutoff(cls, provider: BaseProvider, model: str, *, destination_bound: bool) -> bool:
        native_responses = getattr(provider, "supports_guarded_stream_for_model", None)
        return (callable(native_responses) and native_responses(model) is True) or (
            destination_bound
            and getattr(provider, "supports_guarded_tool_cutoff_receipts", False) is True
            and cls._can_observe_scheduled_stream_results(provider, model)
        )

    def can_recover_guarded_tool_cutoff(self, target: str) -> bool:
        """Check a pinned route offline before opting in with its expected destination revision."""
        provider = self._pinned_chat_provider(target, None, None)
        return provider is not None and self._can_recover_guarded_tool_cutoff(
            provider, Target.parse(target).model, destination_bound=True,
        )

    def can_record_context_stream(
        self, provider_name: str | None = None, *, target: str | None = None, model_name: str | None = None,
    ) -> bool:
        """Check whether a configured text route can seal and recover saved streams."""
        try:
            if target is None:
                if self._uses_default_routing(self._routing_manager.settings):
                    return False
                provider = self._provider_manager.get_provider(provider_name)
            else:
                selected = self.preview_chat_target(replace(Target.parse(target), params={}).spec())
                if (provider_name and provider_name != selected.instance) or (model_name and model_name != selected.model):
                    return False
                provider = self._provider_manager.resolve_target(selected, autoprovision=False)
                model_name = selected.model
        except (ConfigError, ValueError):
            return False
        return (
            supports_recovery_dispatch(provider, model_name, stream=True)
            and self._can_seal_native_stream(provider, model_name)
        )

    async def _resolve_routing(
        self,
        message: str,
        *,
        system_message: str | None,
        session_id: str | None,
        tools: list[Tool] | None,
        target: str | None,
        pool: str | None,
        lane: str | None,
        profile: str | None,
        complexity: str | None,
        effort: str | None,
        routing: dict[str, Any] | None,
        provider_kwargs: dict[str, Any],
    ) -> tuple[RoutingSettings, RoutingPlan | None, dict[str, Any]]:
        """Decide whether routing applies to this call, and if so, where to.

        Returns ``(settings, plan, params)``. ``plan`` is ``None`` when routing
        has nothing to contribute, which is the common case for an
        unconfigured install and keeps the old resolution path exactly as it
        was.
        """
        settings = self._routing_manager.settings
        if routing:
            settings = settings.override(**routing)

        asked = any(
            value is not None for value in (target, pool, lane, profile, complexity, effort)
        )
        configured = self._uses_default_routing(settings)
        if not asked and not configured:
            return settings, None, {}

        request = self._build_routing_request(
            message,
            system_message=system_message,
            session_id=session_id,
            tools=tools,
            hints={
                "target": target,
                "lane": lane,
                "complexity": complexity,
                "effort": effort,
            },
        )
        plan = await self._routing_manager.plan(
            request, settings=settings, target=target, pool=pool, lane=lane, profile=profile
        )
        params = dict(plan.chosen.params) if plan.chosen is not None else {}
        if effort and "effort" not in params:
            params["effort"] = effort
        return settings, plan, params

    def _filter_provider_kwargs(
        self,
        provider: BaseProvider,
        model: str,
        provider_kwargs: dict[str, Any],
        *,
        settings: RoutingSettings | None = None,
        from_pool: bool = False,
    ) -> dict[str, Any]:
        """Drop or reject parameters the target does not support.

        Historically an unsupported parameter raised, and for a single
        configured provider that is the right answer: the caller named
        something that does not exist and should hear about it.

        Pools change that, but only pools. A pool whose members have different
        parameter surfaces is the *normal* case -- `effort` means something on
        one model and nothing on another -- so raising would make such pools
        unusable, and every caller would have to know which member served the
        request before choosing arguments.

        So the rule is narrow: drop with a warning only when a **pool** chose
        the target, and raise everywhere else. A caller who names one provider
        and one bogus parameter has made a mistake and should hear about it,
        exactly as before routing existed.
        `routing.on_unsupported_param = "error"` makes the pool case strict too.
        """
        if not provider_kwargs:
            return provider_kwargs
        supported = provider.get_supported_parameters(model)
        unsupported = [key for key in provider_kwargs if key not in supported]
        if not unsupported:
            return provider_kwargs

        strict = (
            not from_pool or settings is None or settings.on_unsupported_param != "drop"
        )
        if strict:
            raise ValueError(
                f"Unsupported parameter '{unsupported[0]}' for provider "
                f"'{provider.get_name()}'. Supported parameters are: {list(supported.keys())}"
            )
        logger.warning(
            "Dropping parameter(s) %s: pool member '%s' (model '%s') does not support them. "
            "Set routing.on_unsupported_param = \"error\" to make this raise instead.",
            ", ".join(unsupported),
            provider.get_name(),
            model,
        )
        return {key: value for key, value in provider_kwargs.items() if key in supported}

    async def _call_with_failover(
        self,
        *,
        plan: RoutingPlan,
        settings: RoutingSettings,
        provider: BaseProvider,
        model: str,
        context_payload: Any,
        context_details: Any,
        chat_session: Any,
        tools: list[Tool] | None,
        tool_choice: str | None,
        native_search: bool,
        native_search_call_kwargs: dict[str, Any],
        provider_kwargs: dict[str, Any],
        request_schedule: RequestSchedule | None = None,
        observations: ObservationRequest | None = None,
        initial_rejection: RequiredContextOverflow | None = None,
        context_recovery: ContextRecovery | None = None,
        **context_kwargs: Any,
    ) -> tuple[Any, BaseProvider, str, str | None]:
        """Call the chosen target, moving to a peer where that makes sense.

        The context payload is re-prepared whenever the target changes, which
        is the whole reason this cannot simply wrap ``chat_completion``:
        models have different context windows and different tokenizers, so a
        payload budgeted for a 128k model is not valid for the 32k peer it
        fails over to. Re-preparing is a real cost, and it is paid only on the
        failover path.

        ``context_details`` is updated in place so the introspection a caller
        reads afterwards describes the target that actually answered, not the
        one that was tried first.
        """
        request = self._build_routing_request(
            (getattr(chat_session, "id", None) and "") or "",
            session_id=getattr(chat_session, "id", None),
        )
        runner_state: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "payload": context_payload,
            "kwargs": dict(provider_kwargs),
        }
        adapter_attempts = 0

        async def runner(
            attempt_provider: BaseProvider, attempt_target: Target, params: dict[str, Any]
        ) -> Any:
            nonlocal adapter_attempts
            attempt_model = attempt_target.model or attempt_provider.default_model
            instance = self._provider_manager.configured_name(
                attempt_provider, attempt_target.instance or attempt_target.provider
            )
            same = (
                attempt_provider is runner_state["provider"]
                and attempt_model == runner_state["model"]
            )
            if same:
                if initial_rejection is not None and runner_state["payload"] is context_payload:
                    # The initial context was never admitted to the adapter.
                    if observations is not None:
                        observations.reject_required_context(adapter_name(attempt_provider), instance, attempt_model,
                                                             streaming=False, error=initial_rejection)
                    raise initial_rejection
                payload = runner_state["payload"]
                call_kwargs = runner_state["kwargs"]
                details = runner_state.get("details", context_details)
            else:
                # A different model means a different budget and tokenizer.
                try:
                    attempt_context_kwargs = context_kwargs
                    if any(context_kwargs.get(field) for field in (
                        "required_tool_result_ids", "history_handoff", "active_history_handoff",
                        "tool_result_projections", "required_staged_tool_result_projections", "request_guidance",
                    )):
                        attempt_context_kwargs = {
                            **context_kwargs, "tool_schema_tokens": estimate_tool_schema_tokens(tools, model=attempt_model),
                        }
                    details = await self._memory_manager.prepare_context(
                        session=chat_session,
                        provider_name=instance or attempt_provider.get_name(),
                        model_name=attempt_model,
                        **attempt_context_kwargs,
                    )
                except RequiredContextOverflow as error:
                    if observations is not None:
                        observations.reject_required_context(adapter_name(attempt_provider), instance, attempt_model,
                                                             streaming=False, error=error)
                    raise
                payload = details.prepared_messages
                call_kwargs = self._filter_provider_kwargs(
                    attempt_provider,
                    attempt_model,
                    dict(params),
                    settings=settings,
                    from_pool=True,
                )
                runner_state.update(
                    provider=attempt_provider, model=attempt_model, payload=payload,
                    kwargs=call_kwargs, details=details,
                )

            search_kwargs: dict[str, Any] = {}
            if native_search and attempt_provider.supports_native_search(attempt_model):
                search_kwargs["native_search"] = True

            runner_state["instance"] = instance
            adapter_attempts += 1
            return await call_provider(
                attempt_provider, schedule=request_schedule, instance=instance,
                observations=observations, observed_context=details,
                **({"context_recovery": context_recovery} if context_recovery is not None else {}),
                context=payload,
                model=attempt_model,
                stream=False,
                tools=tools,
                tool_choice=tool_choice,
                **search_kwargs,
                **call_kwargs,
            )

        try:
            result = await self._routing_manager.execute(
                request,
                runner,
                settings=settings,
                pool=plan.pool,
                lane=plan.lane,
                call_params=provider_kwargs,
            )
        except (RequiredContextOverflow, ContextRequestRejected, NoTargetAvailableError) as exc:
            overflow = exc.last_error if isinstance(exc, NoTargetAvailableError) else exc
            if isinstance(overflow, ContextRequestRejected):
                if adapter_attempts == 1:
                    if overflow is exc:
                        raise
                    raise overflow from exc
                if overflow is exc:
                    raise ContextLengthError(overflow.model_name, overflow.limit, overflow.actual) from exc
                raise
            if not isinstance(overflow, RequiredContextOverflow):
                raise
            overflow.request_not_sent = not adapter_attempts
            if exc is overflow:
                raise
            raise overflow from exc

        final_provider = runner_state["provider"]
        final_model = runner_state["model"]
        if result.failed_over:
            served = result.target.spec()
            logger.info("routing: %s served this request after %d attempt(s)", served, len(result.attempts))
        if result.failed_over or runner_state.get("details") is not None:
            details = runner_state.get("details")
            if details is not None:
                # Keep the caller's introspection honest about who answered.
                # `prompt_tokens` is deliberately excluded and recomputed
                # below: chat() derives it *after* prepare_context() returns,
                # so a straight copy of the fresh details overwrites it with
                # the unset value and the caller sees prompt_tokens = 0.
                context_details.__dict__.update(
                    {
                        key: value
                        for key, value in details.__dict__.items()
                        if key not in ("provider", "model", "prompt_tokens")
                    }
                )
                context_details.prompt_tokens = (
                    getattr(details, "final_token_count", 0) or 0
                ) + (
                    details.tool_schema_tokens if "tool_schema_tokens" in details.model_fields_set
                    else context_kwargs.get("tool_schema_tokens", 0)
                )
            context_details.provider = final_provider.get_name()
            context_details.model = final_model
            context_details.max_context_length = (
                getattr(details, "max_tokens_for_model", None)
                or final_provider.get_max_context_length(final_model)
            )
            if context_details.max_context_length_source is None:
                context_details.max_context_length_source = self._context_window_source(
                    final_provider, final_model, context_details.max_context_length,
                )
        return result.value, final_provider, final_model, runner_state["instance"]

    async def _routing_ask(self, prompt: str, *, target: str | None = None) -> str:
        """Single-shot completion for the ``llm`` classifier and verifier.

        Deliberately minimal and session-free: a classifier call must not
        appear in the conversation it is classifying, must not be saved, and
        must not itself be routed -- a classifier that went back through
        routing could classify itself forever.
        """
        provider = self._provider_manager.resolve_target(
            target or Target(provider=self._provider_manager._default_provider_name),
            autoprovision=self._routing_manager.settings.autoprovision,
        )
        model = (Target.parse(target).model if target else None) or provider.default_model
        response = await provider.chat_completion(
            context=[{"role": "user", "content": prompt}], model=model, stream=False
        )
        return self._extract_full_content(response, provider) or ""

    async def chat_with_usage(
        self,
        message: str,
        *,
        session_id: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        stream: bool = False,
        save_session: bool = True,
        enable_rag: bool = False,
        rag_retrieval_k: int | None = None,
        rag_collection_name: str | None = None,
        rag_metadata_filter: dict[str, Any] | None = None,
        active_context_item_ids: list[str] | None = None,
        explicitly_staged_items: list[Message | ContextItem] | None = None,
        prompt_template_values: dict[str, str] | None = None,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        extra_messages: list[Message] | None = None,
        native_search: bool = False,
        target: str | None = None,
        pool: str | None = None,
        lane: str | None = None,
        profile: str | None = None,
        complexity: str | None = None,
        effort: str | None = None,
        routing: dict[str, Any] | None = None,
        spend_guard: SpendGuard | None = None,
        require_guarded_context: bool = False,
        openrouter_quote: OpenRouterTextQuote | None = None,
        request_schedule: RequestSchedule | None = None,
        attempt_observer: AttemptObserver | None = None,
        attempt_context: AttemptContextPolicy | None = None,
        retain_tool_requests: bool = False,
        validate_tool_proposal: ToolProposalValidator | None = None,
        required_tool_result_ids: tuple[str, ...] = (),
        require_inline_images: bool = False,
        history_handoff: HistoryHandoff | None = None,
        active_history_handoff: HistoryHandoff | None = None,
        tool_result_projections: tuple[ToolResultProjection, ...] = (),
        required_staged_tool_result_projections: tuple[ToolResultProjection, ...] = (),
        request_guidance: str | None = None,
        response_token_reserve: int | None = None,
        context_reserves: ContextReserves | None = None,
        rendered_context_window: RenderedChatWindow | None = None,
        context_recovery: ContextRecovery | None = None,
        session_input_pin: SessionInputPin | None = None,
        completion_key: str | None = None,
        observe_tool_results: tuple[str, ...] = (),
        expected_destinations: Mapping[str, str] | None = None,
        http_read_timeout: int | None = None,
        record_openai_text_response: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        **provider_kwargs,
    ) -> tuple[str, ChatUsage]:
        """Send a message and return both the response text and its usage.

        This is the **usage-returning** companion to :meth:`chat` (Part 3
        §3.2.2, "Option A"). It runs
        the *exact* same code path as :meth:`chat` (provider resolution,
        context preparation, the provider call, and ``llmcore``'s own
        prompt/completion token counting), then returns the per-call token
        usage that ``chat()`` already computes and caches — without
        requiring ``save_session=True``.

        It is the surface that lets a *caller* (e.g. Convergence's metering
        bridge) meter token consumption per call. Callers that do not need
        usage keep using :meth:`chat`, whose ``-> str`` contract is
        unchanged.

        Implementation:
            The method delegates to :meth:`chat` under a known
            ``session_id`` so the resulting
            :class:`~llmcore.models.ContextPreparationDetails` can be read
            back deterministically via
            :meth:`get_last_interaction_context_info` — the same per-session
            introspection cache used by :meth:`get_last_raw_response`.
            Because the key is *call-local* (a fresh ephemeral id when the
            caller passes none), it is concurrency-safe: concurrent calls
            never read each other's usage. When the caller supplies no
            ``session_id`` an ephemeral one is synthesised and its transient
            caches are dropped afterwards, leaving no residue.

        Args:
            message: The user's input message or fully-constructed prompt.
            session_id: Optional session ID for conversation continuity. If
                ``None``, an ephemeral throwaway session is used for this
                call only (matching :meth:`chat`'s transient behaviour) and
                its transient caches are cleaned up on return.
            system_message: Optional system message to define LLM behaviour.
            provider_name: Optional provider override. If ``None``, the
                configured default provider is used.
            model_name: Optional model override. If ``None``, the provider's
                default model is used.
            save_session: If ``True`` and a real ``session_id`` is provided,
                persists the turn (as in :meth:`chat`). Defaults to ``True``
                to mirror :meth:`chat`; metering callers typically pass
                ``False``.
            enable_rag: If ``True``, performs internal RAG retrieval. Set
                ``False`` when using an external RAG engine.
            rag_retrieval_k: Number of documents to retrieve (internal RAG).
            rag_collection_name: Vector store collection (internal RAG).
            rag_metadata_filter: Optional metadata filter (internal RAG).
            active_context_item_ids: Workspace context item IDs to include.
            explicitly_staged_items: High-priority context items/messages.
            prompt_template_values: Custom RAG prompt template values.
            tools: Optional tools available to the LLM for function calling.
            tool_choice: Optional tool choice strategy.
            attempt_observer: Optional provider attempt metadata sink, as in :meth:`chat`.
            attempt_context: Optional equality policy for adapter input manifests.
            required_tool_result_ids: Pass a mandatory native exchange to
                :meth:`chat`. A resolved route that cannot fit it is refused
                before adapter entry.
            require_inline_images: Require current extra user images on a direct vision route.
            history_handoff: Pass a verified preparation-only history replacement
                to :meth:`chat`.
            active_history_handoff: Pass a verified replacement for settled active-turn history to :meth:`chat`.
            tool_result_projections: Pass verified native result text replacements to :meth:`chat`.
            required_staged_tool_result_projections: Pass verified mandatory staged result replacements to :meth:`chat`.
            request_guidance: Pass required guidance for the current query to :meth:`chat`.
            require_guarded_context: Require the complete guarded query and system input before dispatch.
            response_token_reserve: Reserve this many tokens for generation during
                context preparation. Forwarded to :meth:`chat` without changing provider options.
            context_reserves: Forward pinned context defaults to :meth:`chat`.
            rendered_context_window: Forward a bound serving window to :meth:`chat`.
            context_recovery: Forward native input rejection and retry policy to :meth:`chat`.
            session_input_pin: Require the saved session to match before routing.
            completion_key: With a pin, record this buffered response for local recovery.
            observe_tool_results: Text tool-result message IDs to fingerprint. Buffered chat
                checks its completing adapter context. Pinned buffered calls save those observations;
                pinned guarded streams verify and save observations from the native request body.
            retain_tool_requests: Persist a recognized nonstreaming function request with the
                actual assistant message. On feedback, supply one tool result per call, optionally
                preceded by an echo of the saved request. Defaults to additive history.

            extra_messages: Optional fully-formed Message objects appended
                before this turn's user message (tool-calling feedback turns;
                see :meth:`chat`).
            native_search: Forwarded verbatim to :meth:`chat`; requests
                provider-native web-search/grounding when supported and is a
                silent no-op otherwise. Defaults to ``False``.
            target: Exact route specification, including an optional configured instance.
            pool: Named routing pool.
            lane: Named routing lane.
            profile: Routing profile and its parameter defaults.
            complexity: Routing hint for the request's complexity.
            effort: Requested reasoning effort.
            routing: Per-call routing settings overrides.
            spend_guard: The admission and settlement contract used by :meth:`chat`.
            expected_destinations: Require the specified native SDK destinations, as in :meth:`chat`.
            http_read_timeout: Per-request HTTP read timeout for one direct attempt, as in :meth:`chat`.
            stream: Drain a verified native text stream into one result. Use an exact
                target or explicit pool and a spending guard, or opt into ephemeral
                OpenAI text recovery. The method returns after terminal usage is verified.
            record_openai_text_response: Opt a fresh unguarded, tool-free OpenAI stream into upstream
                background storage. Supply a target, expected destination, stream=True and save_session=False.
                The callback retains only the private operation identity and its cursor. It enables recovery
                through recover_openai_text_response without a saved llmcore session.
            **provider_kwargs: Additional provider-specific parameters
                (e.g. ``temperature``).

        Returns:
            A ``(text, usage)`` tuple where ``text`` is the complete
            response string and ``usage`` is a :class:`ChatUsage`. When the
            per-call details cannot be read, ``usage`` is an all-``None``
            :class:`ChatUsage` so downstream metering degrades to a no-op.

        Raises:
            ValueError: If streaming lacks a guard or an ephemeral OpenAI recovery binding,
                stream observations lack a saved completion binding, or a provider argument is unsupported.
            SpendUnconfirmed: If a guarded stream cannot confirm usage or route.
            ProviderError, ContextLengthError, SessionStorageError: As
                raised by :meth:`chat`; these are *not* swallowed — only
                missing usage degrades, not call failures.

        Examples:
            >>> text, usage = await llm.chat_with_usage(
            ...     message="Summarise this.",
            ...     provider_name="openai",
            ...     save_session=False,
            ... )
            >>> usage.tokens_in, usage.tokens_out  # doctest: +SKIP
            (1200, 400)
        """
        requested_results = tool_result_ids(observe_tool_results)
        admit_stored_openai_text(
            record_openai_text_response, target=target, stream=stream, save_session=save_session,
            session_id=session_id, expected_destinations=expected_destinations,
            incompatible=(spend_guard, pool, lane, profile, complexity, routing, context_recovery, http_read_timeout,
                          completion_key, session_input_pin, openrouter_quote, extra_messages, history_handoff,
                          active_history_handoff, active_context_item_ids, explicitly_staged_items,
                          enable_rag or native_search or None),
            has_tools=bool(tools or tool_choice or requested_results),
        )
        if stream and spend_guard is None and record_openai_text_response is None:
            raise ValueError(
                "chat_with_usage() does not support streaming without a spend guard; use "
                "chat(stream=True) and get_session_usage_stats() instead."
            )

        ephemeral = session_id is None
        effective_session_id = session_id or f"_usage_{uuid.uuid4().hex}"
        receipt = _CompletionReceipt(
            effective_session_id, requested_buffered_results=requested_results if not stream else frozenset(),
            record_openai_text_response=record_openai_text_response,
        )
        receipt_token = _completion_receipt.set(receipt)
        try:
            result = await self.chat(
                message,
                session_id=effective_session_id,
                system_message=system_message,
                provider_name=provider_name,
                model_name=model_name,
                stream=stream,
                save_session=save_session,
                enable_rag=enable_rag,
                rag_retrieval_k=rag_retrieval_k,
                rag_collection_name=rag_collection_name,
                rag_metadata_filter=rag_metadata_filter,
                active_context_item_ids=active_context_item_ids,
                explicitly_staged_items=explicitly_staged_items,
                prompt_template_values=prompt_template_values,
                tools=tools,
                tool_choice=tool_choice,
                extra_messages=extra_messages,
                native_search=native_search,
                **({"target": target} if target is not None else {}),
                **({"pool": pool} if pool is not None else {}),
                **({"lane": lane} if lane is not None else {}),
                **({"profile": profile} if profile is not None else {}),
                **({"complexity": complexity} if complexity is not None else {}),
                **({"effort": effort} if effort is not None else {}),
                **({"routing": routing} if routing is not None else {}),
                **({"spend_guard": spend_guard} if spend_guard is not None else {}),
                **({"require_guarded_context": require_guarded_context} if require_guarded_context is not False else {}),
                **({"openrouter_quote": openrouter_quote} if openrouter_quote is not None else {}),
                **({"expected_destinations": expected_destinations} if expected_destinations is not None else {}),
                **({"http_read_timeout": http_read_timeout} if http_read_timeout is not None else {}),
                **({"request_schedule": request_schedule} if request_schedule is not None else {}),
                **({"attempt_observer": attempt_observer} if attempt_observer is not None else {}),
                **({"attempt_context": attempt_context} if attempt_context is not None else {}),
                **({"required_tool_result_ids": required_tool_result_ids} if required_tool_result_ids else {}),
                **({"require_inline_images": True} if require_inline_images else {}),
                **({"history_handoff": history_handoff} if history_handoff is not None else {}),
                **({"active_history_handoff": active_history_handoff} if active_history_handoff is not None else {}),
                **({"tool_result_projections": tool_result_projections} if tool_result_projections else {}),
                **({"required_staged_tool_result_projections": required_staged_tool_result_projections}
                   if required_staged_tool_result_projections else {}),
                **({"request_guidance": request_guidance} if request_guidance is not None else {}),
                **({"response_token_reserve": response_token_reserve} if response_token_reserve is not None else {}),
                **({"context_reserves": context_reserves} if context_reserves is not None else {}),
                **({"rendered_context_window": rendered_context_window} if rendered_context_window is not None else {}),
                **({"context_recovery": context_recovery} if context_recovery is not None else {}),
                **({"session_input_pin": session_input_pin} if session_input_pin is not None else {}),
                **({"completion_key": completion_key} if completion_key is not None else {}),
                **({"observe_tool_results": observe_tool_results} if stream and requested_results else {}),
                **({"retain_tool_requests": True} if retain_tool_requests else {}),
                **({"validate_tool_proposal": validate_tool_proposal} if validate_tool_proposal is not None else {}),
                **provider_kwargs,
            )
            if stream:
                if not hasattr(result, "aclose") or not hasattr(result, "__aiter__"):
                    raise SpendUnconfirmed("Guarded model request returned no closeable stream")
                async with aclosing(result):
                    text = "".join([part async for part in result])
            else:
                text = result if isinstance(result, str) else str(result)
            details, raw = receipt.details, receipt.raw
            if details is None and target is None and spend_guard is None:
                # Compatibility for chat overrides that only implement the original
                # introspection hook. A pinned or billed route needs call-local evidence.
                details = self.get_last_interaction_context_info(effective_session_id)
            reported = raw.get("model") if isinstance(raw, dict) else None
            reported = reported if isinstance(reported, str) and reported.strip() else None
            if spend_guard is not None:
                # Context sizing tolerates local estimates. A metered caller
                # needs to distinguish those from an authoritative wire receipt.
                managed = raw[OPENROUTER_CHARGE_METADATA] if openrouter_quote is not None else None
                counts = managed["usage"] if managed is not None else reported_token_counts(raw or {})
                if stream and (counts is None or details is None or not receipt.configured_instance):
                    raise SpendUnconfirmed("Guarded stream returned no call-local usage and route receipt")
                usage = ChatUsage(
                    provider=details.provider if details else None,
                    model=details.model if details else None,
                    reported_model=reported,
                    configured_instance=receipt.configured_instance,
                    assistant_message_id=receipt.assistant_message_id,
                    adapter_provider=receipt.adapter_provider,
                    pool=receipt.pool,
                    spend_attempt_id=managed["attempt"] if managed is not None else receipt.spend_attempt_id,
                    openrouter_spend=managed_spend_proof(managed) if managed is not None else None,
                    finish_reason=(raw.get(OPENROUTER_FINISH_REASON_METADATA)
                                   if managed is not None and not openrouter_quote.local_tools else None),
                    destination_revision=receipt.destination_revision,
                    total_tokens=sum(counts.values()) if counts is not None else None,
                    **(counts or {}),
                )
            else:
                usage = ChatUsage.from_context_details(
                    details, reported_model=reported, configured_instance=receipt.configured_instance,
                    assistant_message_id=receipt.assistant_message_id, adapter_provider=receipt.adapter_provider,
                )
                if receipt.destination_revision is not None:
                    usage = replace(usage, destination_revision=receipt.destination_revision)
                if receipt.stream_finish_reason is not None:
                    usage = replace(usage, finish_reason=receipt.stream_finish_reason)
            if not stream and openrouter_quote is None and (finish := buffered_finish_reason(raw)):
                usage = replace(usage, finish_reason=finish)
            if receipt.provider_usage is not None:
                usage = replace(usage, provider_usage=dict(receipt.provider_usage))
            if requested_results:
                usage = replace(usage, tool_results=receipt.tool_results)
            if record_openai_text_response is not None:
                usage = self._verified_openai_text_usage(receipt)
            return text, usage
        finally:
            _completion_receipt.reset(receipt_token)
            if ephemeral:
                # The session id was synthesised for this call only; drop the
                # per-call transient caches it populated so they do not
                # accumulate. (A caller-supplied session id is left intact so
                # get_last_interaction_context_info / get_last_raw_response
                # keep working for it.)
                self._transient_last_interaction_info_cache.pop(
                    effective_session_id, None
                )
                self._transient_last_raw_response_cache.pop(
                    effective_session_id, None
                )
                self._transient_sessions_cache.pop(effective_session_id, None)

    @staticmethod
    def _openai_text_recorder(session_id):
        receipt = _completion_receipt.get()
        return receipt.record_openai_text_response if receipt is not None and receipt.session_id == session_id else None

    async def _stream_response_wrapper(
        self,
        provider_stream: AsyncGenerator,
        provider: BaseProvider,
        session: ChatSession,
        do_save: bool,
    ) -> AsyncGenerator[str, None]:
        """
        Wraps provider's stream, yields text, and handles session saving.

        Args:
            provider_stream: The async generator from the provider
            provider: The provider instance for response extraction
            session: The chat session to update
            do_save: Whether to save the session after streaming completes

        Yields:
            Text chunks from the LLM response
        """
        full_response = ""
        try:
            async for chunk in provider_stream:
                text_delta = self._extract_delta_content(chunk, provider)
                if text_delta:
                    full_response += text_delta
                    yield text_delta
        finally:
            if full_response:
                # Basic metadata for legacy streaming (provider info only)
                basic_metadata: dict[str, Any] = {
                    "provider": provider.get_name(),
                }
                session.add_message(full_response, Role.ASSISTANT, metadata=basic_metadata)
                if do_save:
                    await self._session_manager.save_session(session)

    async def _stream_response_wrapper_with_introspection(
        self,
        provider_stream: AsyncGenerator,
        provider: BaseProvider,
        session: ChatSession,
        do_save: bool,
        context_details: ContextPreparationDetails,
        model: str,
        *,
        observation: ResolvedObservation | None = None,
        completion: tuple[SessionInputPin, str] | None = None,
        instance: str | None = None,
        retain_stream_replay: bool = False,
        allow_stream_tools: bool = False,
        validate_tool_proposal: ToolProposalValidator | None = None,
        proposal_tools: list[Tool] | None = None,
        named_tool_stop: str | None = None,
        guarded: bool = False,
        managed_openrouter: bool = False,
        native_openrouter_attempt: GuardedAttempt | None = None,
        native_card_attempt: GuardedAttempt | None = None,
        reply_input: dict | None = None,
        accept_truncated_tool_stream: bool = False,
        accept_tools_disabled_stream_rejection: bool = False,
        destination_revision: str | None = None,
        tool_result_capture: NativeToolResultCapture | None = None,
        recovered_tool_results: tuple[ObservedToolResult, ...] | None = None,
        pool_member: _GuardedPoolMember | None = None,
        deferred_open: bool = False,
        pinned_publication: bool = False,
        stored_text: bool = False,
    ) -> AsyncGenerator[str, None]:
        """
        Wraps provider's stream, yields text, handles session saving,
        and updates introspection data after streaming completes.

        Args:
            provider_stream: The async generator from the provider
            provider: The provider instance for response extraction
            session: The chat session to update
            do_save: Whether to save the session after streaming completes
            context_details: The context preparation details to update
            model: The model being used

        Yields:
            Text chunks from the LLM response
        """
        full_response = ""
        evidence = NativeStreamEvidence(
            allow_tools=allow_stream_tools,
            allow_usage_trailer=getattr(provider, "supports_usage_trailer_replay", False) is True,
            accept_tools_disabled_stream_rejection=accept_tools_disabled_stream_rejection,
            named_tool_stop=named_tool_stop,
        ) if completion or stored_text else None
        finish_reason = None
        tool_calls = None
        replay_metadata = {}
        stream_usage = None
        managed_receipt = None
        usage_observation = StreamUsageObservation(
            adapter_name(provider), default_currency=getattr(provider, "usage_cost_currency", None),
        )
        tool_results = recovered_tool_results
        drained = False
        observed_http = observation is not None and observation.http_capture is not None
        assistant = None
        discard_staged_reply = None

        def check_terminal():
            nonlocal replay_metadata
            reason, calls = evidence.require_terminal(
                validate_tool_proposal, accept_truncated_tools=accept_truncated_tool_stream, proposal_tools=proposal_tools,
            )
            if evidence.truncated_tools:
                replay_metadata = {}
            if evidence.tool_rejection:
                replay_metadata.pop("anthropic_content", None)
            return reason, calls

        def prepare_assistant(completion_tokens, *, retain_usage):
            if stream_usage is not None:
                context_details.prompt_tokens = stream_usage["prompt_tokens"]
            provider_usage = (usage_observation.latest or stream_usage) if retain_usage else None
            context_details.completion_tokens = completion_tokens
            context_details.total_tokens = context_details.prompt_tokens + completion_tokens

            self._record_chat_interaction(
                session,
                provider.get_name(),
                model,
                provider_usage,
                context_details.prompt_tokens,
                completion_tokens,
            )

            # Build assistant message metadata (Issue 3 fix: track provider/model)
            assistant_metadata: dict[str, Any] = {
                **replay_metadata,
                "provider": provider.get_name(),
                "model": model,
                "prompt_tokens": context_details.prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": context_details.total_tokens,
            }
            assistant_metadata.pop(TOOL_PROPOSAL_REJECTION, None)
            assistant_metadata.pop(TOOL_PROPOSAL_ISSUE, None)
            assistant_metadata.pop(TRUNCATED_NATIVE_TOOL_STREAM, None)
            assistant_metadata.pop(PROVIDER_USAGE_METADATA, None)
            if context_details.rag_used:
                assistant_metadata["rag_used"] = True
                if context_details.rag_documents_retrieved:
                    assistant_metadata["rag_docs_count"] = (
                        context_details.rag_documents_retrieved
                    )
            if instance:
                assistant_metadata["configured_instance"] = instance
            if retain_usage and usage_observation.latest is not None:
                assistant_metadata[PROVIDER_USAGE_METADATA] = usage_observation.latest
            if evidence is not None or guarded or stream_usage is not None:
                assistant_metadata["token_usage_source"] = "provider" if stream_usage is not None else "local_estimate"
            if evidence is not None or guarded:
                reported = managed_receipt["model"] if managed_receipt is not None else (
                    model if guarded else evidence.reported_model
                )
                if reported:
                    assistant_metadata["reported_model"] = reported

            if destination_revision:
                assistant_metadata["destination_revision"] = destination_revision
            assistant = session.add_message(full_response, Role.ASSISTANT, metadata=assistant_metadata)
            if evidence and evidence.tool_rejection:
                assistant.metadata.update(evidence.tool_rejection.metadata())
            if evidence and evidence.truncated_tools:
                assistant.metadata[TRUNCATED_NATIVE_TOOL_STREAM] = True
            if tool_calls:
                assistant.tool_calls = tool_calls
            return assistant

        def seal_assistant():
            if completion is not None and finish_reason is not None:
                pin, key = completion
                seal_completion(
                    session, pin, key, adapter_name(provider),
                    stream_finish_reason=finish_reason, guarded=guarded,
                    tool_results=tool_results, pool=pool_member.pool if pool_member else None,
                    openrouter_spend=(managed_spend_proof(managed_receipt[OPENROUTER_CHARGE_METADATA])
                                      if managed_receipt is not None else None),
                )

        try:
            with observation.consume_stream(emit_consumed=not deferred_open) if observation is not None else nullcontext():
                stream_close = aclosing(provider_stream) if evidence is not None or guarded or observed_http else nullcontext()
                async with stream_close:
                    async for chunk in provider_stream:
                        if isinstance(chunk, OpenRouterStreamTerminal):
                            if (native_openrouter_attempt is None or evidence is None or completion is None
                                    or reply_input is None):
                                raise SpendUnconfirmed("The native OpenRouter stream has no staging scope")
                            finish_reason, tool_calls = check_terminal()
                            await self._stage_openrouter_native_reply(
                                native_openrouter_attempt, session, completion, chunk, full_response, evidence,
                                finish_reason, tool_calls, replay_metadata, reply_input,
                            )
                            discard_staged_reply = partial(
                                self._discard_pending_openrouter_reply, native_openrouter_attempt.guard, completion[1],
                            )
                            continue
                        if isinstance(chunk, CardStreamTerminal):
                            if (native_card_attempt is None or completion is None or reply_input is None
                                    or stream_usage != chunk.usage
                                    or chunk.attempt != native_card_attempt.completion_key or assistant is not None):
                                raise SpendUnconfirmed("The native card stream has no matching staging scope")
                            finish_reason, tool_calls = check_terminal()
                            tool_results = self._require_stream_tool_feedback(tool_result_capture, guarded=guarded)
                            assistant = prepare_assistant(stream_usage["completion_tokens"], retain_usage=True)
                            seal_assistant()
                            discard_staged_reply = await self._stage_card_native_reply(
                                native_card_attempt, session, completion, chunk, reply_input,
                            )
                            continue
                        if observation is not None:
                            observation.observe_chunk(chunk)
                        text_delta = self._extract_delta_content(chunk, provider)
                        counts = reported_token_counts(chunk) if evidence is not None or guarded else None
                        if managed_openrouter and OPENROUTER_CHARGE_METADATA in chunk:
                            managed_receipt = chunk
                        if evidence is not None:
                            terminal = evidence.observe(chunk, text_delta, reported_usage=counts is not None)
                            if terminal and retain_stream_replay:
                                replay_metadata = provider.assistant_replay_metadata(chunk)
                        usage_observation.observe(chunk)
                        if counts is not None:
                            stream_usage = counts
                        if text_delta:
                            full_response += text_delta
                            yield text_delta
                if evidence is not None and finish_reason is None:
                    finish_reason, tool_calls = check_terminal()
                if guarded and stream_usage is None:
                    raise SpendUnconfirmed("Guarded stream returned without confirmed provider usage")
                if managed_openrouter and managed_receipt is None:
                    raise SpendUnconfirmed("OpenRouter stream returned without a managed charge receipt")
                if tool_result_capture is not None:
                    tool_results = self._require_stream_tool_feedback(tool_result_capture, guarded=guarded)
                drained = True
                if observation is not None:
                    observation.mark_stream_drained()
        finally:
            legacy_partial = evidence is None and not guarded and bool(full_response)
            if (drained and (finish_reason is not None or guarded)) or legacy_partial:
                if drained and evidence is None and not guarded:
                    stream_usage = usage_observation.latest
                if assistant is None:
                    if stream_usage is not None:
                        completion_tokens = stream_usage["completion_tokens"]
                    elif evidence is not None:
                        # Commit the terminal reply without another provider request for a token estimate.
                        completion_tokens = EstimateCounter().count(full_response) + evidence.estimate_tool_tokens()
                    else:
                        completion_tokens = await self._count_completion_tokens(full_response, provider, model)
                    assistant = prepare_assistant(completion_tokens, retain_usage=drained)
                    if do_save:
                        seal_assistant()
                self._transient_last_interaction_info_cache[session.id] = context_details
                if do_save:
                    await self._save_stream_session(
                        session, completion[0] if (guarded or pinned_publication) and completion is not None else None,
                        guarded=guarded,
                    )
                    if discard_staged_reply is not None:
                        await discard_staged_reply()
                if guarded or stored_text:
                    receipt = _completion_receipt.get()
                    if receipt is not None and receipt.session_id == session.id:
                        receipt.details = context_details
                        receipt.raw = managed_receipt or self._stream_usage_payload(model, evidence, stream_usage, stored_text)
                        receipt.provider_usage = usage_observation.latest if drained else None
                        receipt.stream_finish_reason = finish_reason
                        receipt.configured_instance = instance
                        receipt.destination_revision = destination_revision
                        receipt.adapter_provider = adapter_name(provider)
                        receipt.assistant_message_id = assistant.id if do_save else None
                        receipt.tool_results = tool_results or ()
                        if pool_member:
                            receipt.pool = pool_member.pool
                            receipt.spend_attempt_id = pool_member.spend_attempt_id

    @staticmethod
    def _stream_usage_payload(model, evidence, usage, stored_text):
        return {"model": evidence.reported_model if stored_text else model, "usage": usage}

    @staticmethod
    def _verified_openai_text_usage(receipt):
        if (receipt.details is None or not receipt.provider_usage or not receipt.destination_revision
                or not receipt.configured_instance or not receipt.raw or not receipt.raw.get("model")
                or not receipt.raw.get("usage") or receipt.stream_finish_reason not in {"stop", "length"}):
            raise StreamCompletionUnconfirmed("Stored OpenAI text returned no confirmed usage and route receipt")
        usage = ChatUsage.from_context_details(
            receipt.details, reported_model=receipt.raw["model"], configured_instance=receipt.configured_instance,
            adapter_provider=receipt.adapter_provider,
        )
        return replace(usage, finish_reason=receipt.stream_finish_reason, destination_revision=receipt.destination_revision,
                       provider_usage=dict(receipt.provider_usage))

    async def _save_stream_session(self, session: ChatSession, pin: SessionInputPin | None, *, guarded: bool = True) -> None:
        if pin is None:
            await self._session_manager.save_session(session)
            return
        try:
            await self._session_manager.save_session_if_input(session, pin)
        except SessionInputChanged as exc:
            if not guarded:
                raise
            raise SpendUnconfirmed("The saved session changed before the guarded reply could publish") from exc

    @staticmethod
    def _require_stream_tool_feedback(capture, *, guarded):
        if capture is None:
            return None
        if capture.results is None:
            if guarded:
                raise SpendUnconfirmed("Guarded stream did not observe its native request body")
            raise StreamCompletionUnconfirmed("Scheduled stream did not observe its native request body")
        return capture.results

    async def _stage_card_native_reply(self, attempt, session, completion, terminal, reply_input):
        pin, key = completion
        payload = {
            "version": 1, "pin": asdict(pin), "key": key, "attempt": terminal.attempt,
            "quote": asdict(terminal.quote), "destination": attempt.expected_destination_revision,
            "usage": terminal.usage, "delta": session_delta(session, reply_input),
        }
        try:
            retained = await attempt.guard.stage_card_native_completion(terminal.attempt, payload)
        except Exception as exc:
            raise SpendUnconfirmed("The verified native reply could not be retained") from exc
        if retained:
            return partial(self._discard_pending_card_reply, attempt.guard, terminal.attempt)
        return None

    async def _stage_openrouter_native_reply(
        self, attempt, session, completion, terminal, text, evidence, finish_reason, tool_calls, replay_metadata,
        reply_input,
    ):
        pin, key = completion
        if attempt.tool_result_capture is None:
            results = ()
        else:
            results = attempt.tool_result_capture.results
            if results is None:
                raise SpendUnconfirmed("Guarded stream did not observe its native request body")
        draft = session.model_copy(deep=True)
        assistant = draft.add_message(text, Role.ASSISTANT, metadata={
            **replay_metadata, "provider": attempt.quote.configured_instance,
            "configured_instance": attempt.quote.configured_instance, "model": attempt.quote.model,
            "reported_model": evidence.reported_model, "destination_revision": attempt.expected_destination_revision,
        })
        if evidence.tool_rejection:
            assistant.metadata.update(evidence.tool_rejection.metadata())
        if evidence.truncated_tools:
            assistant.metadata[TRUNCATED_NATIVE_TOOL_STREAM] = True
        if tool_calls:
            assistant.tool_calls = tool_calls
        payload = stage_payload(draft, reply_input, pin, key, attempt.quote, terminal, finish_reason, results)
        terminal.staged = await attempt.guard.stage_openrouter_native_completion(key, terminal.generation_id, payload) is True

    @staticmethod
    async def _discard_pending_openrouter_reply(guard, key):
        discard = getattr(guard, "discard_openrouter_native_completion", None)
        if callable(discard):
            try:
                await discard(key)
            except Exception:
                logger.warning("Could not discard an already published OpenRouter draft")

    @staticmethod
    async def _discard_pending_card_reply(guard, attempt):
        try:
            await guard.discard_card_native_completion(attempt)
        except Exception:
            logger.warning("Could not discard an already published card-priced draft")

    def _record_chat_interaction(
        self,
        session: ChatSession,
        provider_name: str,
        model: str,
        observed: dict | None,
        prompt_estimate: int,
        completion_estimate: int,
        *,
        timestamp: datetime | None = None,
    ) -> None:
        """Record the same verified counters used by the session's reply receipt."""
        try:
            record: dict[str, Any] = {
                "timestamp": (timestamp or datetime.now(UTC)).isoformat(),
                "provider": provider_name,
                "model": model,
                "source": "chat",
                "usage_source": "provider" if observed is not None else "estimated",
                "prompt_tokens": max(0, int(prompt_estimate or 0)),
                "completion_tokens": max(0, int(completion_estimate or 0)),
                "cached_tokens": 0,
                "cache_write_tokens": 0,
            }
            if observed is not None:
                record.update({name: count for name, count in observed.items() if name != "version"})
            record["total_tokens"] = record["prompt_tokens"] + record["completion_tokens"]
            record["cost"] = None
            try:
                estimate = self._estimate_recorded_interaction(record, record["provider"])
            except Exception:
                logger.debug("Could not price usage for session %s", session.id, exc_info=True)
            else:
                if estimate.pricing_source != "unavailable":
                    record["cost"] = estimate.total_cost
            session.metadata.setdefault("interactions", []).append(record)
        except Exception:
            logger.debug("Could not record usage for session %s", session.id, exc_info=True)

    def _extract_full_content(self, response_data: dict[str, Any], provider: BaseProvider) -> str:
        """
        Extracts full response content from a non-streaming response.

        Args:
            response_data: The response dictionary from the provider
            provider: The provider instance

        Returns:
            The extracted text content
        """
        return provider.extract_response_content(response_data)

    def _extract_delta_content(self, chunk: dict[str, Any], provider: BaseProvider) -> str:
        """
        Extracts delta content from a streaming chunk.

        Args:
            chunk: A single chunk from the streaming response
            provider: The provider instance

        Returns:
            The extracted text delta
        """
        return provider.extract_delta_content(chunk)

    async def _count_completion_tokens(
        self,
        content: str,
        provider: BaseProvider,
        model: str,
    ) -> int:
        """
        Counts the tokens in the completion response.

        Args:
            content: The response content text
            provider: The provider instance
            model: The model used

        Returns:
            The token count for the completion
        """
        if not content:
            return 0
        try:
            return await provider.count_tokens(content, model)
        except Exception as e:
            logger.warning(f"Failed to count completion tokens: {e}. Estimating...")
            # Fallback: rough estimate of ~4 chars per token
            return len(content) // 4

    def get_last_interaction_context_info(
        self, session_id: str
    ) -> ContextPreparationDetails | None:
        """
        Retrieves the context preparation details from the most recent interaction.

        This method is essential for clients like llmchat that need to display
        information about context usage, token counts, RAG documents used, etc.

        Args:
            session_id: The session ID to query

        Returns:
            ContextPreparationDetails if available, None otherwise
        """
        return self._transient_last_interaction_info_cache.get(session_id)

    def discard_transient_state(self, session_id: str) -> None:
        """Drop the cached introspection and raw response for *session_id*.

        A long-running embedder -- the routing proxy is the first, but any
        service calling ``chat()`` in a loop qualifies -- reads the
        introspection for a turn and then has no further use for it. Without
        this, those per-turn caches are keyed by session id and grow for the
        life of the process, which for a proxy handling one synthetic session
        per request is an unbounded leak.

        Args:
            session_id: The session whose cached per-turn state to forget.
        """
        self._transient_last_interaction_info_cache.pop(session_id, None)
        self._transient_last_raw_response_cache.pop(session_id, None)
        self._transient_sessions_cache.pop(session_id, None)

    def get_last_raw_response(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve the raw provider response from the most recent chat() call.

        This allows callers (e.g. wairu's tool dispatch) to inspect the full
        provider response, including ``tool_calls`` that are not exposed
        through the flattened string return value of :meth:`chat`.

        The cache is transient (not persisted) and stores only the most
        recent response per session.  It is populated during non-streaming
        ``chat()`` calls only.

        Args:
            session_id: The session ID to query.

        Returns:
            Raw response dict from the provider, or ``None`` if not
            available.
        """
        return self._transient_last_raw_response_cache.get(session_id)

    # =========================================================================
    # Statistics & Introspection
    # =========================================================================
    async def record_agent_usage(self, session_id: str, records: list[dict]) -> None:
        """
        Append Darwin agent usage records to a session's interaction log.

        The enhanced cognitive cycle captures per-phase token/cost usage
        (``PhaseUsage``, 2.7), but nothing writes
        ``session.metadata["interactions"]`` on its own — so
        :meth:`get_session_token_stats` reported zero for Darwin turns.
        Hosts driving agent runs call this once per run (or per stream
        segment) with the usage they accumulated; the stats method then
        aggregates Darwin turns like any other interaction.

        Each record is normalized to::

            {timestamp, provider, model, prompt_tokens, completion_tokens,
             total_tokens, cached_tokens, cache_write_tokens, cost, reported_cost_usd,
             source: "darwin"}

        The two cache counts matter for more than reporting: on cache-heavy
        agent traffic, tokens read from cache are the bulk of the prompt, and
        dropping them here made ``SessionTokenStats.total_cached_tokens``
        permanently zero even though the cycle had measured it.

        Args:
            session_id: Session to record usage against (created if the
                backend supports it, mirroring ``get_session_token_stats``).
            records: Usage dicts. Recognized keys: ``timestamp`` (ISO 8601,
                defaults to now), ``provider``/``model`` (default
                ``"unknown"``), ``prompt_tokens``/``completion_tokens``/
                ``total_tokens`` (default 0; a missing total is computed),
                ``cost`` (model-card estimate), and optional
                ``reported_cost_usd`` (a validated provider fee). Non-dict
                entries are skipped.

        Raises:
            SessionNotFoundError: If the session cannot be loaded or created.

        Example:
            >>> await llm.record_agent_usage(
            ...     "darwin-session",
            ...     [{"provider": "openai", "model": "gpt-4o",
            ...       "prompt_tokens": 1200, "completion_tokens": 300,
            ...       "cost": 0.006}],
            ... )
            >>> stats = await llm.get_session_token_stats("darwin-session")
            >>> stats.total_tokens
            1500
        """
        session = await self._session_manager.load_or_create_session(session_id)

        if session is None:
            raise SessionNotFoundError(f"Session not found: {session_id}")

        def _tokens(value: Any) -> int:
            try:
                return max(0, int(value or 0))
            except (TypeError, ValueError):
                return 0

        interactions = session.metadata.setdefault("interactions", [])
        now_iso = datetime.now(UTC).isoformat()
        for record in records:
            if not isinstance(record, dict):
                logger.debug("record_agent_usage: skipping non-dict record %r", record)
                continue
            prompt_tokens = _tokens(record.get("prompt_tokens"))
            completion_tokens = _tokens(record.get("completion_tokens"))
            total_tokens = _tokens(record.get("total_tokens"))
            if total_tokens == 0:
                total_tokens = prompt_tokens + completion_tokens
            # Cached tokens are part of the prompt, so a count exceeding it
            # is a reporting error rather than extra tokens; clamp instead
            # of letting it inflate the cache-hit ratio past 100%.
            cached_tokens = min(_tokens(record.get("cached_tokens")), prompt_tokens)
            cache_write_tokens = _tokens(record.get("cache_write_tokens"))
            retention = record.get("cache_write_12h_tokens")
            write_scope = record.get("cache_write_in_prompt")
            raw_cost = record.get("cost")
            try:
                cost = float(raw_cost) if raw_cost is not None else None
            except (TypeError, ValueError):
                cost = None
            fee = observed_usd(record.get("reported_cost_usd"))
            interactions.append(
                {
                    "timestamp": str(record.get("timestamp") or now_iso),
                    "provider": str(record.get("provider") or "unknown"),
                    "model": str(record.get("model") or "unknown"),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "cached_tokens": cached_tokens,
                    "cache_write_tokens": cache_write_tokens,
                    **({"cache_write_in_prompt": write_scope}
                       if "cache_write_in_prompt" in record and (write_scope is None or type(write_scope) is bool) else {}),
                    **({"cache_write_12h_tokens": retention}
                       if type(retention) is int and 0 <= retention <= cache_write_tokens else {}),
                    "cost": cost,
                    **({"reported_cost_usd": fee} if fee is not None else {}),
                    "source": "darwin",
                }
            )

        await self._session_manager.save_session(session)

    async def get_session_token_stats(self, session_id: str) -> SessionTokenStats:
        """
        Get cumulative token usage statistics for a session.

        Aggregates all token usage data from interactions within the session
        to provide summary statistics useful for monitoring and cost estimation.

        The method uses two data sources:
        1. Session metadata's "interactions" list (preferred, contains detailed data).
           ``chat()`` appends one record for each call, with the counts the
           vendor reported; ``record_agent_usage`` appends agent runs.
        2. Message token counts (fallback for sessions without interaction tracking)

        Args:
            session_id: Session to get stats for.

        Returns:
            SessionTokenStats with totals, averages, and timing info.

        Raises:
            SessionNotFoundError: If session doesn't exist.

        Example:
            >>> stats = await llm.get_session_token_stats("session_123")
            >>> print(f"Total tokens: {stats.total_tokens:,}")
            >>> print(f"Interactions: {stats.interaction_count}")
            >>> print(f"Avg per interaction: {stats.avg_prompt_tokens:.0f} prompt")
        """
        # Get session asynchronously
        session = await self._session_manager.load_or_create_session(session_id)

        if session is None:
            raise SessionNotFoundError(f"Session not found: {session_id}")

        # Initialize stats
        stats = SessionTokenStats(
            session_id=session_id,
            total_prompt_tokens=0,
            total_completion_tokens=0,
            total_tokens=0,
        )

        # Try to use recorded interaction data from session metadata
        interaction_data = session.metadata.get("interactions", [])

        if interaction_data:
            # Use recorded interaction data (preferred)
            for interaction in interaction_data:
                prompt_tokens = interaction.get("prompt_tokens", 0)
                completion_tokens = interaction.get("completion_tokens", 0)
                cached_tokens = interaction.get("cached_tokens", 0)
                cache_write_tokens = interaction.get("cache_write_tokens", 0)

                stats.total_prompt_tokens += prompt_tokens
                stats.total_completion_tokens += completion_tokens
                stats.total_cached_tokens += cached_tokens
                stats.total_cache_write_tokens += cache_write_tokens
                stats.interaction_count += 1
                if interaction.get("usage_source") == "estimated":
                    stats.estimated_interactions += 1
                recorded_cost = interaction.get("cost")
                if isinstance(recorded_cost, (int, float)) and not isinstance(recorded_cost, bool):
                    stats.total_cost = (stats.total_cost or 0.0) + float(recorded_cost)

                # Track max values
                stats.max_prompt_tokens = max(stats.max_prompt_tokens, prompt_tokens)
                stats.max_completion_tokens = max(stats.max_completion_tokens, completion_tokens)

                # Track by model
                model = interaction.get("model", "unknown")
                if model not in stats.by_model:
                    stats.by_model[model] = {"prompt": 0, "completion": 0, "count": 0}
                stats.by_model[model]["prompt"] += prompt_tokens
                stats.by_model[model]["completion"] += completion_tokens
                stats.by_model[model]["count"] += 1

                # Track timing
                timestamp_str = interaction.get("timestamp")
                if timestamp_str:
                    try:
                        if timestamp_str.endswith("Z"):
                            ts = datetime.fromisoformat(timestamp_str[:-1] + "+00:00")
                        else:
                            ts = datetime.fromisoformat(timestamp_str)

                        if stats.first_interaction_at is None or ts < stats.first_interaction_at:
                            stats.first_interaction_at = ts
                        if stats.last_interaction_at is None or ts > stats.last_interaction_at:
                            stats.last_interaction_at = ts
                    except (ValueError, TypeError):
                        pass
        else:
            # Fallback: estimate from message token counts
            user_messages = [m for m in session.messages if m.role == Role.USER]
            assistant_messages = [m for m in session.messages if m.role == Role.ASSISTANT]

            for msg in session.messages:
                if msg.tokens:
                    if msg.role == Role.ASSISTANT:
                        stats.total_completion_tokens += msg.tokens
                        stats.max_completion_tokens = max(stats.max_completion_tokens, msg.tokens)
                    elif msg.role == Role.USER:
                        stats.total_prompt_tokens += msg.tokens
                        stats.max_prompt_tokens = max(stats.max_prompt_tokens, msg.tokens)

            stats.interaction_count = min(len(user_messages), len(assistant_messages))

            # Use message timestamps for timing
            if session.messages:
                sorted_msgs = sorted(session.messages, key=lambda m: m.timestamp)
                stats.first_interaction_at = sorted_msgs[0].timestamp
                stats.last_interaction_at = sorted_msgs[-1].timestamp

        # Calculate totals and averages
        stats.total_tokens = stats.total_prompt_tokens + stats.total_completion_tokens

        if stats.interaction_count > 0:
            stats.avg_prompt_tokens = stats.total_prompt_tokens / stats.interaction_count
            stats.avg_completion_tokens = stats.total_completion_tokens / stats.interaction_count

        return stats

    def estimate_cost(
        self,
        provider_name: str,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        cached_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_write_12h_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> CostEstimate:
        """
        Estimate cost for given token counts.

        Uses the model card library for pricing data. A configured instance
        can inherit its adapter's shared tariff when it has no card of its
        own. If pricing is unavailable, returns pricing_source="unavailable".

        Args:
            provider_name: Provider name (e.g., "anthropic", "openai").
            model_name: Model name (e.g., "claude-sonnet-4", "gpt-4o").
            prompt_tokens: Input/prompt token count.
            completion_tokens: Output/completion token count.
            cached_tokens: Tokens served from cache (discount applied).
            cache_write_tokens: Tokens written to the prompt cache, billed
                at a premium. Additional to prompt_tokens, not a subset --
                providers report them separately (Anthropic returns
                cache_creation_input_tokens alongside input_tokens). On
                real agent traffic cache reads and writes are ~97% of all
                input tokens, so omitting this term does not approximate
                the cost, it answers a different question.
            cache_write_12h_tokens: Subset of cache writes with 12-hour retention.
            reasoning_tokens: Reasoning/thinking tokens (special pricing).

        Returns:
            CostEstimate with cost breakdown and total.

        Example:
            >>> cost = llm.estimate_cost(
            ...     "anthropic", "claude-sonnet-4",
            ...     prompt_tokens=10000,
            ...     completion_tokens=2000,
            ...     cached_tokens=5000
            ... )
            >>> print(f"Estimated cost: {cost.format_cost()}")
            >>> print(f"  Input: ${cost.input_cost:.4f}")
            >>> print(f"  Output: ${cost.output_cost:.4f}")
        """
        registry = self._bound_model_cards()
        card = registry.get(provider_name, model_name)
        if card is None and provider_name.lower() in self._provider_manager.get_available_providers():
            provider = self._provider_manager.get_provider(provider_name)
            namespace = provider.shared_token_tariff_namespace
            if namespace and namespace != provider_name.lower():
                card = registry.get(namespace, model_name)

        # Initialize result with token counts
        result = CostEstimate(
            input_cost=0.0,
            output_cost=0.0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_12h_tokens=cache_write_12h_tokens,
            reasoning_tokens=reasoning_tokens,
            provider=provider_name,
            model_id=model_name,
        )

        if not card or not card.pricing:
            # No pricing available (e.g., local models)
            result.pricing_source = "unavailable"
            logger.debug(f"No pricing data for {provider_name}/{model_name}")
            return result

        # Several models price by context size (Gemini 2.5 Pro and Sonnet
        # 4.5 both charge roughly double beyond a 200k prompt). Resolve the
        # bracket first: the rates used below depend on it, and reading the
        # flat rates instead understates a long prompt by ~2x.
        pricing = card.pricing.rates_for(prompt_tokens + cache_write_tokens)
        if pricing is None:
            result.pricing_source = "unavailable"
            return result
        try:
            result.cache_write_cost = pricing.cache_write_cost(cache_write_tokens, cache_write_12h_tokens)
        except ValueError:
            result.pricing_source = "unavailable"
            return result
        applied_tier = card.pricing.tier_for(prompt_tokens + cache_write_tokens)
        if applied_tier is not None:
            result.context_tier_threshold = applied_tier.threshold_tokens
        result.pricing_source = "model_card"
        result.currency = card.pricing.currency

        # Store pricing info
        result.input_price_per_million = pricing.input
        result.output_price_per_million = pricing.output
        result.cached_price_per_million = pricing.cached_input
        result.cache_write_price_per_million = pricing.cache_write
        result.cache_write_12h_price_per_million = pricing.cache_write_12h

        # Calculate input cost
        regular_input_tokens = max(0, prompt_tokens - cached_tokens)
        result.input_cost = (regular_input_tokens / 1_000_000) * pricing.input

        # Add cached token cost if applicable
        if cached_tokens > 0:
            if pricing.cached_input is not None:
                cached_cost = (cached_tokens / 1_000_000) * pricing.cached_input
            else:
                # If no cached price, charge full input price
                cached_cost = (cached_tokens / 1_000_000) * pricing.input
            result.input_cost += cached_cost

            # Calculate savings from caching
            full_input_cost = (cached_tokens / 1_000_000) * pricing.input
            if pricing.cached_input is not None:
                result.cached_discount = full_input_cost - (
                    (cached_tokens / 1_000_000) * pricing.cached_input
                )

        # Calculate output cost
        regular_output_tokens = max(0, completion_tokens - reasoning_tokens)
        result.output_cost = (regular_output_tokens / 1_000_000) * pricing.output

        # Calculate reasoning cost (if separate pricing exists)
        if reasoning_tokens > 0:
            if pricing.reasoning_output is not None:
                result.reasoning_cost = (reasoning_tokens / 1_000_000) * pricing.reasoning_output
            else:
                # If no separate reasoning price, use regular output price
                result.output_cost += (reasoning_tokens / 1_000_000) * pricing.output

        # Calculate total
        result.total_cost = (
            result.input_cost
            + result.output_cost
            + result.reasoning_cost
            + result.cache_write_cost
        )

        return result

    def _estimate_recorded_interaction(self, item: dict[str, Any], default_provider: str) -> CostEstimate:
        """Price one request while preserving the provider's cache-write semantics."""
        def count(name: str) -> int:
            try:
                return max(0, int(item.get(name) or 0))
            except (TypeError, ValueError, OverflowError):
                return 0

        provider = str(item.get("provider") or default_provider)
        model = str(item.get("model") or "unknown")
        prompt, output = count("prompt_tokens"), count("completion_tokens")
        cached = min(count("cached_tokens"), prompt)
        writes = count("cache_write_tokens")
        inside = item.get("cache_write_in_prompt")
        if writes and item.get("source") == "chat" and type(inside) is not bool:
            return CostEstimate(
                provider=provider, model_id=model, pricing_source="unavailable",
                prompt_tokens=prompt, completion_tokens=output, cached_tokens=cached, cache_write_tokens=writes,
            )
        billed_input = max(cached, prompt - writes) if inside is True else prompt
        estimate = self.estimate_cost(
            provider_name=provider, model_name=model, prompt_tokens=billed_input, completion_tokens=output,
            cached_tokens=cached, cache_write_tokens=writes,
            cache_write_12h_tokens=min(count("cache_write_12h_tokens"), writes),
            reasoning_tokens=min(count("reasoning_tokens"), output),
        )
        # The estimate's rate calculation uses the billable token categories.
        # For the session totals, retain the original prompt count.
        estimate.prompt_tokens = prompt
        return estimate

    async def estimate_session_cost(self, session_id: str) -> CostEstimate:
        """
        Estimate total cost for all interactions in a session.

        Uses recorded interaction data and model card pricing to calculate
        cumulative session costs. Each recorded call is priced with the model
        that answered it and the results are added, so a session that used
        several models is costed correctly. ``model_id`` and ``provider`` on
        the result name the model that used the most tokens, and
        ``pricing_source`` is ``"partial"`` when some calls have no price.
        A session with no recorded calls is estimated from its message token
        counts at one model's rates, as before.

        Args:
            session_id: Session to estimate cost for.

        Returns:
            Aggregated CostEstimate for all interactions in the session.

        Raises:
            SessionNotFoundError: If session doesn't exist.

        Example:
            >>> cost = await llm.estimate_session_cost("session_123")
            >>> print(f"Session cost: {cost.format_cost()}")
            >>> print(f"Total tokens: {cost.prompt_tokens + cost.completion_tokens:,}")
        """
        # Get token stats first
        stats = await self.get_session_token_stats(session_id)

        # Get session to determine provider/model
        session = await self._session_manager.load_or_create_session(session_id)

        if session is None:
            raise SessionNotFoundError(f"Session not found: {session_id}")

        fallback_provider = session.metadata.get("provider")
        if not fallback_provider:
            # Try to get from context info cache
            context_info = self._transient_last_interaction_info_cache.get(session_id)
            fallback_provider = (context_info.provider if context_info else None) or str(
                self.config.get("llmcore.default_provider", "ollama")
            )

        interactions = [
            item for item in session.metadata.get("interactions", []) if isinstance(item, dict)
        ]
        if not interactions:
            # Nothing was recorded call by call: one estimate over the totals.
            primary_model = "unknown"
            if stats.by_model:
                primary_model = max(stats.by_model.items(), key=lambda x: x[1].get("count", 0))[0]
            return self.estimate_cost(
                provider_name=fallback_provider,
                model_name=primary_model,
                prompt_tokens=stats.total_prompt_tokens,
                completion_tokens=stats.total_completion_tokens,
                cached_tokens=stats.total_cached_tokens,
            )

        # A session can mix models and per-request context pricing tiers.
        parts = [self._estimate_recorded_interaction(item, fallback_provider) for item in interactions]
        priced = [part for part in parts if part.pricing_source != "unavailable"]
        served = {(part.provider, part.model_id) for part in parts}
        heaviest = max(parts, key=lambda part: part.prompt_tokens + part.completion_tokens)

        total = CostEstimate(
            input_cost=sum(part.input_cost for part in parts),
            output_cost=sum(part.output_cost for part in parts),
            cached_discount=sum(part.cached_discount for part in parts),
            reasoning_cost=sum(part.reasoning_cost for part in parts),
            cache_write_cost=sum(part.cache_write_cost for part in parts),
            total_cost=sum(part.total_cost for part in parts),
            prompt_tokens=sum(part.prompt_tokens for part in parts),
            completion_tokens=sum(part.completion_tokens for part in parts),
            cached_tokens=sum(part.cached_tokens for part in parts),
            cache_write_tokens=sum(part.cache_write_tokens for part in parts),
            cache_write_12h_tokens=sum(part.cache_write_12h_tokens for part in parts),
            reasoning_tokens=sum(part.reasoning_tokens for part in parts),
            provider=heaviest.provider,
            model_id=heaviest.model_id,
        )
        if not priced:
            total.pricing_source = "unavailable"
        elif len(priced) < len(parts):
            total.pricing_source = "partial"
        else:
            total.pricing_source = "model_card"
        if priced:
            total.currency = priced[0].currency
        if len(served) == 1:
            # One model throughout: its rates describe the whole total.
            total.input_price_per_million = heaviest.input_price_per_million
            total.output_price_per_million = heaviest.output_price_per_million
            total.cached_price_per_million = heaviest.cached_price_per_million
            total.cache_write_price_per_million = heaviest.cache_write_price_per_million
        return total

    @property
    def default_response_token_reserve(self) -> int:
        """Configured output space used when a request supplies no override."""
        return self._memory_manager.default_response_token_reserve

    @property
    def default_context_reserves(self) -> ContextReserves:
        """Resolved response reserve and margin used by context preparation."""
        return self._memory_manager.default_context_reserves

    async def measure_rendered_chat_window(
        self,
        messages: list[Message],
        *,
        provider_name: str,
        model_name: str,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        near_limit: bool = False,
    ) -> RenderedChatWindow | None:
        """Measure rendered chat on an exact configured route without invoking generation.

        The window can be reused for context packing. Use `for_exact_input()`
        on a supporting adapter to require the same measured messages and settings.
        """
        provider = self._provider_manager.get_provider(provider_name)
        measure = getattr(provider, "count_rendered_chat_tokens", None)
        instance = self._provider_manager.configured_name(provider, provider_name)
        if not instance or not callable(measure) or not (revision := provider.chat_destination_revision()):
            return None
        input_identity = getattr(provider, "rendered_chat_input_identity", None)
        input_revision = input_identity(messages, model_name, response_format) if callable(input_identity) else None
        measured = await measure(
            messages, model_name, response_format=response_format,
            reasoning_effort=reasoning_effort, near_limit=near_limit,
        )
        if not isinstance(measured, RenderedChatTokenCount):
            return None
        if input_revision is not None and input_identity(messages, model_name, response_format) != input_revision:
            input_revision = None
        window = RenderedChatWindow(measured, model_name, instance, provider, revision, input_revision)
        window.require(provider, model_name, instance)
        return window

    async def preview_context_for_chat(
        self,
        current_user_query: str,
        *,
        session_id: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        active_context_item_ids: list[str] | None = None,
        explicitly_staged_items: list[Message | ContextItem] | None = None,
        enable_rag: bool = False,
        rag_retrieval_k: int | None = None,
        rag_collection_name: str | None = None,
        rag_metadata_filter: dict[str, Any] | None = None,
        prompt_template_values: dict[str, str] | None = None,
        local_only: bool = False,
        guarded_input_limit: int | None = None,
        guarded_output_limit: int | None = None,
        tools: list[Tool] | None = None,
        extra_messages: list[Message] | None = None,
        required_tool_result_ids: tuple[str, ...] = (),
        history_handoff: HistoryHandoff | None = None,
        active_history_handoff: HistoryHandoff | None = None,
        tool_result_projections: tuple[ToolResultProjection, ...] = (),
        required_staged_tool_result_projections: tuple[ToolResultProjection, ...] = (),
        request_guidance: str | None = None,
        response_token_reserve: int | None = None,
        include_window_evidence: bool = False,
        context_reserves: ContextReserves | None = None,
        rendered_context_window: RenderedChatWindow | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Previews the context that would be sent to the LLM without making an API call.

        This is a "dry-run" method useful for:
        - Token count estimation
        - Context debugging
        - Validating prompt construction
        - UI displays of prepared context

        Args:
            current_user_query: The query to preview (not added to session)
            session_id: Optional session ID for loading history
            system_message: Initial system message for a session without one
            provider_name: Optional provider override
            model_name: Optional model override
            active_context_item_ids: Context items to include
            explicitly_staged_items: Items to stage explicitly
            enable_rag: Whether to include RAG retrieval in preview
            rag_retrieval_k: Number of RAG documents to retrieve
            rag_collection_name: RAG collection to query
            rag_metadata_filter: RAG metadata filter
            prompt_template_values: Custom prompt template values
            local_only: Use the adapter's cached/configured context limit and local
                estimates. Skip model discovery, provider tokenizers and retrieval.
                Include preparation evidence and the resolved configured instance.
            guarded_input_limit: Use this positive SpendQuote input limit as the
                total window for local preparation, as guarded chat does.
                Requires local_only=True.
            guarded_output_limit: Use the larger of the quoted output limit and
                the default response reserve, as strict guarded preparation does.
                Requires guarded_input_limit. Local preview uses the quoted window;
                the serving window and native request are checked at dispatch.
            tools: Tool schemas to reserve space for
            extra_messages: Already assembled messages before the draft user query
            history_handoff: Optional replacement of a verified stored history prefix
            active_history_handoff: Optional verified active-turn interval after the saved task.
            tool_result_projections: Optional verified native result text replacements as in :meth:`chat`.
            required_tool_result_ids: Keep this complete native feedback exchange as in :meth:`chat`.
            required_staged_tool_result_projections: Mandatory staged result replacements as in :meth:`chat`.
            request_guidance: Guidance prepended to this request's user query
            response_token_reserve: Generation capacity to reserve as in :meth:`chat`.
                Requires an ordinary model context window.
            include_window_evidence: Report the window and discovery outcome used by
                this preview. Context refusals expose it as `context_window_evidence`.
                This makes no additional provider requests.
            context_reserves: Use the same pinned defaults as the unguarded generation request.
            rendered_context_window: Use an independently measured serving window for
                the same configured route. Requires a regular, unguarded preview.
            response_format: Native schema bound to an exact serving measurement.

        Returns:
            Dictionary containing:
                - prepared_messages: List of messages that would be sent
                - final_token_count: Total token count
                - max_tokens_for_model: Model's context limit
                - context_window_evidence: Selection evidence when requested
                - truncation_actions_taken: Details of any truncation
                - rag_documents_used: RAG documents if enable_rag=True
                - rendered_rag_template_content: Formatted RAG prompt if applicable
        """
        if local_only and enable_rag:
            raise ValueError("Local context preview cannot run RAG retrieval")
        validate_response_token_reserve(response_token_reserve)
        if context_reserves is not None and (
            not isinstance(context_reserves, ContextReserves) or guarded_input_limit is not None
        ):
            raise ValueError("Context reserves require an unguarded context preview")
        if response_token_reserve is not None and guarded_input_limit is not None:
            raise ValueError("A per-request response reserve requires an unguarded model context window")
        if guarded_input_limit is not None and (
            not local_only or type(guarded_input_limit) is not int or guarded_input_limit <= 0
        ):
            raise ValueError("A guarded input limit requires local_only=True and a positive integer")
        if guarded_output_limit is not None and (
            guarded_input_limit is None or type(guarded_output_limit) is not int or guarded_output_limit <= 0
        ):
            raise ValueError("A guarded output limit requires a guarded input limit and a positive integer")

        active_provider = self._provider_manager.get_provider(provider_name)
        actual_model = model_name or active_provider.default_model
        instance = self._provider_manager.configured_name(active_provider, provider_name)
        preparation_options: dict[str, Any] = {}
        window_evidence: ContextWindowEvidence | None = None

        def observe_window(evidence: ContextWindowEvidence) -> None:
            nonlocal window_evidence
            window_evidence = evidence

        if rendered_context_window is not None:
            if not isinstance(rendered_context_window, RenderedChatWindow) or local_only or guarded_input_limit is not None:
                raise ValueError("A rendered context window requires an unguarded non-local preview")
            limit = rendered_context_window.require(active_provider, actual_model, instance)
            preparation_options["rendered_context_limit"] = limit
            if rendered_context_window.uses_measured_input:
                if response_token_reserve is None or tools or enable_rag:
                    raise ValueError("Measured context requires a standalone text request with a response reserve")
                preparation_options["measured_input_count"] = partial(
                    rendered_context_window.require_input, response_format=response_format,
                )
            if include_window_evidence:
                window_evidence = ContextWindowEvidence(limit, "provider_tokenizer")
        elif local_only:
            limit = guarded_input_limit
            if limit is not None:
                # Match the mandatory input policy of a priced dispatch.
                response_token_reserve = max(self.default_response_token_reserve, guarded_output_limit or 0)
            if include_window_evidence:
                window_evidence = (
                    ContextWindowEvidence(limit, "guarded_input") if limit is not None
                    else adapter_context_window(active_provider, actual_model)
                )
                limit = window_evidence.tokens
            if limit is None:
                limit = active_provider.get_max_context_length(actual_model)
            if type(limit) is not int or limit <= 0:
                raise ConfigError("Local context preview requires a positive model context limit")
            preparation_options.update(local_context_limit=limit, observe_preparation=True)
        elif include_window_evidence:
            preparation_options["observe_context_window"] = observe_window
        if tools:
            preparation_options["tool_schema_tokens"] = estimate_tool_schema_tokens(
                tools, model=actual_model, counter=EstimateCounter() if local_only else None,
            )

        if session_id:
            chat_session = await self._session_manager.load_or_create_session(
                session_id, system_message
            )
            chat_session = chat_session.model_copy(deep=True)
        else:
            chat_session = ChatSession(id=str(uuid.uuid4()), name="preview_session")
        _validate_tool_projection_sources(tool_result_projections, required_staged_tool_result_projections,
                                          extra_messages, session_id)
        handoff, active_handoff = resolve_history_handoffs(chat_session, history_handoff, active_history_handoff)
        if required_tool_result_ids:
            preparation_options["required_tool_result_ids"] = required_tool_result_ids
        if handoff is not None:
            preparation_options["history_handoff"] = handoff
        if active_handoff is not None:
            preparation_options["active_history_handoff"] = active_handoff
        if tool_result_projections:
            preparation_options["tool_result_projections"] = tool_result_projections
        if required_staged_tool_result_projections:
            preparation_options["required_staged_tool_result_projections"] = required_staged_tool_result_projections
        if request_guidance is not None:
            preparation_options["request_guidance"] = request_guidance
        if response_token_reserve is not None:
            preparation_options["response_token_reserve"] = response_token_reserve
        if context_reserves is not None:
            preparation_options["context_reserves"] = context_reserves
        chat_session = self._with_initial_system_message(chat_session, system_message)
        if extra_messages and required_staged_tool_result_projections:
            extra_messages = reconcile_feedback(chat_session.messages, extra_messages)
        for extra in extra_messages or ():
            extra = extra.model_copy(deep=True)
            extra.session_id = chat_session.id
            chat_session.messages.append(extra)
        chat_session.add_message(current_user_query, Role.USER)

        try:
            context_details = await self._memory_manager.prepare_context(
                session=chat_session,
                provider_name=instance or active_provider.get_name(),
                model_name=actual_model,
                rag_enabled=enable_rag,
                rag_k=rag_retrieval_k,
                rag_collection=rag_collection_name,
                rag_metadata_filter=rag_metadata_filter,
                active_context_item_ids=active_context_item_ids,
                explicitly_staged_items=[item.model_copy(deep=True) for item in explicitly_staged_items]
                if explicitly_staged_items is not None else None,
                prompt_template_values=prompt_template_values,
                **preparation_options,
            )
        except ContextLengthError as exc:
            if window_evidence is not None and window_evidence.tokens == exc.limit:
                exc.context_window_evidence = window_evidence
            raise
        selection = {}
        if window_evidence is not None and window_evidence.tokens == context_details.max_tokens_for_model:
            selection["context_window_evidence"] = window_evidence.to_record()
        if local_only:
            context_details.provider = adapter_name(active_provider)
            context_details.model = actual_model
            context_details.max_context_length = context_details.max_tokens_for_model
            context_details.prompt_tokens = context_details.final_token_count + context_details.tool_schema_tokens
            return {**context_details.model_dump(), "configured_instance": instance, **selection}
        return {**context_details.model_dump(), **selection}

    @staticmethod
    def _with_initial_system_message(session: ChatSession, instruction: str | None) -> ChatSession:
        """Attach the first local instruction after an imported history prefix."""
        if instruction and all(message.role != Role.SYSTEM for message in session.messages):
            session = session.model_copy(update={"messages": list(session.messages)})
            session.add_message(instruction, Role.SYSTEM)
        return session

    # ==============================================================================
    # Session Management Methods
    # ==============================================================================

    async def list_sessions(self, limit: int | None = None) -> list[ChatSession]:
        """
        Lists all available chat sessions.

        Args:
            limit: Optional maximum number of sessions to return

        Returns:
            List of ChatSession objects
        """
        return await self._session_manager.list_sessions(limit=limit)

    async def get_session(self, session_id: str) -> ChatSession:
        """
        Retrieves a specific chat session by ID.

        Args:
            session_id: The session ID to retrieve

        Returns:
            ChatSession object

        Raises:
            SessionNotFoundError: If the session doesn't exist
        """
        return await self._session_manager.get_session(session_id)

    async def get_session_input_pin(self, session_id: str) -> SessionInputPin:
        """Inspect the stored input without creating a session or sending a model request."""
        session = await self._session_manager.get_session_if_exists(session_id)
        return SessionInputPin.from_session(session_id, session)

    async def get_saved_chat_completion(
        self, input_pin: SessionInputPin, completion_key: str,
    ) -> SavedChatCompletion | None:
        """Read the matching session head, or return None for the unchanged input.

        A changed head without a verifiable completion raises SessionInputChanged.
        Lookup does not call a provider, create a session or update the history.
        """
        if not isinstance(input_pin, SessionInputPin):
            raise ValueError("Reading a saved completion requires a session input pin")
        session = await self._session_manager.get_session_if_exists(input_pin.session_id)
        return read_completion(session, input_pin, completion_key)

    async def _publish_recovered_completion(
        self, session: ChatSession, input_pin: SessionInputPin, completion_key: str,
    ) -> SavedChatCompletion | None:
        try:
            await self._session_manager.save_session_if_input(session, input_pin)
        except SessionInputChanged:
            if saved := await self.get_saved_chat_completion(input_pin, completion_key):
                return saved
            raise
        return None

    async def recover_openai_completion(
        self, input_pin: SessionInputPin, completion_key: str, *, target: str, checkpoint: Mapping[str, Any],
        validate_tool_proposal: ToolProposalValidator | None = None,
        request_schedule: RequestSchedule | None = None,
    ) -> SavedChatCompletion:
        """Read a saved completion or recover the original OpenAI response with a single GET.

        The private checkpoint comes from chat's record_openai_response callback. An unavailable or
        incomplete operation leaves the input unchanged. A completed operation uses the ordinary
        native tool verifier and publishes only if the input still matches.
        An originally scheduled operation requires a caller-owned slot for the lookup.
        """
        prior = await self._session_manager.get_session_if_exists(input_pin.session_id)
        if saved := read_completion(prior, input_pin, completion_key):
            return saved
        selected = self.preview_chat_target(target)
        provider = self._provider_manager.resolve_target(selected, autoprovision=False)
        self._require_stored_openai_route(True, provider, selected.instance, selected.model)
        destination = provider.chat_destination_for_model(selected.model)
        operation, session, context, tools, tool_results = restore_stored_response(
            checkpoint, prior=prior, pin=input_pin, key=completion_key, target=target,
            destination=destination, model=selected.model,
        )
        if checkpoint.get("scheduled") is True and request_schedule is None:
            raise RequestScheduleError("Recovering a scheduled OpenAI operation requires a provider slot")
        try:
            async with _resolved_slot(request_schedule, selected.instance, selected.model) if request_schedule else nullcontext():
                stream = await provider.retrieve_stored_response(
                    operation, accept_truncated_tools=checkpoint["accept_truncated"],
                )
                async for _ in self._stream_response_wrapper_with_introspection(
                    stream, provider, session, True, context, selected.model,
                    completion=(input_pin, completion_key), instance=selected.instance, destination_revision=destination,
                    retain_stream_replay=checkpoint["retain"], allow_stream_tools=bool(tools),
                    validate_tool_proposal=validate_tool_proposal, proposal_tools=tools or None,
                    accept_truncated_tool_stream=checkpoint["accept_truncated"],
                    accept_tools_disabled_stream_rejection=checkpoint["accept_disabled"], pinned_publication=True,
                    recovered_tool_results=tool_results,
                ):
                    pass
        except SessionInputChanged:
            # Another recovery can settle the same receipt while GET is open.
            if saved := await self.get_saved_chat_completion(input_pin, completion_key):
                return saved
            raise
        if saved := await self.get_saved_chat_completion(input_pin, completion_key):
            return saved
        raise StreamCompletionUnconfirmed("The recovered OpenAI response has no verified local completion")

    async def recover_openai_text_response(
        self, target: str, checkpoint: Mapping[str, Any], *, request_schedule: RequestSchedule | None = None,
    ) -> tuple[str, ChatUsage]:
        """Retrieve a tool-free stored OpenAI reply and its usage without creating a conversation."""
        from .providers.openai_stored_response import StoredOpenAIResponse

        if checkpoint.get("version") != 1 or checkpoint.get("target") != Target.parse(target).spec():
            raise StreamCompletionUnconfirmed("The stored text response differs from its approved target")
        if checkpoint.get("scheduled") is True and request_schedule is None:
            raise RequestScheduleError("Recovering scheduled OpenAI text requires a provider slot")
        selected = self.preview_chat_target(replace(Target.parse(target), params={}).spec())
        provider = self._provider_manager.resolve_target(selected, autoprovision=False)
        self._require_stored_openai_route(True, provider, selected.instance, selected.model)
        operation = StoredOpenAIResponse(**checkpoint["operation"])
        destination = provider.chat_destination_for_model(selected.model)
        if (operation.destination, operation.requested_model) != (destination, selected.model):
            raise StreamCompletionUnconfirmed("The stored text response differs from its approved destination")
        session = ChatSession()
        details = ContextPreparationDetails(provider=provider.get_name(), model=selected.model)
        receipt = _CompletionReceipt(session.id)
        token = _completion_receipt.set(receipt)
        try:
            async with _resolved_slot(request_schedule, selected.instance, selected.model) if request_schedule else nullcontext():
                response = await provider.retrieve_stored_response(operation)
                text = "".join([part async for part in self._stream_response_wrapper_with_introspection(
                    response, provider, session, False, details, selected.model, stored_text=True,
                    instance=selected.instance, destination_revision=destination,
                )])
            return text, self._verified_openai_text_usage(receipt)
        finally:
            _completion_receipt.reset(token)
            self._transient_last_interaction_info_cache.pop(session.id, None)

    async def recover_card_native_completion(
        self, input_pin: SessionInputPin, completion_key: str, *, spend_guard,
        attempts: list[str], verify_reply: Callable[[SavedChatCompletion], Any],
        adopt_if: Callable[[SavedChatCompletion], bool] | None = None,
        settled_only: bool = False,
    ) -> SavedChatCompletion | None:
        """Settle and publish a verified card-priced stream from the host's private store.

        If adopt_if declines an unpublished reply, leave the draft and charge intact.
        Set settled_only to require an existing charge before publishing an unpublished reply.
        """
        prior = await self._session_manager.get_session_if_exists(input_pin.session_id)
        if saved := read_completion(prior, input_pin, completion_key):
            return saved
        retained = await spend_guard.read_card_native_completion(attempts)
        if retained is None:
            return None
        pending, settled = retained
        if settled_only and not settled:
            return None
        if (pending.get("version") != 1 or pending.get("pin") != asdict(input_pin)
                or pending.get("key") != completion_key or pending.get("attempt") not in attempts):
            raise SpendUnconfirmed("The pending native reply differs from its admitted input")
        session = restore_session(pending["delta"], prior, input_pin)
        reply = read_completion(session, input_pin, completion_key)
        attempt, quote, counts = pending["attempt"], pending["quote"], pending["usage"]
        if reply is None:
            raise SpendUnconfirmed("The pending native reply has no verified session seal")
        usage = reply.usage
        if (reply.spend_attempt_id != attempt or not reply.stream_finish_reason or not usage.destination_revision
                or (usage.adapter_provider, usage.configured_instance, usage.reported_model, usage.destination_revision)
                != (quote["provider"], quote["configured_instance"], quote["model"], pending["destination"])
                or counts != {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
                or not 0 <= counts["prompt_tokens"] <= quote["input_limit"]
                or not 0 <= counts["completion_tokens"] <= quote["output_limit"]):
            raise SpendUnconfirmed("The pending native reply differs from its route, token limits, or charge")
        if adopt_if is not None and not adopt_if(reply):
            return None
        verify_reply(reply)
        if not settled:
            await spend_guard.finish(attempt, usage=counts, model=quote["model"])
        await spend_guard.require_settled(attempt=attempt, model=quote["model"], quote=quote, **counts)
        if saved := await self._publish_recovered_completion(session, input_pin, completion_key):
            return saved
        await self._discard_pending_card_reply(spend_guard, attempt)
        return reply

    async def recover_openrouter_native_completion(
        self, input_pin: SessionInputPin, completion_key: str, *, quote: OpenRouterTextQuote,
        destination_revision: str, spend_guard, wait_for_accounting: bool = True,
        settled_only: bool = False,
        adopt_if: Callable[[SavedChatCompletion], bool] | None = None,
    ) -> SavedChatCompletion | None:
        """Publish a staged reply after verifying its charge.

        Hosts that pace their own recovery can ask for one accounting lookup.
        Set settled_only to recover from a stored charge without opening the provider.
        If adopt_if declines the unpublished reply, keep the draft intact.
        """
        saved = await self.get_saved_chat_completion(input_pin, completion_key)
        if saved is not None:
            return saved
        lookup = getattr(spend_guard, "read_openrouter_native_completion", None)
        if not callable(lookup):
            return None
        draft = await lookup(completion_key)
        if draft is None:
            return None
        pending, generation_id, receipt = draft
        quoted_route = quote.record()
        if (
            not quote.local_tools or quote.provider != "openrouter"
            or pending.get("pin") != asdict(input_pin) or pending.get("key") != completion_key
            or pending.get("destination") != destination_revision or pending.get("quote") != quoted_route
        ):
            raise SpendUnconfirmed("The pending OpenRouter reply differs from its admitted route or input")
        provider = None if settled_only else self.get_provider(quote.configured_instance)
        if provider is not None and (
            adapter_name(provider) != "openrouter" or provider.chat_destination_revision() != destination_revision
        ):
            raise SpendUnconfirmed("The pending OpenRouter reply differs from its admitted route or input")
        generation = pending["generation"]
        if receipt is None:
            if provider is None:
                return None
            if generation_fingerprint(generation_id) != generation:
                raise SpendUnconfirmed("The accounting lookup ID differs from the pending reply")
            try:
                charge = await provider.get_generation_usage(
                    generation_id, wait_for_record=wait_for_accounting,
                    **openrouter_lookup_options(spend_guard, completion_key),
                )
            except (ProviderError, TimeoutError) as exc:
                if isinstance(exc, ProviderError) and exc.status_code not in {404, 429}:
                    raise
                raise OpenRouterAccountingPending(
                    "OpenRouter accounting is pending for the saved native reply",
                    provider_error=exc if isinstance(exc, ProviderError) else None,
                ) from None
            receipt, _ = managed_charge_receipt(quoted_route, generation, charge)
            await spend_guard.finish(completion_key, usage=None, model=None, charge=charge)
        if "openrouter_cancelled" in receipt:
            raise SpendUnconfirmed("A cancelled OpenRouter generation cannot confirm a saved reply")
        await spend_guard.require_settled(
            attempt=completion_key, model=quote.model, quote=quoted_route, generation_sha256=generation,
            reported_fee_usd=receipt["reported_fee_usd"], **receipt["usage"],
        )
        prior = await self._session_manager.get_session_if_exists(input_pin.session_id)
        if saved := read_completion(prior, input_pin, completion_key):
            return saved
        session, tool_results = restore_payload(
            pending, prior, input_pin, completion_key, quote, destination_revision, receipt,
        )
        assistant = session.messages[-1]
        usage = assistant.metadata[PROVIDER_USAGE_METADATA]
        self._record_chat_interaction(
            session, quote.configured_instance if provider is None else provider.get_name(), quote.model,
            usage, usage["prompt_tokens"], usage["completion_tokens"],
            timestamp=assistant.timestamp,
        )
        seal_completion(
            session, input_pin, completion_key, "openrouter", stream_finish_reason=pending["finish_reason"],
            guarded=True, tool_results=tool_results,
            openrouter_spend=managed_spend_proof({**receipt, "attempt": completion_key}),
        )
        saved = read_completion(session, input_pin, completion_key)
        if saved is None:
            raise SpendUnconfirmed("The pending OpenRouter reply has no verified session seal")
        if adopt_if is not None and not adopt_if(saved):
            return None
        if published := await self._publish_recovered_completion(session, input_pin, completion_key):
            return published
        await self._discard_pending_openrouter_reply(spend_guard, completion_key)
        return saved

    async def delete_session(self, session_id: str) -> None:
        """
        Deletes a chat session.

        Args:
            session_id: The session ID to delete

        Raises:
            SessionNotFoundError: If the session doesn't exist
        """
        await self._session_manager.delete_session(session_id)
        # Also remove from transient caches if present
        self._transient_sessions_cache.pop(session_id, None)
        self._transient_last_interaction_info_cache.pop(session_id, None)

    async def create_session(
        self,
        session_id: str | None = None,
        name: str | None = None,
        system_message: str | None = None,
    ) -> ChatSession:
        """
        Creates a new chat session or loads an existing one.

        This method is the primary way for clients like llmchat to create
        new conversation sessions. If a session_id is provided and exists,
        it will be loaded; otherwise, a new session is created.

        Args:
            session_id: Optional ID for the session. If None, a new UUID is generated.
            name: Optional human-readable name for the session.
            system_message: Optional system message to initialize the session with.

        Returns:
            ChatSession: The created or loaded session object.

        Raises:
            SessionStorageError: If there's an error creating/loading the session.
        """
        session = await self._session_manager.load_or_create_session(
            session_id=session_id, system_message=system_message
        )

        # Set the name if provided
        if name and session.name != name:
            session.name = name
            # Save the session to persist the name
            await self._session_manager.save_session(session)

        logger.info(f"Session created/loaded: {session.id} (name: {session.name})")
        return session

    async def update_session_name(self, session_id: str, new_name: str) -> None:
        """
        Updates the name of a chat session.

        Args:
            session_id: The session ID to update
            new_name: The new name for the session

        Raises:
            SessionNotFoundError: If the session doesn't exist
        """
        await self._session_manager.update_session_name(session_id, new_name)

    # ==============================================================================
    # Session Fork, Clone, and Message Operations (Phase 3)
    # ==============================================================================

    async def fork_session(
        self,
        session_id: str,
        *,
        new_name: str | None = None,
        from_message_id: str | None = None,
        message_ids: list[str] | None = None,
        message_range: tuple[int, int] | None = None,
        include_context_items: bool = True,
        system_message: str | None = None,
        metadata: dict[str, Any] | None = None,
        feedback_messages: list[Message] | None = None,
        destination_id: str | None = None,
    ) -> str:
        """
        Fork a session to create an independent copy with selected messages.

        Fork creates a new session with selected messages from the source.
        The forked session is completely independent - changes to either
        session do not affect the other.

        A caller can supply a settled native tool group in `feedback_messages`.
        The fork then includes the matching results before the next user message.
        Validation happens before creating the copy. The source retains its own
        original request until its caller settles it.

        Fork modes (mutually exclusive, checked in order of priority):
        1. message_ids: Include only these specific messages
        2. message_range: Include messages in index range (0-based, inclusive)
        3. from_message_id: Include this message and all subsequent messages
        4. None of above: Full fork (all messages)

        Args:
            session_id: Source session to fork from
            new_name: Name for the new session. If None, generates name
                     like "source_name_fork_20260120_143052"
            from_message_id: Fork from this message onwards (inclusive)
            message_ids: List of specific message IDs to include
            message_range: Tuple of (start_index, end_index), 0-based inclusive
            include_context_items: Whether to copy workspace items to fork
            system_message: Replace inherited system messages with this instruction.
                An empty string strips inherited system messages. None preserves them.
            metadata: Additional metadata to add to forked session
            destination_id: Optional canonical UUID reserved by the caller. The
                caller must serialize use of this destination and can inspect it
                after interruption. An existing session cannot be replaced.

        Returns:
            ID of the newly created session

        Example:
            # Full fork
            new_id = await llm.fork_session("session_123")

            # Fork from a specific point
            new_id = await llm.fork_session(
                "session_123",
                from_message_id="msg_005",
                new_name="divergent_exploration"
            )

            # Fork specific messages
            new_id = await llm.fork_session(
                "session_123",
                message_ids=["msg_001", "msg_003", "msg_005"],
                new_name="selected_messages"
            )

            # Fork a range
            new_id = await llm.fork_session(
                "session_123",
                message_range=(2, 7),  # Messages at indices 2-7
                new_name="conversation_segment"
            )

        Raises:
            SessionNotFoundError: If source session doesn't exist
            ValueError: If specified message IDs or range are invalid
        """
        from datetime import datetime as dt

        if destination_id is not None:
            if str(uuid.UUID(destination_id)) != destination_id:
                raise ValueError("Fork destination must be a canonical UUID")
            if await self._session_manager.get_session_if_exists(destination_id) is not None:
                raise ValueError("Fork destination already exists")

        # Get source session
        source_session = await self._session_manager.get_session(session_id)
        if not source_session:
            raise SessionNotFoundError(f"Session not found: {session_id}")

        # Determine which messages to include (sorted by timestamp)
        source_messages = sorted(source_session.messages, key=lambda m: m.timestamp)

        if message_ids is not None:
            # Mode 1: Specific message IDs
            id_set = set(message_ids)
            messages_to_copy = [m for m in source_messages if m.id in id_set]

            if len(messages_to_copy) != len(message_ids):
                found_ids = {m.id for m in messages_to_copy}
                missing = id_set - found_ids
                raise ValueError(f"Message IDs not found: {missing}")

            fork_type = "specific_messages"

        elif message_range:
            # Mode 2: Index range (0-based, inclusive)
            start_idx, end_idx = message_range
            if start_idx < 0 or end_idx >= len(source_messages) or start_idx > end_idx:
                raise ValueError(
                    f"Invalid range ({start_idx}, {end_idx}) for session with "
                    f"{len(source_messages)} messages"
                )

            messages_to_copy = source_messages[start_idx : end_idx + 1]
            fork_type = "range"

        elif from_message_id:
            # Mode 3: From message onwards
            found_idx = None
            for i, msg in enumerate(source_messages):
                if msg.id == from_message_id:
                    found_idx = i
                    break

            if found_idx is None:
                raise ValueError(f"Message not found: {from_message_id}")

            messages_to_copy = source_messages[found_idx:]
            fork_type = "from_message"

        else:
            # Mode 4: Full fork
            messages_to_copy = source_messages
            fork_type = "full"

        if system_message is not None:
            messages_to_copy = [msg for msg in messages_to_copy if msg.role != Role.SYSTEM]

        if feedback_messages is not None:
            from .context.messages import sanitize_tool_message_pairs

            if not feedback_messages:
                raise ValueError("A feedback fork requires tool results")
            echo = feedback_messages[0].role == Role.ASSISTANT
            replies = feedback_messages[1:] if echo else feedback_messages
            if not replies or any(m.role != Role.TOOL for m in replies):
                raise ValueError("A feedback fork requires one group of tool results")
            if echo:
                if not feedback_messages[0].tool_calls:
                    raise ValueError("A feedback echo requires native tool calls")
                reconcile_feedback([feedback_messages[0]], replies)
            appended = reconcile_feedback(messages_to_copy, feedback_messages)
            group = [*messages_to_copy, *appended]
            if sanitize_tool_message_pairs(group) != group:
                raise ValueError("A feedback fork requires a complete native tool group")
            if messages_to_copy and any(m.timestamp < messages_to_copy[-1].timestamp for m in appended):
                raise ValueError("Feedback predates the selected history")
            if any(left.timestamp > right.timestamp for left, right in zip(appended, appended[1:])):
                raise ValueError("Feedback is out of timestamp order")
            messages_to_copy = group

        # Generate name if not provided
        if not new_name:
            timestamp = dt.now().strftime("%Y%m%d_%H%M%S")
            source_name = source_session.name or "session"
            new_name = f"{source_name}_fork_{timestamp}"

        # Create fork metadata
        fork_metadata: dict[str, Any] = {
            "forked_from": session_id,
            "forked_at": dt.now(UTC).isoformat(),
            "fork_type": fork_type,
            "source_message_count": len(source_messages),
            "forked_message_count": len(messages_to_copy),
        }

        if from_message_id:
            fork_metadata["fork_point_message_id"] = from_message_id
        if message_range:
            fork_metadata["fork_range"] = list(message_range)

        if metadata:
            fork_metadata.update(metadata)

        # A reserved destination is published only after the copy is complete.
        if destination_id is None:
            new_session = await self.create_session(name=new_name)
        else:
            new_session = ChatSession(id=destination_id, name=new_name)
        new_session.metadata = fork_metadata

        if system_message:
            instruction = Message(session_id=new_session.id, role=Role.SYSTEM, content=system_message)
            if messages_to_copy:
                # Keep the instruction first even for consumers sorting by timestamp.
                instruction.timestamp = messages_to_copy[0].timestamp
            new_session.messages.append(instruction)

        # Copy messages with new IDs
        for msg in messages_to_copy:
            new_message = msg.model_copy(
                deep=True, update={"id": str(uuid.uuid4()), "session_id": new_session.id}
            )
            new_session.messages.append(new_message)

        # Copy context items if requested
        if include_context_items and source_session.context_items:
            for item in source_session.context_items:
                new_item = ContextItem(
                    id=str(uuid.uuid4()),  # New ID for independence
                    type=item.type,
                    source_id=item.source_id,
                    content=item.content,
                    tokens=item.tokens,
                    original_tokens=item.original_tokens,
                    is_truncated=item.is_truncated,
                    metadata=item.metadata.copy() if item.metadata else {},
                    timestamp=item.timestamp,
                )
                new_session.context_items.append(new_item)

        # Save the forked session
        await self._session_manager.save_session(new_session)

        logger.info(
            f"Forked session {session_id} to {new_session.id} "
            f"({len(messages_to_copy)} messages, type: {fork_type})"
        )

        return new_session.id

    async def clone_session(
        self,
        session_id: str,
        new_name: str | None = None,
        *,
        include_messages: bool = True,
        include_context_items: bool = True,
    ) -> str:
        """
        Clone a session (full copy with new ID).

        Unlike fork, clone is always a complete copy. The main difference
        from fork is semantic - clone implies an exact duplicate, while
        fork implies divergence.

        Args:
            session_id: Source session to clone
            new_name: Name for cloned session (uses "source_clone" if None)
            include_messages: If False, creates empty session with same metadata
            include_context_items: Whether to copy workspace items

        Returns:
            ID of cloned session

        Example:
            # Full clone
            clone_id = await llm.clone_session("session_123")

            # Clone settings only (no messages)
            clone_id = await llm.clone_session(
                "session_123",
                include_messages=False
            )
        """
        from datetime import datetime as dt

        # Get source session
        source_session = await self._session_manager.get_session(session_id)
        if not source_session:
            raise SessionNotFoundError(f"Session not found: {session_id}")

        # Generate name if not provided
        if not new_name:
            timestamp = dt.now().strftime("%Y%m%d_%H%M%S")
            source_name = source_session.name or "session"
            new_name = f"{source_name}_clone_{timestamp}"

        # Create clone metadata
        clone_metadata: dict[str, Any] = {
            "cloned_from": session_id,
            "cloned_at": dt.now(UTC).isoformat(),
            "messages_included": include_messages,
            "context_items_included": include_context_items,
        }

        # Preserve source metadata with prefix
        if source_session.metadata:
            for key, value in source_session.metadata.items():
                if key not in ("cloned_from", "cloned_at"):
                    clone_metadata[f"source_{key}"] = value

        # Create new session
        new_session = await self.create_session(name=new_name)
        new_session.metadata = clone_metadata

        # Copy messages if requested
        if include_messages:
            for msg in source_session.messages:
                new_message = msg.model_copy(
                    deep=True, update={"id": str(uuid.uuid4()), "session_id": new_session.id}
                )
                new_session.messages.append(new_message)

        # Copy context items if requested
        if include_context_items and source_session.context_items:
            for item in source_session.context_items:
                new_item = ContextItem(
                    id=str(uuid.uuid4()),
                    type=item.type,
                    source_id=item.source_id,
                    content=item.content,
                    tokens=item.tokens,
                    original_tokens=item.original_tokens,
                    is_truncated=item.is_truncated,
                    metadata=item.metadata.copy() if item.metadata else {},
                    timestamp=item.timestamp,
                )
                new_session.context_items.append(new_item)

        # Save the cloned session
        await self._session_manager.save_session(new_session)

        logger.info(
            f"Cloned session {session_id} to {new_session.id} "
            f"(messages: {include_messages}, context: {include_context_items})"
        )

        return new_session.id

    async def delete_messages(
        self,
        session_id: str,
        message_ids: list[str],
    ) -> int:
        """
        Delete specific messages from a session.

        Args:
            session_id: Session containing the messages
            message_ids: List of message IDs to delete

        Returns:
            Number of messages actually deleted

        Raises:
            SessionNotFoundError: If session doesn't exist
        """
        session = await self._session_manager.get_session(session_id)
        if not session:
            raise SessionNotFoundError(f"Session not found: {session_id}")

        id_set = set(message_ids)
        original_count = len(session.messages)

        session.messages = [m for m in session.messages if m.id not in id_set]

        deleted_count = original_count - len(session.messages)

        if deleted_count > 0:
            session.updated_at = datetime.now(UTC)
            await self._session_manager.save_session(session)
            logger.info(f"Deleted {deleted_count} messages from session {session_id}")

        return deleted_count

    async def copy_messages_to_session(
        self,
        source_session_id: str,
        target_session_id: str,
        message_ids: list[str],
        *,
        preserve_timestamps: bool = True,
    ) -> list[str]:
        """
        Copy specific messages from one session to another.

        Args:
            source_session_id: Session to copy from
            target_session_id: Session to copy to
            message_ids: IDs of messages to copy
            preserve_timestamps: If True, keep original timestamps; otherwise use current time

        Returns:
            List of new message IDs created in target session

        Raises:
            SessionNotFoundError: If either session doesn't exist
            ValueError: If any message_ids are not found
        """
        from datetime import datetime as dt

        # Get source and target sessions
        source_session = await self._session_manager.get_session(source_session_id)
        if not source_session:
            raise SessionNotFoundError(f"Source session not found: {source_session_id}")

        target_session = await self._session_manager.get_session(target_session_id)
        if not target_session:
            raise SessionNotFoundError(f"Target session not found: {target_session_id}")

        # Find messages to copy
        id_set = set(message_ids)
        messages_to_copy = [m for m in source_session.messages if m.id in id_set]

        if len(messages_to_copy) != len(message_ids):
            found_ids = {m.id for m in messages_to_copy}
            missing = id_set - found_ids
            raise ValueError(f"Message IDs not found in source session: {missing}")

        # Copy messages with new IDs
        new_ids: list[str] = []
        for msg in messages_to_copy:
            new_id = str(uuid.uuid4())
            new_message = msg.model_copy(
                deep=True,
                update={
                    "id": new_id,
                    "session_id": target_session_id,
                    "timestamp": msg.timestamp if preserve_timestamps else dt.now(UTC),
                },
            )
            new_message.metadata.update(
                copied_from_session=source_session_id, copied_from_message=msg.id
            )
            target_session.messages.append(new_message)
            new_ids.append(new_id)

        # Sort messages by timestamp
        target_session.messages.sort(key=lambda m: m.timestamp)
        target_session.updated_at = dt.now(UTC)

        await self._session_manager.save_session(target_session)

        logger.info(
            f"Copied {len(new_ids)} messages from session {source_session_id} "
            f"to session {target_session_id}"
        )

        return new_ids

    async def get_messages_by_range(
        self,
        session_id: str,
        start_index: int,
        end_index: int,
    ) -> list[Message]:
        """
        Get messages from a session by index range.

        Messages are sorted by timestamp before indexing.

        Args:
            session_id: Session to get messages from
            start_index: Start index (0-based, inclusive)
            end_index: End index (0-based, inclusive)

        Returns:
            List of Message objects in the range

        Raises:
            SessionNotFoundError: If session doesn't exist
            ValueError: If range is invalid
        """
        session = await self._session_manager.get_session(session_id)
        if not session:
            raise SessionNotFoundError(f"Session not found: {session_id}")

        messages = sorted(session.messages, key=lambda m: m.timestamp)
        msg_count = len(messages)

        if start_index < 0:
            raise ValueError(f"start_index must be >= 0, got {start_index}")
        if end_index < start_index:
            raise ValueError(f"end_index ({end_index}) must be >= start_index ({start_index})")
        if start_index >= msg_count:
            raise ValueError(
                f"start_index ({start_index}) out of range for session with {msg_count} messages"
            )

        # Clamp end_index to valid range
        end_index = min(end_index, msg_count - 1)

        return messages[start_index : end_index + 1]

    # ==============================================================================
    # Context Item Management (Session Workspace)
    # ==============================================================================

    async def add_context_item(
        self,
        session_id: str,
        content: str,
        item_type: ContextItemType = ContextItemType.USER_TEXT,
        source_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Adds a context item to a session's workspace.

        Args:
            session_id: The session to add the item to
            content: The content of the context item
            item_type: The type of context item
            source_id: Optional source identifier
            metadata: Optional metadata dictionary

        Returns:
            The ID of the created context item

        Raises:
            SessionNotFoundError: If the session doesn't exist
        """
        session = await self.get_session(session_id)

        item = ContextItem(
            id=str(uuid.uuid4()),
            type=item_type,
            content=content,
            source_id=source_id,
            metadata=metadata or {},
        )

        session.context_items.append(item)
        await self._session_manager.save_session(session)

        return item.id

    async def get_context_item(self, session_id: str, item_id: str) -> ContextItem | None:
        """
        Retrieves a specific context item from a session's workspace.

        Args:
            session_id: The session ID
            item_id: The context item ID

        Returns:
            ContextItem if found, None otherwise
        """
        session = await self.get_session(session_id)
        return next((item for item in session.context_items if item.id == item_id), None)

    async def remove_context_item(self, session_id: str, item_id: str) -> bool:
        """
        Removes a context item from a session's workspace.

        Args:
            session_id: The session ID
            item_id: The context item ID to remove

        Returns:
            True if item was found and removed, False otherwise
        """
        session = await self.get_session(session_id)
        original_count = len(session.context_items)
        session.context_items = [item for item in session.context_items if item.id != item_id]

        if len(session.context_items) < original_count:
            await self._session_manager.save_session(session)
            return True
        return False

    # ==============================================================================
    # Vector Store / RAG Methods
    # ==============================================================================

    async def add_documents_to_vector_store(
        self, documents: list[dict[str, Any]], collection_name: str | None = None
    ) -> list[str]:
        """
        Adds documents to the vector store for RAG.

        This method handles the full pipeline:
        1. Generates embeddings for document content via EmbeddingManager
        2. Stores documents with embeddings in the vector store

        Args:
            documents: List of document dictionaries with 'content' and optional 'metadata'
            collection_name: Optional collection name (uses default if not specified)

        Returns:
            List of document IDs that were added

        Raises:
            VectorStorageError: If document addition fails
            EmbeddingError: If embedding generation fails
        """
        import uuid

        from .models import ContextDocument

        if not documents:
            return []

        # Get the vector storage backend
        vector_storage = self._storage_manager.vector_storage

        # Extract content for batch embedding
        contents = [doc.get("content", "") for doc in documents]

        # Generate embeddings in batch for better performance
        # NOTE: EmbeddingManager uses generate_embedding/generate_embeddings, NOT get_embedding
        embeddings = await self._embedding_manager.generate_embeddings(contents)

        # Get the default embedding model identifier for metadata
        default_embedding_model = self.config.get("llmcore.default_embedding_model", "unknown")

        # Prepare ContextDocument objects with embeddings
        context_docs: list[ContextDocument] = []

        for i, doc in enumerate(documents):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            doc_id = doc.get("id", str(uuid.uuid4()))
            embedding = embeddings[i]

            # Add embedding metadata
            embedding_metadata = metadata.copy()
            # Parse provider from model identifier (format: "provider:model_name" or just "model_name")
            if ":" in default_embedding_model:
                provider_name = default_embedding_model.split(":")[0]
                model_name = default_embedding_model.split(":", 1)[1]
            else:
                provider_name = "sentence-transformers"  # Default provider
                model_name = default_embedding_model

            embedding_metadata["embedding_model_provider"] = provider_name
            embedding_metadata["embedding_model_name"] = model_name
            embedding_metadata["embedding_dimension"] = len(embedding)

            context_doc = ContextDocument(
                id=doc_id,
                content=content,
                embedding=embedding,
                metadata=embedding_metadata,
            )
            context_docs.append(context_doc)

        # Add documents to vector storage
        return await vector_storage.add_documents(context_docs, collection_name)

    async def search_vector_store(
        self,
        query: str,
        k: int = 5,
        collection_name: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[ContextDocument]:
        """
        Searches the vector store for relevant documents.

        Args:
            query: The search query
            k: Number of results to return
            collection_name: Optional collection name
            metadata_filter: Optional metadata filter

        Returns:
            List of relevant ContextDocument objects

        Raises:
            VectorStorageError: If search fails
        """
        return await self._embedding_manager.search(query, k, collection_name, metadata_filter)

    async def list_vector_collections(self) -> list[str]:
        """
        Lists all available vector store collections.

        Returns:
            List of collection names
        """
        vector_storage = self._storage_manager.vector_storage
        # Check for both method names for backend compatibility
        # ChromaDB uses list_collections(), pgvector uses list_collection_names()
        if hasattr(vector_storage, "list_collections"):
            return await vector_storage.list_collections()
        elif hasattr(vector_storage, "list_collection_names"):
            return await vector_storage.list_collection_names()
        return []

    async def list_rag_collections(self) -> list[str]:
        """
        Lists all available RAG collections.

        This is an alias for list_vector_collections() providing backward
        compatibility for llmchat RAG commands.

        Returns:
            List of collection names
        """
        return await self.list_vector_collections()

    async def get_rag_collection_info(self, collection_name: str) -> dict[str, Any] | None:
        """
        Get detailed information about a RAG collection.

        Args:
            collection_name: Name of the collection

        Returns:
            Dict with collection info (name, count, embedding_dimension, metadata)
            or None if collection doesn't exist.

            Normalized fields:
            - name: Collection name
            - count: Number of documents
            - embedding_dimension: Vector dimension
            - metadata: Additional metadata dict

        Raises:
            VectorStorageError: If info retrieval fails
        """
        vector_storage = self._storage_manager.vector_storage
        if not hasattr(vector_storage, "get_collection_info"):
            return None

        result = await vector_storage.get_collection_info(collection_name)
        if result is None:
            return None

        # Normalize result to consistent dict format
        # pgvector returns CollectionInfo dataclass, ChromaDB returns dict
        if hasattr(result, "to_dict"):
            # pgvector CollectionInfo has to_dict()
            info_dict = result.to_dict()
            # Normalize field names to match ChromaDB format
            return {
                "name": info_dict.get("name", collection_name),
                "count": info_dict.get("document_count", 0),
                "embedding_dimension": info_dict.get("vector_dimension"),
                "metadata": info_dict.get("metadata", {}),
                # Preserve additional pgvector fields
                "embedding_model": info_dict.get("embedding_model_name"),
                "embedding_model_provider": info_dict.get("embedding_model_provider"),
                "description": info_dict.get("description"),
                "created_at": info_dict.get("created_at"),
            }
        elif isinstance(result, dict):
            # ChromaDB already returns dict with correct field names
            return result
        else:
            # Fallback: try to extract attributes
            return {
                "name": getattr(result, "name", collection_name),
                "count": getattr(result, "document_count", getattr(result, "count", 0)),
                "embedding_dimension": getattr(
                    result, "vector_dimension", getattr(result, "embedding_dimension", None)
                ),
                "metadata": getattr(result, "metadata", {}),
            }

    async def delete_rag_collection(self, collection_name: str, force: bool = False) -> bool:
        """
        Delete a RAG collection from the vector store.

        Args:
            collection_name: Name of collection to delete
            force: If False, raises error if collection has documents.
                   If True, deletes regardless of content.

        Returns:
            True if deleted successfully

        Raises:
            VectorStorageError: If collection not found or has documents (when force=False)
        """
        vector_storage = self._storage_manager.vector_storage
        if hasattr(vector_storage, "delete_collection"):
            return await vector_storage.delete_collection(collection_name, force)
        raise VectorStorageError("Vector storage does not support collection deletion")

    # ==============================================================================
    # Context Preset Management
    # ==============================================================================

    async def save_context_preset(self, preset: ContextPreset) -> None:
        """
        Saves a context preset for later use.

        Args:
            preset: The ContextPreset object to save

        Raises:
            StorageError: If save fails
        """
        session_storage = self._storage_manager.session_storage
        await session_storage.save_context_preset(preset)

    async def get_context_preset(self, preset_name: str) -> ContextPreset | None:
        """
        Retrieves a context preset by name.

        Args:
            preset_name: The name of the preset to retrieve

        Returns:
            ContextPreset if found, None otherwise
        """
        session_storage = self._storage_manager.session_storage
        return await session_storage.get_context_preset(preset_name)

    async def list_context_presets(self) -> list[dict[str, Any]]:
        """
        Lists all available context presets.

        Returns:
            List of preset metadata dictionaries
        """
        session_storage = self._storage_manager.session_storage
        return await session_storage.list_context_presets()

    async def delete_context_preset(self, preset_name: str) -> bool:
        """
        Deletes a context preset.

        Args:
            preset_name: The name of the preset to delete

        Returns:
            True if deleted, False if not found
        """
        session_storage = self._storage_manager.session_storage
        return await session_storage.delete_context_preset(preset_name)

    # ==========================================================================
    # Model Card Library Methods
    # ==========================================================================

    def _bound_model_cards(self):
        from pathlib import Path

        from .model_cards import ModelCardRegistry, get_model_card_registry

        config = getattr(self, "config", None)
        path = config.get("model_cards.user_cards_path") if config is not None else None
        if not path:
            return get_model_card_registry()
        path = Path(path).expanduser().resolve()
        if path == ModelCardRegistry.get_default_user_path().resolve():
            return get_model_card_registry()
        saved = getattr(self, "_scoped_card_catalog", None)
        if saved is None or saved[0] != path:
            saved = (path, ModelCardRegistry.for_user_path(path))
            self._scoped_card_catalog = saved
        return saved[1]

    def get_chat_model_card(self, provider: BaseProvider, model: str) -> Optional["ModelCard"]:
        """Find an instance-local card first, then shared model metadata."""
        return find_chat_model_card(provider, model, self.get_model_card)

    def get_chat_tariff_card(self, provider: BaseProvider, model: str) -> Optional["ModelCard"]:
        """Resolve a card eligible to quote the selected endpoint's tariff."""
        card = self.get_chat_model_card(provider, model)
        if card is not None and card.provider in (provider.get_name(), adapter_name(provider)):
            return card
        return None

    def list_chat_model_cards(self, provider: BaseProvider) -> list["ModelCardSummary"]:
        """List locally known models for one instance, retaining its overrides."""
        merged = {
            card.model_id: card
            for namespace in reversed(chat_model_card_namespaces(provider))
            for card in self.list_model_cards(provider_name=namespace)
        }
        return list(merged.values())

    def get_model_card(
        self,
        provider_name: str,
        model_id: str,
    ) -> Optional["ModelCard"]:
        """
        Get model card for a specific model.

        Lookup order:
        1. User override (the client's ``model_cards.user_cards_path``)
        2. Built-in cards (llmcore/model_cards/default_cards/)
        3. None if not found

        Args:
            provider_name: Provider name (e.g., "openai", "anthropic")
            model_id: Model identifier or alias

        Returns:
            ModelCard if found, None otherwise

        Example:
            >>> card = llm.get_model_card("openai", "gpt-4o")
            >>> if card:
            ...     print(f"Context: {card.get_context_length()}")
            ...     print(f"Supports vision: {card.capabilities.vision}")
        """
        registry = self._bound_model_cards()
        return registry.get(provider_name, model_id)

    def list_model_cards(
        self,
        provider_name: str | None = None,
        model_type: str | None = None,
        tags: list[str] | None = None,
        status: str | None = None,
    ) -> list["ModelCardSummary"]:
        """
        List available model cards with optional filtering.

        Args:
            provider_name: Filter by provider (None for all)
            model_type: Filter by type ("chat", "embedding", etc.)
            tags: Filter by tags (any match)
            status: Filter by status ("active", "deprecated", etc.)

        Returns:
            List of ModelCardSummary objects

        Example:
            >>> # List all chat models
            >>> cards = llm.list_model_cards(model_type="chat")
            >>>
            >>> # List all OpenAI models
            >>> cards = llm.list_model_cards(provider_name="openai")
            >>>
            >>> # List models with specific tags
            >>> cards = llm.list_model_cards(tags=["reasoning", "vision"])
        """
        from .model_cards import ModelType

        registry = self._bound_model_cards()

        mt = None
        if model_type:
            try:
                mt = ModelType(model_type)
            except ValueError:
                logger.warning(f"Unknown model type: {model_type}")

        return registry.list_cards(
            provider=provider_name,
            model_type=mt,
            tags=tags,
            status=status,
        )

    def get_model_context_length(
        self,
        provider_name: str,
        model_id: str,
        *,
        fallback_to_provider: bool = True,
    ) -> int | None:
        """
        Get context length for a model.

        Lookup order:
        1. Model card (if available)
        2. Provider's get_max_context_length() (if fallback_to_provider=True)
        3. Default (4096)

        A provider asked about a model nothing describes answers with its own
        default, and step 3 is a default too. Those are assumptions, not
        limits read from anywhere, and this method cannot tell you that you
        got one. :meth:`get_model_context_length_info` returns the number with
        its source. A warning is logged the first time an assumed number is
        returned for a model.

        Args:
            provider_name: Provider name
            model_id: Model identifier
            fallback_to_provider: Query provider if not in card

        Returns:
            Maximum input context length in tokens. ``None`` for a model whose
            card says it has no token window (image, audio and video models).

        Example:
            >>> context_len = llm.get_model_context_length("openai", "gpt-4o")
            >>> print(f"Max context: {context_len:,} tokens")
        """
        return self._context_length_info(
            provider_name, model_id, fallback_to_provider=fallback_to_provider
        ).tokens

    def get_model_context_length_info(
        self,
        provider_name: str,
        model_id: str,
        *,
        fallback_to_provider: bool = True,
    ) -> ContextLengthInfo:
        """
        Get a model's context window together with where the number came from.

        The lookup is the one :meth:`get_model_context_length` does. ``source``
        on the result is ``"model_card"``, ``"provider"`` or ``"default"``.
        With ``"default"`` nothing describes the model: ``tokens`` is the
        number the provider assumes for a model it does not know (4096 when no
        provider could be asked), ``is_known`` is false and ``detail`` says
        what was tried. Check it before you size a prompt against the number.

        Args:
            provider_name: Provider name
            model_id: Model identifier
            fallback_to_provider: Query provider if not in card

        Returns:
            A ``ContextLengthInfo`` with ``tokens``, ``source`` and ``detail``.

        Example:
            >>> info = llm.get_model_context_length_info("openai", "gpt-5.4-mini")
            >>> info.tokens, info.source, info.is_known
            (272000, 'model_card', True)
        """
        return self._context_length_info(
            provider_name, model_id, fallback_to_provider=fallback_to_provider
        )

    def _context_length_info(
        self,
        provider_name: str,
        model_id: str,
        *,
        fallback_to_provider: bool = True,
        warn: bool = True,
    ) -> ContextLengthInfo:
        """The lookup behind the two public methods; ``warn=False`` for listings."""
        card = self.get_model_card(provider_name, model_id)
        if card:
            return ContextLengthInfo(tokens=card.get_context_length(), source="model_card")

        tokens = _ASSUMED_CONTEXT_LENGTH
        detail = "no model card"
        if fallback_to_provider:
            try:
                provider = self._provider_manager.get_provider(provider_name)
                describe = getattr(provider, "describe_max_context_length", None)
                if callable(describe):
                    answer, known = describe(model_id)
                else:
                    answer, known = provider.get_max_context_length(model_id), True
            except Exception as exc:
                detail = f"no model card, and provider '{provider_name}' could not say: {exc}"
            else:
                if known:
                    return ContextLengthInfo(tokens=answer, source="provider")
                tokens = answer
                detail = f"no model card, and provider '{provider_name}' does not know the model"

        if warn:
            self._report_assumed_context(provider_name, model_id, tokens, detail)
        return ContextLengthInfo(tokens=tokens, source="default", detail=detail)

    def _report_assumed_context(
        self, provider_name: str, model_id: str, tokens: int, detail: str
    ) -> None:
        """Log, once for each model, that its context window is an assumption."""
        if (provider_name, model_id) in self._unknown_context_reported:
            return
        self._unknown_context_reported.add((provider_name, model_id))
        logger.warning(
            "The context window of %s:%s is not known (%s). Assuming %d tokens; "
            "add a model card to state the real limit.",
            provider_name,
            model_id,
            detail,
            tokens,
        )

    def _context_window_source(self, provider: Any, model: str, window: int) -> str | None:
        """Where the window a prompt was sized against came from.

        ``"model_card"``, ``"provider"`` or ``"default"``; ``None`` when it
        cannot be worked out. Introspection only: it never fails a call.
        """
        try:
            name = provider.get_name()
            measured = getattr(type(provider), "get_context_window_evidence", None)
            evidence = measured(provider, model) if measured is not None else None
            if isinstance(evidence, ContextWindowEvidence) and evidence.tokens == window:
                source = {
                    "model_card": "model_card", "default_fallback": "default", "configured_fallback": "default",
                }.get(evidence.source, "provider")
            else:
                card = self.get_model_card(name, model)
                if card is not None and card.get_context_length() == window:
                    source = "model_card"
                else:
                    describe = getattr(provider, "describe_max_context_length", None)
                    answer, known = describe(model) if callable(describe) else (window, True)
                    assumed = known is False and answer == window
                    source = "default" if assumed else "provider"
            if source == "default":
                self._report_assumed_context(
                    name,
                    model,
                    window,
                    f"no model card, and provider '{name}' does not know the model",
                )
            return source
        except Exception:
            return None

    def get_model_pricing(
        self,
        provider_name: str,
        model_id: str,
    ) -> dict[str, Any] | None:
        """
        Get pricing information for a model.

        Args:
            provider_name: Provider name
            model_id: Model identifier

        Returns:
            Dict with pricing info or None if not available

        Example:
            >>> pricing = llm.get_model_pricing("openai", "gpt-4o")
            >>> if pricing:
            ...     print(f"Input: ${pricing['input']}/1M tokens")
            ...     print(f"Output: ${pricing['output']}/1M tokens")
        """
        registry = self._bound_model_cards()
        return registry.get_pricing(provider_name, model_id)

    def estimate_model_cost(
        self,
        provider_name: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> float | None:
        """
        Estimate cost for a given token usage.

        Args:
            provider_name: Provider name
            model_id: Model identifier
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            cached_tokens: Number of cached input tokens (subset of input)

        Returns:
            Estimated cost in USD, or None if pricing not available

        Example:
            >>> cost = llm.estimate_model_cost(
            ...     "openai", "gpt-4o",
            ...     input_tokens=10000,
            ...     output_tokens=2000
            ... )
            >>> if cost:
            ...     print(f"Estimated cost: ${cost:.4f}")
        """
        card = self.get_model_card(provider_name, model_id)
        if card:
            return card.estimate_cost(input_tokens, output_tokens, cached_tokens)
        return None

    def save_model_card(
        self,
        card: "ModelCard",
        *,
        user_override: bool = True,
    ) -> pathlib.Path:
        """
        Save a model card to disk.

        Args:
            card: ModelCard to save
            user_override: If True, save to user directory; else to package

        Returns:
            Path where the card was saved

        Example:
            >>> from llmcore.model_cards import ModelCard, ModelContext
            >>> card = ModelCard(
            ...     model_id="my-custom-model",
            ...     provider="ollama",
            ...     model_type="chat",
            ...     context=ModelContext(max_input_tokens=8192),
            ... )
            >>> path = llm.save_model_card(card)
            >>> print(f"Saved to: {path}")
        """
        registry = self._bound_model_cards()
        return registry.save_card(card, user_override=user_override)

    def get_model_card_providers(self) -> list[str]:
        """
        Get list of providers that have model cards registered.

        Returns:
            List of provider names

        Example:
            >>> providers = llm.get_model_card_providers()
            >>> print("Available providers:", providers)
        """
        registry = self._bound_model_cards()
        return registry.get_providers()

    def get_models_for_provider(self, provider_name: str) -> list[str]:
        """
        Get list of model IDs available for a specific provider.

        This method queries the model card registry to retrieve all registered
        models for the given provider.

        Args:
            provider_name: Name of the provider (e.g., "openai", "anthropic")

        Returns:
            List of model IDs for the provider, empty list if provider not found

        Example:
            >>> models = llm.get_models_for_provider("openai")
            >>> print("OpenAI models:", models)
            ['gpt-4o', 'gpt-4o-mini', 'gpt-4-turbo', ...]
        """
        registry = self._bound_model_cards()
        return registry.get_models_for_provider(provider_name)

    def get_model_card_registry_stats(self) -> dict[str, Any]:
        """
        Get statistics about the model card registry.

        Returns:
            Dict with registry statistics including:
            - total_cards: Total number of loaded cards
            - providers: Number of providers
            - aliases: Number of registered aliases
            - cards_by_provider: Breakdown by provider

        Example:
            >>> stats = llm.get_model_card_registry_stats()
            >>> print(f"Loaded {stats['total_cards']} model cards")
        """
        registry = self._bound_model_cards()
        return registry.stats()

    # ==========================================================================
    # Phase 1: Enhanced Model Management Methods
    # ==========================================================================

    async def get_provider_model_details(
        self,
        provider_name: str | None = None,
        *,
        fetch_remote: bool = False,
        include_embeddings: bool = True,
    ) -> dict[str, list[ModelDetails]]:
        """
        Get detailed model information for one or all providers.

        This is the primary method for model discovery. It aggregates information
        from multiple sources:
        1. Model card registry (authoritative metadata)
        2. Provider APIs (for Ollama local, OpenAI list, etc.)
        3. Configuration (user-specified models)

        Args:
            provider_name: Specific provider to query, or None for all loaded providers
            fetch_remote: If True, query provider APIs for latest data
                         - Ollama: Always queries local API (ignores this flag)
                         - OpenAI: Calls models.list() API
                         - Anthropic: Returns static list (no list API)
                         - Google: Calls list_models() API
            include_embeddings: Include embedding models in results

        Returns:
            Dict mapping provider names to lists of ModelDetails

        Example:
            >>> # Get all models for current provider
            >>> models = await llm.get_provider_model_details("ollama")
            >>> for model in models["ollama"]:
            ...     print(f"{model.id}: {model.context_length} tokens")
            >>>
            >>> # Get all models from all providers
            >>> all_models = await llm.get_provider_model_details()

        Raises:
            ConfigError: If provider_name is invalid
            ProviderError: If provider API call fails
        """
        if provider_name and provider_name not in self.get_available_providers():
            raise ConfigError(f"Provider '{provider_name}' is not loaded")

        providers_to_query = [provider_name] if provider_name else self.get_available_providers()
        registry = self._bound_model_cards()
        result: dict[str, list[ModelDetails]] = {}

        for prov_name in providers_to_query:
            models: list[ModelDetails] = []

            # Special handling for Ollama - always query local API
            if prov_name.lower() == "ollama":
                try:
                    ollama_models = await self._get_ollama_models(prov_name)
                    models.extend(ollama_models)
                except Exception as e:
                    logger.warning(f"Failed to query Ollama API: {e}")
                    # Fall back to cards
                    models.extend(
                        self._get_models_from_cards(prov_name, registry, include_embeddings)
                    )
            else:
                # For other providers, use cards primarily
                models.extend(self._get_models_from_cards(prov_name, registry, include_embeddings))

                # If fetch_remote and provider supports listing, supplement
                if fetch_remote:
                    try:
                        remote_models = await self._fetch_remote_model_list(prov_name)
                        existing_ids = {m.id for m in models}
                        for rm in remote_models:
                            if rm.id not in existing_ids:
                                models.append(rm)
                    except Exception as e:
                        logger.debug(f"Remote model fetch not available for {prov_name}: {e}")

            # Also add models from config that might not be in cards
            try:
                config_models = self.get_models_for_provider(prov_name)
                existing_ids = {m.id for m in models}
                for model_id in config_models:
                    if model_id not in existing_ids:
                        # Create basic ModelDetails for config-only models
                        window = self._context_length_info(prov_name, model_id, warn=False)
                        models.append(
                            ModelDetails(
                                id=model_id,
                                provider_name=prov_name,
                                context_length=window.tokens,
                                metadata={
                                    "source": "config",
                                    "context_length_source": window.source,
                                },
                            )
                        )
            except Exception as e:
                logger.debug(f"Could not get config models for {prov_name}: {e}")

            result[prov_name] = models

        return result

    async def _get_ollama_models(self, provider_name: str) -> list[ModelDetails]:
        """
        Query local Ollama API for installed models.

        Args:
            provider_name: Should be "ollama"

        Returns:
            List of ModelDetails for locally installed models
        """
        try:
            provider = self._provider_manager.get_provider(provider_name)
        except Exception as e:
            raise ProviderError(provider_name, f"Failed to get provider: {e}")

        # The Ollama provider should have a client with list() method
        if not hasattr(provider, "_client") or provider._client is None:
            raise ProviderError(provider_name, "Ollama client not initialized")

        try:
            # Use the ollama library's list method
            # Response format varies by SDK version:
            # - Older: dict with "models" key
            # - Newer: ListResponse object with .models attribute
            list_response = await provider._client.list()

            # Handle both response formats
            if hasattr(list_response, "models"):
                # Newer SDK: ListResponse object
                models_data = list_response.models
            elif isinstance(list_response, dict):
                # Older SDK: dict format
                models_data = list_response.get("models", [])
            else:
                logger.warning(f"Unexpected Ollama list response type: {type(list_response)}")
                models_data = []
        except Exception as e:
            raise ProviderError(provider_name, f"Failed to list Ollama models: {e}")

        models: list[ModelDetails] = []
        for model_data in models_data:
            # Handle both Model object and dict formats
            if hasattr(model_data, "model"):
                # Newer SDK: Model object with .model attribute for name
                name = model_data.model
                # Details might be nested object or dict
                if hasattr(model_data, "details") and model_data.details:
                    details = model_data.details
                    family = (
                        getattr(details, "family", None)
                        if hasattr(details, "family")
                        else details.get("family")
                        if isinstance(details, dict)
                        else None
                    )
                    param_size = (
                        getattr(details, "parameter_size", None)
                        if hasattr(details, "parameter_size")
                        else details.get("parameter_size")
                        if isinstance(details, dict)
                        else None
                    )
                    quant_level = (
                        getattr(details, "quantization_level", None)
                        if hasattr(details, "quantization_level")
                        else details.get("quantization_level")
                        if isinstance(details, dict)
                        else None
                    )
                else:
                    family = param_size = quant_level = None
                size = getattr(model_data, "size", None)
                digest = getattr(model_data, "digest", None)
                modified_at = getattr(model_data, "modified_at", None)
                format_str = (
                    getattr(model_data.details, "format", None)
                    if hasattr(model_data, "details") and model_data.details
                    else None
                )
            else:
                # Older SDK: dict format
                name = model_data.get("name", "")
                details = model_data.get("details", {})
                family = details.get("family") if isinstance(details, dict) else None
                param_size = details.get("parameter_size") if isinstance(details, dict) else None
                quant_level = (
                    details.get("quantization_level") if isinstance(details, dict) else None
                )
                size = model_data.get("size")
                digest = model_data.get("digest")
                modified_at = model_data.get("modified_at")
                format_str = details.get("format") if isinstance(details, dict) else None

            if not name:
                continue

            # Try to get context length from model cards first
            window = self._context_length_info(provider_name, name, warn=False)
            context_length = window.tokens

            model = ModelDetails(
                id=name,
                provider_name=provider_name,
                display_name=name,
                family=family,
                parameter_count=param_size,
                quantization_level=quant_level,
                file_size_bytes=size,
                context_length=context_length,
                supports_streaming=True,
                supports_tools=True,  # Most modern Ollama models support tools
                metadata={
                    "digest": digest,
                    "modified_at": str(modified_at) if modified_at else None,
                    "format": format_str,
                    "source": "ollama_api",
                    "context_length_source": window.source,
                },
            )
            models.append(model)

        return models

    def _get_models_from_cards(
        self,
        provider_name: str,
        registry: Any,
        include_embeddings: bool = True,
    ) -> list[ModelDetails]:
        """
        Get models from the model card registry.

        Args:
            provider_name: Provider to get models for
            registry: ModelCardRegistry instance
            include_embeddings: Whether to include embedding models

        Returns:
            List of ModelDetails built from model cards
        """
        cards = registry.list_cards(provider=provider_name)
        models: list[ModelDetails] = []

        for card_summary in cards:
            # Filter out embeddings if requested
            if not include_embeddings and card_summary.model_type == "embedding":
                continue

            card = registry.get(provider_name, card_summary.model_id)
            if card:
                model = ModelDetails(
                    id=card.model_id,
                    provider_name=provider_name,
                    display_name=card.display_name or card.model_id,
                    context_length=card.context.max_input_tokens if card.context else 4096,
                    max_output_tokens=card.context.max_output_tokens if card.context else None,
                    # A card whose capability block was never filled in says
                    # nothing; reporting False there asserts a negative we
                    # have not established.
                    supports_streaming=(
                        card.capabilities.streaming if card.capabilities else True
                    ),
                    supports_tools=_card_capability(card, "tool_use"),
                    supports_vision=_card_capability(card, "vision"),
                    supports_reasoning=_card_capability(card, "reasoning"),
                    family=card.architecture.family if card.architecture else None,
                    parameter_count=card.architecture.parameter_count
                    if card.architecture
                    else None,
                    model_type=card.model_type,
                    metadata={"source": "card"},
                )
                models.append(model)

        return models

    async def _fetch_remote_model_list(self, provider_name: str) -> list[ModelDetails]:
        """
        Fetch model list from provider's remote API.

        Currently a stub - can be extended for providers that support listing.

        Args:
            provider_name: Provider to fetch from

        Returns:
            List of ModelDetails from remote API
        """
        # This can be extended to support OpenAI's models.list(), etc.
        # For now, return empty list
        return []

    async def validate_model_for_provider(
        self,
        provider_name: str,
        model_name: str,
    ) -> ModelValidationResult:
        """
        Validate if a model is available for a provider.

        Performs multi-level validation:
        1. Check model card registry (with alias support)
        2. Check provider's known models (config + API)
        3. For Ollama, check local models
        4. Provide suggestions for similar models if not found

        Args:
            provider_name: Provider to validate against
            model_name: Model identifier to validate

        Returns:
            ModelValidationResult with:
                - is_valid: bool - Whether model is available
                - canonical_name: str - Correct model name (may differ in case)
                - suggestions: List[str] - Similar models if not found
                - error_message: Optional[str] - Human-readable error
                - model_details: Optional[ModelDetails] - If valid, full details

        Example:
            >>> result = await llm.validate_model_for_provider("openai", "gpt-5-turbo")
            >>> if not result.is_valid:
            ...     print(f"Model not found: {result.error_message}")
            ...     print(f"Did you mean: {', '.join(result.suggestions)}")
            >>> else:
            ...     print(f"Using model: {result.canonical_name}")
        """
        if provider_name not in self.get_available_providers():
            return ModelValidationResult(
                is_valid=False,
                error_message=f"Provider '{provider_name}' is not loaded",
            )

        registry = self._bound_model_cards()

        # Get available models for this provider
        try:
            models_dict = await self.get_provider_model_details(provider_name)
            available_models = models_dict.get(provider_name, [])
        except Exception as e:
            # Can't validate, allow with warning
            return ModelValidationResult(
                is_valid=True,
                canonical_name=model_name,
                error_message=f"Could not validate (allowing): {e}",
            )

        # If no models returned (dynamic provider), allow anything
        if not available_models:
            return ModelValidationResult(
                is_valid=True,
                canonical_name=model_name,
                error_message="Provider accepts any model name (dynamic)",
            )

        model_ids = [m.id for m in available_models]
        model_map = {m.id: m for m in available_models}

        # 1. Exact match
        if model_name in model_ids:
            return ModelValidationResult(
                is_valid=True,
                canonical_name=model_name,
                model_details=model_map[model_name],
            )

        # 2. Case-insensitive match
        for mid in model_ids:
            if model_name.lower() == mid.lower():
                return ModelValidationResult(
                    is_valid=True,
                    canonical_name=mid,  # Return correct casing
                    model_details=model_map[mid],
                    error_message=f"Note: Using '{mid}' (case corrected)",
                )

        # 3. Alias match (check model cards)
        card = registry.get(provider_name, model_name)
        if card:
            # Found via alias
            canonical = card.model_id
            # Try to find the corresponding ModelDetails
            details = model_map.get(canonical)
            return ModelValidationResult(
                is_valid=True,
                canonical_name=canonical,
                model_details=details,
                error_message=f"Resolved alias to '{canonical}'",
            )

        # 4. Not found - generate suggestions
        suggestions = self._generate_model_suggestions(model_name, model_ids)

        return ModelValidationResult(
            is_valid=False,
            suggestions=suggestions[:5],  # Top 5 suggestions
            error_message=f"Model '{model_name}' not found for provider '{provider_name}'",
        )

    def _generate_model_suggestions(
        self,
        query: str,
        available: list[str],
        max_suggestions: int = 5,
    ) -> list[str]:
        """
        Generate model name suggestions using fuzzy matching.

        Args:
            query: The model name that wasn't found
            available: List of available model IDs
            max_suggestions: Maximum number of suggestions to return

        Returns:
            List of suggested model IDs, sorted by relevance
        """
        query_lower = query.lower()
        scored: list[tuple[int, str]] = []

        for model_id in available:
            model_lower = model_id.lower()
            score = 0

            # Substring match
            if query_lower in model_lower:
                score += 50

            # Prefix match
            if model_lower.startswith(query_lower):
                score += 30

            # Word overlap
            query_words = set(query_lower.replace("-", " ").replace("_", " ").split())
            model_words = set(model_lower.replace("-", " ").replace("_", " ").split())
            overlap = len(query_words & model_words)
            score += overlap * 20

            # Levenshtein-like simple distance (for typos)
            if len(query_lower) > 3 and len(model_lower) > 3:
                common_prefix = 0
                for a, b in zip(query_lower, model_lower):
                    if a == b:
                        common_prefix += 1
                    else:
                        break
                score += common_prefix * 5

            if score > 0:
                scored.append((score, model_id))

        # Sort by score descending
        scored.sort(key=lambda x: -x[0])

        return [model_id for _, model_id in scored[:max_suggestions]]

    async def pull_model(
        self,
        provider_name: str,
        model_name: str,
        *,
        stream: bool = True,
        progress_callback: Callable[[PullProgress], None] | None = None,
        insecure: bool = False,
    ) -> PullResult:
        """
        Download/pull a model from a provider's registry.

        Currently only supported for Ollama provider.

        Args:
            provider_name: Must be "ollama"
            model_name: Model to pull (e.g., "llama3.2:70b")
            stream: Whether to stream progress updates
            progress_callback: Called with progress updates if stream=True
            insecure: Allow insecure connections (Ollama)

        Returns:
            PullResult with success status, model name, error message, and duration

        Raises:
            ProviderError: If provider is not Ollama or pull fails

        Example:
            >>> def on_progress(p: PullProgress):
            ...     if p.percent_complete:
            ...         print(f"Progress: {p.percent_complete:.1f}%")
            >>>
            >>> result = await llm.pull_model(
            ...     "ollama",
            ...     "llama3.2:8b",
            ...     progress_callback=on_progress
            ... )
            >>> if result.success:
            ...     print(f"Pulled in {result.duration_seconds:.1f}s")
        """
        if provider_name.lower() != "ollama":
            raise ProviderError(
                provider_name,
                f"Model pulling is only supported for Ollama, not '{provider_name}'",
            )

        try:
            provider = self._provider_manager.get_provider(provider_name)
        except Exception as e:
            return PullResult(
                success=False,
                model_name=model_name,
                error_message=f"Failed to get provider: {e}",
            )

        if not hasattr(provider, "_client") or provider._client is None:
            return PullResult(
                success=False,
                model_name=model_name,
                error_message="Ollama client not initialized",
            )

        start_time = time.time()

        try:
            # Use the ollama library's pull method
            if stream and progress_callback:
                # Stream progress updates
                async for progress_data in await provider._client.pull(
                    model=model_name,
                    stream=True,
                    insecure=insecure,
                ):
                    progress = PullProgress(
                        status=progress_data.get("status", "downloading"),
                        digest=progress_data.get("digest"),
                        total_bytes=progress_data.get("total"),
                        completed_bytes=progress_data.get("completed"),
                        percent_complete=(
                            (progress_data.get("completed", 0) / progress_data.get("total", 1))
                            * 100
                            if progress_data.get("total")
                            else None
                        ),
                    )
                    progress_callback(progress)
            else:
                # Non-streaming pull
                await provider._client.pull(
                    model=model_name,
                    stream=False,
                    insecure=insecure,
                )

            duration = time.time() - start_time

            # Final success callback
            if progress_callback:
                progress_callback(
                    PullProgress(
                        status="success",
                        percent_complete=100.0,
                    )
                )

            return PullResult(
                success=True,
                model_name=model_name,
                duration_seconds=duration,
            )

        except Exception as e:
            duration = time.time() - start_time
            error_msg = str(e)

            # Provide helpful error messages
            if "not found" in error_msg.lower():
                error_msg = f"Model '{model_name}' not found in Ollama registry"
            elif "connection" in error_msg.lower():
                error_msg = f"Connection error: Is Ollama running? ({error_msg})"

            return PullResult(
                success=False,
                model_name=model_name,
                error_message=error_msg,
                duration_seconds=duration,
            )

    def update_config_add_model(
        self,
        provider_name: str,
        model_name: str,
        *,
        set_as_default: bool = False,
    ) -> bool:
        """
        Add a model to the provider's tracked models in config.

        Updates the in-memory config. Note: This does not persist to disk
        automatically. Use config persistence methods for that.

        Args:
            provider_name: Provider to add model to
            model_name: Model name to add
            set_as_default: If True, also set as default model

        Returns:
            True if added, False if already present

        Example:
            >>> # Add a newly pulled model to config
            >>> added = llm.update_config_add_model("ollama", "llama3.2:8b")
            >>> if added:
            ...     print("Model added to config")
        """
        if provider_name not in self.get_available_providers():
            logger.warning(f"Provider '{provider_name}' not in available providers")
            return False

        # Get current models from config
        current_models = []
        try:
            config_models = self.get_models_for_provider(provider_name)
            current_models = list(config_models) if config_models else []
        except Exception:
            pass

        # Check if already present
        if model_name in current_models:
            logger.debug(f"Model '{model_name}' already in config for {provider_name}")
            if set_as_default:
                # Still set as default even if already present
                self._set_default_model_for_provider(provider_name, model_name)
            return False

        # Add to list
        current_models.append(model_name)

        # Update config
        # Note: The actual config update mechanism depends on how config is managed
        # This is a best-effort implementation that works with common config patterns
        try:
            if hasattr(self.config, "set"):
                self.config.set(f"providers.{provider_name}.models", current_models)
            elif isinstance(self.config, dict):
                if "providers" not in self.config:
                    self.config["providers"] = {}
                if provider_name not in self.config["providers"]:
                    self.config["providers"][provider_name] = {}
                self.config["providers"][provider_name]["models"] = current_models
        except Exception as e:
            logger.warning(f"Could not update config: {e}")
            return False

        if set_as_default:
            self._set_default_model_for_provider(provider_name, model_name)

        logger.info(f"Added model '{model_name}' to {provider_name} config")
        return True

    def _set_default_model_for_provider(
        self,
        provider_name: str,
        model_name: str,
    ) -> None:
        """Set the default model for a provider in config."""
        try:
            if hasattr(self.config, "set"):
                self.config.set(f"providers.{provider_name}.default_model", model_name)
            elif isinstance(self.config, dict):
                if "providers" in self.config and provider_name in self.config["providers"]:
                    self.config["providers"][provider_name]["default_model"] = model_name
        except Exception as e:
            logger.warning(f"Could not set default model: {e}")

    # =========================================================================
    # EXPORT/IMPORT APIs (Phase 6)
    # =========================================================================

    async def export_session(
        self,
        session_id: str,
        *,
        format: Literal["json", "yaml", "dict", "markdown"] = "json",
        include_context_items: bool = True,
        include_metadata: bool = True,
        pretty: bool = True,
    ) -> str | dict[str, Any]:
        """
        Export a session to a serialized format.

        Exports the session including messages, context items, and metadata
        in a format suitable for backup, transfer, or documentation.

        Args:
            session_id: ID of the session to export.
            format: Output format - "json", "yaml", "dict", or "markdown".
            include_context_items: Whether to include workspace/context items.
            include_metadata: Whether to include session metadata.
            pretty: Pretty-print output (for json/yaml formats).

        Returns:
            For "json"/"yaml"/"markdown": Serialized string.
            For "dict": Raw dictionary.

        Raises:
            LLMCoreError: If session not found or serialization fails.
            ValueError: If format is invalid or YAML requested but not installed.

        Example:
            >>> # Export to JSON
            >>> json_data = await llm.export_session("session_123")
            >>> with open("backup.json", "w") as f:
            ...     f.write(json_data)
            >>>
            >>> # Export to Markdown for documentation
            >>> md_data = await llm.export_session("session_123", format="markdown")
            >>> with open("session.md", "w") as f:
            ...     f.write(md_data)
            >>>
            >>> # Export to dict for programmatic use
            >>> data = await llm.export_session("session_123", format="dict")
            >>> print(f"Messages: {len(data['messages'])}")
        """
        import json as json_module

        if format not in ("json", "yaml", "dict", "markdown"):
            raise ValueError(
                f"Invalid format '{format}'. Must be 'json', 'yaml', 'dict', or 'markdown'."
            )

        # Get session from session manager (async)
        if self._session_manager is None:
            raise LLMCoreError("Session manager not initialized")

        session = await self._session_manager.get_session(session_id)
        if session is None:
            raise LLMCoreError(f"Session '{session_id}' not found")

        # Build export data structure
        export_data: dict[str, Any] = {
            "llmcore_export_version": "1.0",
            "export_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "session": {
                "id": session.id,
                "name": session.name,
                "created_at": session.created_at.isoformat().replace("+00:00", "Z"),
                "updated_at": session.updated_at.isoformat().replace("+00:00", "Z"),
            },
        }

        # Include metadata if requested
        if include_metadata and session.metadata:
            export_data["session"]["metadata"] = session.metadata

        # Export messages
        export_data["messages"] = []
        if session.messages:
            sorted_messages = sorted(session.messages, key=lambda m: m.timestamp)
            for msg in sorted_messages:
                msg_data = {
                    "id": msg.id,
                    "role": msg.role.value if hasattr(msg.role, "value") else str(msg.role),
                    "content": msg.content,
                    "timestamp": msg.timestamp.isoformat().replace("+00:00", "Z"),
                }
                if msg.tool_call_id:
                    msg_data["tool_call_id"] = msg.tool_call_id
                if msg.tool_calls is not None:
                    msg_data["tool_calls"] = msg.model_dump(mode="json", include={"tool_calls"})["tool_calls"]
                if msg.tokens is not None:
                    msg_data["tokens"] = msg.tokens
                if include_metadata and msg.metadata:
                    msg_data["metadata"] = msg.metadata
                export_data["messages"].append(msg_data)

        # Export context items if requested
        if include_context_items and session.context_items:
            export_data["context_items"] = []
            for item in session.context_items:
                item_data = {
                    "id": item.id,
                    "type": item.type.value if hasattr(item.type, "value") else str(item.type),
                    "content": item.content,
                    "timestamp": item.timestamp.isoformat().replace("+00:00", "Z"),
                }
                if item.source_id:
                    item_data["source_id"] = item.source_id
                if item.tokens:
                    item_data["tokens"] = item.tokens
                if item.original_tokens:
                    item_data["original_tokens"] = item.original_tokens
                if item.is_truncated:
                    item_data["is_truncated"] = item.is_truncated
                if include_metadata and item.metadata:
                    item_data["metadata"] = item.metadata
                export_data["context_items"].append(item_data)

        # Return in requested format
        if format == "dict":
            return export_data

        if format == "json":
            indent = 2 if pretty else None
            return json_module.dumps(export_data, indent=indent, ensure_ascii=False, default=str)

        if format == "yaml":
            try:
                import yaml
            except ImportError:
                raise ValueError("YAML format requires PyYAML. Install with: pip install pyyaml")
            if pretty:
                return yaml.dump(
                    export_data,
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False,
                )
            else:
                return yaml.dump(export_data, default_flow_style=True, allow_unicode=True)

        if format == "markdown":
            return self._format_session_as_markdown(export_data, session, include_context_items)

        # Should not reach here
        raise ValueError(f"Invalid format: {format}")

    def _format_session_as_markdown(
        self,
        export_data: dict[str, Any],
        session: ChatSession,
        include_context_items: bool,
    ) -> str:
        """
        Format session data as a readable Markdown document.

        Creates a human-readable Markdown export with YAML frontmatter
        containing metadata, followed by the conversation transcript.

        Args:
            export_data: The export data dictionary.
            session: The ChatSession object.
            include_context_items: Whether to include context items section.

        Returns:
            Formatted Markdown string.
        """
        lines: list[str] = []

        # YAML frontmatter
        lines.append("---")
        lines.append(f'llmcore_export_version: "{export_data["llmcore_export_version"]}"')
        lines.append(f"export_timestamp: {export_data['export_timestamp']}")
        lines.append(f"session_id: {session.id}")
        if session.name:
            lines.append(f'session_name: "{session.name}"')
        lines.append(f"message_count: {len(export_data.get('messages', []))}")

        # Extract provider/model from metadata if available
        provider = session.metadata.get("provider", "unknown")
        model = session.metadata.get("model", "unknown")
        if provider != "unknown" or model != "unknown":
            lines.append(f"provider: {provider}")
            lines.append(f"model: {model}")

        lines.append("---")
        lines.append("")

        # Session header
        session_name = session.name or session.id
        lines.append(f"# Session: {session_name}")
        lines.append("")

        # Session info block
        created_str = session.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")
        updated_str = session.updated_at.strftime("%Y-%m-%d %H:%M:%S UTC")
        lines.append(f"**Created**: {created_str}  ")
        lines.append(f"**Updated**: {updated_str}  ")
        if provider != "unknown":
            lines.append(f"**Provider**: {provider} / {model}  ")
        lines.append(f"**Messages**: {len(export_data.get('messages', []))}")
        lines.append("")
        lines.append("---")
        lines.append("")

        # Conversation section
        lines.append("## Conversation")
        lines.append("")

        messages = export_data.get("messages", [])
        for msg in messages:
            role = msg.get("role", "unknown").upper()
            timestamp = msg.get("timestamp", "")

            # Parse timestamp for display
            if timestamp:
                try:
                    if timestamp.endswith("Z"):
                        dt = datetime.fromisoformat(timestamp[:-1] + "+00:00")
                    else:
                        dt = datetime.fromisoformat(timestamp)
                    time_str = dt.strftime("%Y-%m-%d %H:%M:%S")
                except (ValueError, TypeError):
                    time_str = timestamp
            else:
                time_str = ""

            # Role header with timestamp
            lines.append(f"### {role.title()} ({time_str})")
            lines.append("")

            # Message content
            content = msg.get("content", "")
            lines.append(content)
            lines.append("")

        # Context items section (if included and present)
        if include_context_items and export_data.get("context_items"):
            lines.append("---")
            lines.append("")
            lines.append("## Context Items")
            lines.append("")

            for item in export_data["context_items"]:
                item_type = item.get("type", "unknown")
                item_id = item.get("id", "unknown")
                source_id = item.get("source_id", "")

                header = f"### {source_id or item_id} ({item_type})"
                lines.append(header)
                lines.append("")

                content = item.get("content", "")
                # Truncate very long content in markdown export
                if len(content) > 2000:
                    content = content[:2000] + "\n\n*[Content truncated for readability...]*"
                lines.append(content)
                lines.append("")

        return "\n".join(lines)

    async def import_session(
        self,
        data: str | dict[str, Any],
        *,
        format: Literal["json", "yaml", "dict"] = "json",
        new_name: str | None = None,
        merge_into: str | None = None,
        destination_id: str | None = None,
        destination_metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Import a session from serialized data.

        Creates a new session from exported data, or merges into an existing
        session. Supports JSON, YAML, and dict formats.

        Args:
            data: Serialized session data (string for json/yaml, dict for dict).
            format: Input format - "json", "yaml", or "dict".
            new_name: Optional name for the imported session (uses original if None).
            merge_into: If provided, merge messages into this existing session ID
                        instead of creating a new session.
            destination_id: Canonical UUID reserved for a new import. Serialize
                            operations using the same reserved destination.
            destination_metadata: Trusted caller metadata for the new session.

        Returns:
            ID of the imported or merged session.

        Raises:
            LLMCoreError: If import fails or merge target not found.
            ValueError: If format is invalid or data is malformed.

        Example:
            >>> # Import from JSON file
            >>> with open("backup.json", "r") as f:
            ...     json_data = f.read()
            >>> session_id = await llm.import_session(json_data)
            >>> print(f"Imported session: {session_id}")
            >>>
            >>> # Import and merge into existing session
            >>> session_id = await llm.import_session(json_data, merge_into="existing_123")
        """
        import json as json_module

        if format not in ("json", "yaml", "dict"):
            raise ValueError(f"Invalid format '{format}'. Must be 'json', 'yaml', or 'dict'.")
        if merge_into is not None and (destination_id is not None or destination_metadata is not None):
            raise ValueError("Reserved destinations and metadata require a new session")
        if destination_id is not None and str(uuid.UUID(destination_id)) != destination_id:
            raise ValueError("Import destination must be a canonical UUID")

        # Parse input data
        if format == "dict":
            if not isinstance(data, dict):
                raise ValueError("For format='dict', data must be a dictionary")
            parsed_data = data
        elif format == "json":
            if not isinstance(data, str):
                raise ValueError("For format='json', data must be a string")
            try:
                parsed_data = json_module.loads(data)
            except json_module.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON data: {e}")
        elif format == "yaml":
            if not isinstance(data, str):
                raise ValueError("For format='yaml', data must be a string")
            try:
                import yaml
            except ImportError:
                raise ValueError("YAML format requires PyYAML. Install with: pip install pyyaml")
            try:
                parsed_data = yaml.safe_load(data)
            except yaml.YAMLError as e:
                raise ValueError(f"Invalid YAML data: {e}")
        else:
            raise ValueError(f"Invalid format: {format}")

        # Validate parsed data structure
        if not isinstance(parsed_data, dict):
            raise ValueError("Import data must be a dictionary/object")

        if "messages" not in parsed_data and "session" not in parsed_data:
            raise ValueError("Import data must contain 'messages' or 'session' key")

        # Extract session info
        session_info = parsed_data.get("session", {})
        original_name = session_info.get("name")
        messages_data = parsed_data.get("messages", [])
        context_items_data = parsed_data.get("context_items", [])

        if self._session_manager is None:
            raise LLMCoreError("Session manager not initialized")

        # Validate the complete import in memory. A rejected archive cannot leave
        # an empty named session or a partially modified merge target on disk.
        if merge_into:
            existing = await self._session_manager.get_session(merge_into)
            session = existing.model_copy(deep=True)
        else:
            if destination_id is not None:
                if await self._session_manager.get_session_if_exists(destination_id) is not None:
                    raise ValueError("Import destination already exists")
                session = ChatSession(id=destination_id, name=new_name or original_name)
            else:
                session = ChatSession(name=new_name or original_name)
            if destination_metadata is not None:
                session.metadata = dict(destination_metadata)

        existing_ids = {
            call["id"]
            for message in session.messages
            for call in message.tool_calls or []
            if isinstance(call.get("id"), str)
        }
        existing_ids.update(
            message.tool_call_id for message in session.messages if message.tool_call_id
        )
        renamed: dict[str, str] = {}

        def imported_call_id(value: str | None) -> str | None:
            if value is None or value not in existing_ids:
                return value
            if value not in renamed:
                renamed[value] = str(uuid.uuid4())
            return renamed[value]

        # A merged transcript is appended. Earlier source timestamps would otherwise
        # interleave unrelated native call groups in timestamp-ordered storage.
        append_after = max((msg.timestamp for msg in session.messages), default=None)
        for raw in messages_data:
            try:
                role = Role(raw.get("role", "user"))
            except ValueError:
                role = Role.USER
            fields = {
                key: raw[key]
                for key in ("timestamp", "tokens", "metadata", "tool_call_id", "tool_calls")
                if key in raw
            }
            message = Message(
                session_id=session.id, role=role, content=raw.get("content", ""), **fields
            )
            if merge_into and append_after is not None and message.timestamp <= append_after:
                message.metadata["llmcore_archive_timestamp"] = message.timestamp.isoformat()
                message.timestamp = append_after + timedelta(microseconds=1)
            if merge_into:
                append_after = message.timestamp
            for call in message.tool_calls or []:
                if isinstance(call.get("id"), str):
                    call["id"] = imported_call_id(call["id"])
            message.tool_call_id = imported_call_id(message.tool_call_id)
            session.messages.append(message)

        for raw in context_items_data:
            try:
                item_type = ContextItemType(raw.get("type", "user_text"))
            except ValueError:
                item_type = ContextItemType.USER_TEXT
            fields = {
                key: raw[key]
                for key in (
                    "source_id",
                    "tokens",
                    "original_tokens",
                    "is_truncated",
                    "metadata",
                    "timestamp",
                )
                if key in raw
            }
            session.add_context_item(
                ContextItem(type=item_type, content=raw.get("content", ""), **fields)
            )

        session.updated_at = datetime.now(UTC)
        await self._session_manager.save_session(session)
        return session.id

    def export_context_items(
        self,
        session_id: str,
        item_ids: list[str] | None = None,
        *,
        format: Literal["json", "yaml"] = "json",
        pretty: bool = True,
    ) -> str:
        """
        Export context items from a session.

        Exports workspace/context items in a portable format for backup
        or transfer to another session.

        Args:
            session_id: Session containing the items.
            item_ids: Specific item IDs to export (all items if None).
            format: Output format - "json" or "yaml".
            pretty: Pretty-print output.

        Returns:
            Serialized context items as a string.

        Raises:
            LLMCoreError: If session not found.
            ValueError: If format is invalid or YAML requested but not installed.

        Example:
            >>> # Export all context items
            >>> items_json = llm.export_context_items("session_123")
            >>> with open("context_backup.json", "w") as f:
            ...     f.write(items_json)
            >>>
            >>> # Export specific items
            >>> items_json = llm.export_context_items(
            ...     "session_123",
            ...     item_ids=["item_1", "item_2"]
            ... )
        """
        import json as json_module

        if format not in ("json", "yaml"):
            raise ValueError(f"Invalid format '{format}'. Must be 'json' or 'yaml'.")

        if self._storage_manager is None:
            raise LLMCoreError("Storage manager not initialized")

        session = self._storage_manager.get_session(session_id)
        if session is None:
            raise LLMCoreError(f"Session '{session_id}' not found")

        # Filter items if specific IDs requested
        items_to_export = session.context_items
        if item_ids is not None:
            item_ids_set = set(item_ids)
            items_to_export = [item for item in items_to_export if item.id in item_ids_set]

        # Build export structure
        export_data = {
            "llmcore_export_version": "1.0",
            "export_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "source_session_id": session_id,
            "context_items": [],
        }

        for item in items_to_export:
            item_data = {
                "id": item.id,
                "type": item.type.value if hasattr(item.type, "value") else str(item.type),
                "content": item.content,
                "timestamp": item.timestamp.isoformat().replace("+00:00", "Z"),
            }
            if item.source_id:
                item_data["source_id"] = item.source_id
            if item.tokens:
                item_data["tokens"] = item.tokens
            if item.original_tokens:
                item_data["original_tokens"] = item.original_tokens
            if item.is_truncated:
                item_data["is_truncated"] = item.is_truncated
            if item.metadata:
                item_data["metadata"] = item.metadata
            export_data["context_items"].append(item_data)

        # Serialize to requested format
        if format == "json":
            indent = 2 if pretty else None
            return json_module.dumps(export_data, indent=indent, ensure_ascii=False, default=str)

        if format == "yaml":
            try:
                import yaml
            except ImportError:
                raise ValueError("YAML format requires PyYAML. Install with: pip install pyyaml")
            if pretty:
                return yaml.dump(
                    export_data,
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False,
                )
            else:
                return yaml.dump(export_data, default_flow_style=True, allow_unicode=True)

        raise ValueError(f"Invalid format: {format}")

    async def create_bundle(
        self,
        session_id: str,
        bundle_path: str,
        *,
        include_context_items: bool = True,
        include_metadata: bool = True,
        include_files: list[str] | None = None,
    ) -> str:
        """
        Create a .llmchat bundle archive for a session.

        Creates a ZIP archive containing the session export along with
        optional files and a manifest for complete session backup.

        Bundle format:
            my_session.llmchat (ZIP)
            ├── manifest.json    # Bundle metadata
            ├── session.json     # Session export
            └── files/           # Optional referenced files
                ├── file1.py
                └── file2.md

        Args:
            session_id: ID of the session to bundle.
            bundle_path: Output path for the .llmchat bundle.
            include_context_items: Include workspace/context items.
            include_metadata: Include session metadata.
            include_files: Optional list of file paths to include.

        Returns:
            Path to the created bundle.

        Raises:
            LLMCoreError: If session not found or bundle creation fails.

        Example:
            >>> path = await llm.create_bundle(
            ...     "session_123",
            ...     "~/backups/my_session.llmchat",
            ...     include_files=["~/project/main.py"]
            ... )
            >>> print(f"Bundle created: {path}")
        """
        import json as json_module
        import zipfile
        from pathlib import Path

        # Ensure path ends with .llmchat
        bundle_file = Path(bundle_path).expanduser()
        if bundle_file.suffix != ".llmchat":
            bundle_file = bundle_file.with_suffix(".llmchat")

        # Export session to dict
        try:
            export_data = await self.export_session(
                session_id,
                format="dict",
                include_context_items=include_context_items,
                include_metadata=include_metadata,
            )
            if not isinstance(export_data, dict):
                raise LLMCoreError("Unexpected export format")
        except Exception as e:
            raise LLMCoreError(f"Failed to export session for bundle: {e}") from e

        # Prepare manifest
        manifest = {
            "bundle_version": "1.0",
            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "created_by": "llmcore",
            "session_id": session_id,
            "session_name": export_data.get("session", {}).get("name"),
            "message_count": len(export_data.get("messages", [])),
            "context_item_count": len(export_data.get("context_items", [])),
            "contents": {
                "session": "session.json",
                "files": [],
            },
        }

        # Create bundle
        try:
            bundle_file.parent.mkdir(parents=True, exist_ok=True)

            with zipfile.ZipFile(bundle_file, "w", zipfile.ZIP_DEFLATED) as zf:
                # Write session.json
                session_json = json_module.dumps(
                    export_data, indent=2, ensure_ascii=False, default=str
                )
                zf.writestr("session.json", session_json)

                # Include files if provided
                if include_files:
                    for file_path in include_files:
                        src_path = Path(file_path).expanduser()
                        if src_path.exists() and src_path.is_file():
                            archive_name = f"files/{src_path.name}"
                            zf.write(src_path, archive_name)
                            manifest["contents"]["files"].append(archive_name)
                        else:
                            logger.warning(f"File not found, skipping: {file_path}")

                # Write manifest.json (after files are added)
                manifest_json = json_module.dumps(manifest, indent=2, ensure_ascii=False)
                zf.writestr("manifest.json", manifest_json)

            logger.info(f"Created bundle: {bundle_file}")
            return str(bundle_file)

        except Exception as e:
            raise LLMCoreError(f"Failed to create bundle: {e}") from e

    async def import_bundle(
        self,
        bundle_path: str,
        *,
        new_name: str | None = None,
        merge_into: str | None = None,
        extract_files_to: str | None = None,
    ) -> dict[str, Any]:
        """
        Import a session from a .llmchat bundle archive.

        Extracts and imports a session from a bundle, optionally
        extracting included files to a specified directory.

        Args:
            bundle_path: Path to the .llmchat bundle.
            new_name: Optional new name for the imported session.
            merge_into: If provided, merge into existing session.
            extract_files_to: Directory to extract included files.

        Returns:
            Dict with import results:
            - session_id: ID of imported/merged session
            - files_extracted: List of extracted file paths
            - manifest: The bundle manifest

        Raises:
            LLMCoreError: If bundle is invalid or import fails.
            FileNotFoundError: If bundle file doesn't exist.

        Example:
            >>> result = await llm.import_bundle(
            ...     "~/backups/my_session.llmchat",
            ...     extract_files_to="~/restored_files"
            ... )
            >>> print(f"Imported session: {result['session_id']}")
            >>> print(f"Files extracted: {result['files_extracted']}")
        """
        import json as json_module
        import zipfile
        from pathlib import Path

        bundle_file = Path(bundle_path).expanduser()
        if not bundle_file.exists():
            raise FileNotFoundError(f"Bundle not found: {bundle_file}")

        try:
            with zipfile.ZipFile(bundle_file, "r") as zf:
                # Read and validate manifest
                try:
                    manifest_data = zf.read("manifest.json").decode("utf-8")
                    manifest = json_module.loads(manifest_data)
                except KeyError:
                    raise LLMCoreError("Bundle missing manifest.json")
                except json_module.JSONDecodeError as e:
                    raise LLMCoreError(f"Invalid manifest.json: {e}")

                # Read session data
                session_file = manifest.get("contents", {}).get("session", "session.json")
                try:
                    session_data = zf.read(session_file).decode("utf-8")
                except KeyError:
                    raise LLMCoreError(f"Bundle missing session file: {session_file}")

                # Import the session
                session_id = await self.import_session(
                    session_data,
                    format="json",
                    new_name=new_name,
                    merge_into=merge_into,
                )

                # Extract files if requested
                files_extracted: list[str] = []
                if extract_files_to:
                    extract_dir = Path(extract_files_to).expanduser()
                    extract_dir.mkdir(parents=True, exist_ok=True)

                    for file_entry in manifest.get("contents", {}).get("files", []):
                        try:
                            file_name = Path(file_entry).name
                            target_path = extract_dir / file_name
                            with zf.open(file_entry) as src, open(target_path, "wb") as dst:
                                dst.write(src.read())
                            files_extracted.append(str(target_path))
                            logger.info(f"Extracted: {target_path}")
                        except KeyError:
                            logger.warning(f"File not in bundle: {file_entry}")
                        except Exception as e:
                            logger.warning(f"Failed to extract {file_entry}: {e}")

                return {
                    "session_id": session_id,
                    "files_extracted": files_extracted,
                    "manifest": manifest,
                }

        except zipfile.BadZipFile:
            raise LLMCoreError(f"Invalid bundle file (not a valid ZIP): {bundle_file}")

    # ==========================================================================
    # Phase 7: Configuration Management APIs
    # ==========================================================================

    def get_runtime_config(self, section: str | None = None) -> dict[str, Any]:
        """
        Get current runtime configuration as a dictionary.

        Returns the full or partial runtime configuration. This includes all
        merged values from defaults, config files, environment variables, and
        any runtime modifications.

        Args:
            section: Optional dot-notation path to a specific section.
                     If None, returns the entire configuration.
                     Examples: "providers.openai", "storage.session", "llmcore"

        Returns:
            Configuration dictionary (full or section subset)

        Raises:
            ConfigError: If the specified section does not exist

        Example:
            ```python
            # Get full config
            config = llm.get_runtime_config()

            # Get specific section
            openai_config = llm.get_runtime_config("providers.openai")
            print(f"Default model: {openai_config['default_model']}")

            # Get nested value
            session_type = llm.get_runtime_config("storage.session")["type"]
            ```
        """
        try:
            full_config = self.config.as_dict()

            if section is None:
                return full_config

            # Navigate to the requested section using dot notation
            parts = section.split(".")
            current = full_config
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    raise ConfigError(
                        f"Configuration section '{section}' not found. "
                        f"Available top-level sections: {list(full_config.keys())}"
                    )

            # Ensure we return a dict (or the value if it's a leaf)
            if isinstance(current, dict):
                return current
            else:
                # Return the value wrapped in a dict with the last key
                return {parts[-1]: current}

        except Exception as e:
            if isinstance(e, ConfigError):
                raise
            logger.error(f"Error getting runtime config: {e}", exc_info=True)
            raise ConfigError(f"Failed to get runtime configuration: {e}")

    def set_runtime_config(self, key: str, value: Any) -> None:
        """
        Set a runtime configuration value using dot notation.

        Updates a configuration value in memory. The change takes effect
        immediately but is NOT persisted to the config file automatically.
        Use `sync_config_to_file()` to persist changes.

        **Important**: Some configuration changes may require `reload_config()`
        to take full effect (e.g., changing provider settings).

        Args:
            key: Dot-notation path to the configuration value.
                 Examples: "providers.openai.default_model", "llmcore.log_level"
            value: The new value to set. Type should match expected config schema.

        Raises:
            ConfigError: If the key path is invalid or update fails

        Example:
            ```python
            # Change default model for OpenAI
            llm.set_runtime_config("providers.openai.default_model", "gpt-4-turbo")

            # Change log level
            llm.set_runtime_config("llmcore.log_level", "DEBUG")

            # Persist changes to file
            llm.sync_config_to_file()
            ```

        Note:
            Changes are marked as "dirty" until synced to file.
            Use `diff_config()` to see pending changes.
        """
        try:
            from confy.loader import set_by_dot

            # Get current config as mutable dict
            config_dict = self.config.as_dict()

            # Set the value using dot notation
            set_by_dot(config_dict, key, value)

            # Reload the config with the updated dict as overrides
            # This preserves the layered loading while applying our change
            from confy.loader import Config as ActualConfyConfig

            self.config = ActualConfyConfig(
                defaults=config_dict,  # Use current state as defaults
                file_path=None,  # Don't reload from file
                prefix=None,  # Don't re-apply env vars
                overrides_dict=None,
                # A rebuild must not load a .env file the caller turned off.
                load_dotenv_file=self._load_dotenv_file,
            )

            # Mark config as dirty (modified since last file sync)
            self._runtime_config_dirty = True

            logger.info(f"Set runtime config: {key} = {value!r}")

        except Exception as e:
            logger.error(f"Error setting runtime config: {e}", exc_info=True)
            raise ConfigError(f"Failed to set configuration value '{key}': {e}")

    def set_raw_payload_logging(self, enable: bool) -> None:
        """
        Enable or disable raw payload logging for all providers at runtime.

        When enabled, all request/response payloads to/from LLM providers
        are logged at DEBUG level. Useful for debugging API interactions.

        Args:
            enable: True to enable raw payload logging, False to disable.

        Example:
            ```python
            # Enable raw payload logging for debugging
            llm.set_raw_payload_logging(True)

            # Make API calls - payloads will be logged at DEBUG level
            response = await llm.chat_completion(...)

            # Disable when done
            llm.set_raw_payload_logging(False)
            ```

        Note:
            - Requires log level DEBUG to see the payloads
            - May log sensitive data - use with caution in production
        """
        self._log_raw_payloads_enabled = enable
        self._provider_manager.update_log_raw_payloads_setting(enable)
        search_mgr = getattr(self, "_search_provider_manager", None)
        if search_mgr is not None:
            search_mgr.update_log_raw_payloads_setting(enable)
        logger.info(f"Raw payload logging {'enabled' if enable else 'disabled'}")

    def set_log_level(self, level: str) -> None:
        """
        Set the log level for the llmcore library at runtime.

        Args:
            level: Log level name (DEBUG, INFO, WARNING, ERROR, CRITICAL)

        Example:
            ```python
            llm.set_log_level("DEBUG")  # Enable verbose logging
            llm.set_log_level("WARNING")  # Only warnings and errors
            ```
        """
        import logging as logging_module

        level_int = getattr(logging_module, level.upper(), logging_module.INFO)
        logging_module.getLogger("llmcore").setLevel(level_int)
        self._llmcore_log_level_str = level.upper()
        logger.info(f"LLMCore log level set to: {level.upper()}")

    def diff_config(self) -> dict[str, Any]:
        """
        Compare runtime configuration against the original file configuration.

        Returns a dictionary describing the differences between the current
        in-memory configuration and the configuration that was loaded from
        the config file (at initialization or last reload).

        Returns:
            Dict with keys:
            - 'has_changes': bool - Whether any changes exist
            - 'added': Dict - New keys added at runtime
            - 'removed': Dict - Keys removed at runtime
            - 'modified': Dict - Keys with changed values {key: {'old': v1, 'new': v2}}
            - 'type_changes': Dict - Keys with changed types
            - 'dirty': bool - Whether runtime config has been modified since last sync

        Example:
            ```python
            # Make some changes
            llm.set_runtime_config("providers.openai.default_model", "gpt-4-turbo")

            # See what changed
            diff = llm.diff_config()
            if diff['has_changes']:
                print("Modified values:")
                for key, change in diff['modified'].items():
                    print(f"  {key}: {change['old']} -> {change['new']}")
            ```
        """
        try:
            current_config = self.config.as_dict()
            original_config = self._original_config_dict

            result = {
                "has_changes": False,
                "added": {},
                "removed": {},
                "modified": {},
                "type_changes": {},
                "dirty": self._runtime_config_dirty,
            }

            if DeepDiff is None:
                logger.warning("deepdiff not installed; returning basic comparison")
                result["has_changes"] = current_config != original_config
                return result

            # Use DeepDiff for comprehensive comparison
            diff = DeepDiff(
                original_config,
                current_config,
                ignore_order=True,
                view="tree",
            )

            # Process added values
            if "dictionary_item_added" in diff:
                for item in diff["dictionary_item_added"]:
                    path = self._deepdiff_path_to_dot(item.path())
                    result["added"][path] = item.t2
                    result["has_changes"] = True

            # Process removed values
            if "dictionary_item_removed" in diff:
                for item in diff["dictionary_item_removed"]:
                    path = self._deepdiff_path_to_dot(item.path())
                    result["removed"][path] = item.t1
                    result["has_changes"] = True

            # Process modified values
            if "values_changed" in diff:
                for item in diff["values_changed"]:
                    path = self._deepdiff_path_to_dot(item.path())
                    result["modified"][path] = {
                        "old": item.t1,
                        "new": item.t2,
                    }
                    result["has_changes"] = True

            # Process type changes
            if "type_changes" in diff:
                for item in diff["type_changes"]:
                    path = self._deepdiff_path_to_dot(item.path())
                    result["type_changes"][path] = {
                        "old_type": type(item.t1).__name__,
                        "new_type": type(item.t2).__name__,
                        "old": item.t1,
                        "new": item.t2,
                    }
                    result["has_changes"] = True

            return result

        except Exception as e:
            logger.error(f"Error computing config diff: {e}", exc_info=True)
            raise ConfigError(f"Failed to compute configuration diff: {e}")

    def _deepdiff_path_to_dot(self, path: str) -> str:
        """
        Convert DeepDiff path format to dot notation.

        DeepDiff paths look like: "root['providers']['openai']['default_model']"
        We convert to: "providers.openai.default_model"
        """
        import re

        # Remove 'root' prefix and brackets
        path = path.replace("root", "")
        # Match patterns like ['key'] or [0]
        parts = re.findall(r"\['([^']+)'\]|\[(\d+)\]", path)
        # Flatten and filter empty strings
        return ".".join(p[0] or p[1] for p in parts)

    def sync_config_to_file(self, path: str | None = None) -> str:
        """
        Write current runtime configuration to a TOML file.

        Persists the current in-memory configuration to disk. This allows
        saving runtime modifications made via `set_runtime_config()`.

        Args:
            path: Optional path to write the config file.
                  If None, uses the user config path: ~/.config/llmcore/config.toml

        Returns:
            The path to the written config file

        Raises:
            ConfigError: If writing fails or tomli_w is not installed

        Example:
            ```python
            # Make changes
            llm.set_runtime_config("providers.openai.default_model", "gpt-4-turbo")

            # Save to default location
            saved_path = llm.sync_config_to_file()
            print(f"Config saved to: {saved_path}")

            # Save to custom location
            llm.sync_config_to_file("/path/to/my/config.toml")
            ```
        """
        if tomli_w is None:
            raise ConfigError(
                "tomli-w is required for writing TOML files. Install with: pip install tomli-w"
            )

        try:
            from pathlib import Path

            # Determine output path
            if path:
                output_path = Path(path).expanduser()
            else:
                # Default to user config location
                output_path = Path("~/.config/llmcore/config.toml").expanduser()

            # Ensure parent directory exists
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Get current config
            config_dict = self.config.as_dict()

            # Write to file
            with open(output_path, "wb") as f:
                tomli_w.dump(config_dict, f)

            # Update state
            self._config_file_path = str(output_path.absolute())
            self._original_config_dict = config_dict.copy()
            self._runtime_config_dirty = False

            logger.info(f"Configuration synced to file: {output_path}")
            return str(output_path)

        except Exception as e:
            logger.error(f"Error syncing config to file: {e}", exc_info=True)
            raise ConfigError(f"Failed to write configuration file: {e}")

    async def reload_config_from_file(self, path: str | None = None) -> None:
        """
        Reload configuration from file, discarding runtime changes.

        Re-reads the configuration file and reinitializes all components.
        Any runtime modifications made via `set_runtime_config()` are lost.
        Transient state (in-memory sessions, context info) is preserved.

        Args:
            path: Optional path to config file.
                  If None, uses the originally loaded config path or user default.

        Raises:
            ConfigError: If reload fails

        Example:
            ```python
            # Make changes that you want to discard
            llm.set_runtime_config("providers.openai.default_model", "gpt-4-turbo")

            # Reload from file (discards the change above)
            await llm.reload_config_from_file()
            ```

        Note:
            This method calls `reload_config()` internally with proper
            state preservation.
        """
        try:
            # Determine config file path
            config_path = path or self._config_file_path

            # Preserve transient state
            saved_sessions = self._transient_sessions_cache.copy()
            saved_context_info = self._transient_last_interaction_info_cache.copy()

            logger.info(f"Reloading configuration from: {config_path or 'defaults'}")

            # Re-initialize with the config file
            await self._initialize_from_config(
                config_overrides=None,
                config_file_path=config_path,
                env_prefix="LLMCORE",
            )

            # Restore transient state
            self._transient_sessions_cache = saved_sessions
            self._transient_last_interaction_info_cache = saved_context_info

            logger.info(
                f"Configuration reloaded. Restored {len(saved_sessions)} transient sessions."
            )

        except Exception as e:
            logger.error(f"Error reloading config from file: {e}", exc_info=True)
            raise ConfigError(f"Failed to reload configuration: {e}")

    @staticmethod
    def _find_dotenv_file() -> str | None:
        """The ``.env`` file the configuration loader will pick up, if any.

        The same search the loader runs: the current directory, then each
        parent, first match wins.
        """
        try:
            from dotenv import find_dotenv
        except ImportError:  # pragma: no cover - confy depends on python-dotenv
            return None
        return find_dotenv(usecwd=True) or None

    @staticmethod
    def _find_ignored_environment_variables(
        config_class: Any, env_prefix: str | None, **sources: Any
    ) -> list[Any]:
        """Variables carrying ``env_prefix`` that were stored under a key nothing reads.

        The configuration is built twice more, with and without the
        environment, and only when such variables exist. A failure here is
        logged and reported as "none found": it must not stop startup.
        """
        if not env_prefix:
            return []
        from .config.environment import find_ignored_variables, is_read_directly

        marker = env_prefix.rstrip("_").upper() + "_"
        names = [
            name
            for name in os.environ
            if name.upper().startswith(marker) and not is_read_directly(name)
        ]
        if not names:
            return []
        try:
            # The .env file, if any, is already in the environment.
            loaded = config_class(prefix=env_prefix, load_dotenv_file=False, **sources)
            bare = config_class(prefix=None, load_dotenv_file=False, **sources)
            return find_ignored_variables(
                loaded.as_dict(), bare.as_dict(), names, prefix=env_prefix
            )
        except Exception:
            logger.debug("Could not check environment variables", exc_info=True)
            return []

    def get_ignored_environment_variables(self) -> list[str]:
        """Return the ``LLMCORE_*`` variables that are set and changed no setting.

        The loader maps a variable onto a key by its name, and a name that
        maps onto nothing is not an error: the value is stored under a key
        nothing reads. ``LLMCORE_LOG_LEVEL`` is one (the setting is
        ``llmcore.log_level``, spelled ``LLMCORE_LLMCORE__LOG_LEVEL``). Each
        variable returned here was also reported in a warning when the
        instance was configured, with the spelling that works when there is
        exactly one setting it resembles.

        A variable is not listed when it set a real key, when it repeats a
        value already in effect, or when it is one the code reads itself.

        Returns:
            The variable names, sorted. Names only, never values.

        Example:
            >>> llm.get_ignored_environment_variables()
            ['LLMCORE_LOG_LEVEL']
        """
        return [ignored.name for ignored in self._ignored_environment_variables]

    def get_dotenv_file_path(self) -> str | None:
        """Return the ``.env`` file that was loaded when this instance was configured.

        ``None`` when no such file was found, or when the instance was created
        with ``load_dotenv_file=False``. A provider that has a key you did not
        set usually got it from this file.

        Example:
            >>> llm = await LLMCore.create()
            >>> llm.get_dotenv_file_path()
            '/home/me/projects/app/.env'
        """
        return self._dotenv_file_path

    def get_config_file_path(self) -> str | None:
        """
        Get the path to the currently loaded configuration file.

        Returns:
            The absolute path to the explicitly selected or last saved file,
            or None if no such file was selected.

        Example:
            ```python
            path = llm.get_config_file_path()
            if path:
                print(f"Config loaded from: {path}")
            else:
                print("Using default configuration only")
            ```
        """
        return self._config_file_path

    def get_default_config_path(self) -> str:
        """
        Get the default user configuration file path.

        Returns:
            Path to ~/.config/llmcore/config.toml (expanded)

        Example:
            ```python
            default_path = llm.get_default_config_path()
            if not Path(default_path).exists():
                llm.sync_config_to_file(default_path)
            ```
        """
        from pathlib import Path

        return str(Path("~/.config/llmcore/config.toml").expanduser())

    def is_config_dirty(self) -> bool:
        """
        Check if runtime configuration has unsaved changes.

        Returns:
            True if configuration has been modified since last file sync.

        Example:
            ```python
            llm.set_runtime_config("llmcore.log_level", "DEBUG")
            assert llm.is_config_dirty()  # True

            llm.sync_config_to_file()
            assert not llm.is_config_dirty()  # False
            ```
        """
        return self._runtime_config_dirty


# =============================================================================
# Routing facade
# =============================================================================


class RoutingFacade:
    """Inspect routing and dispatch host-prepared guarded phases.

    Exists because opaque routing is a support burden. A feature that silently
    changes which vendor served a request has to be able to answer "why did it
    pick that?", and the answer must not require reading logs or enabling
    debug output.
    """

    def __init__(self, core: LLMCore) -> None:
        self._core = core

    supports_prepared_input_failover = True
    supports_prepared_pool_cooldowns = True
    supports_prepared_pool_schedule = True

    def guarded_pool_retry_at_ms(self, error: BaseException) -> int | None:
        """Compute the original deadline for a verified pre-answer SDK 429."""
        if (rejection := pooled_fallback_error(error)) is None:
            return None
        delay = rejection.retry_after_seconds
        if delay is None:
            delay = self._core._routing_manager.settings.cooldown_for(FailureKind.RATE_LIMIT)
        if delay is None or not isfinite(delay) or delay <= 0:
            return None
        deadline = (time.time() + delay) * 1000
        return ceil(deadline) if deadline <= _MAX_COOLDOWN_EPOCH_MS else None

    async def execute_prepared_guarded_pool(
        self,
        pool: str,
        request: RoutingRequest,
        runner: Callable[[BaseProvider, Target, dict[str, Any]], Awaitable[Any]],
        *,
        rejected_members: tuple[tuple[str, str], ...] = (),
        served_member: tuple[str, str] | None = None,
        input_limit_failover: bool = False,
        input_rejections: tuple[LocalInputLimitRejection, ...] = (),
        expected_destinations: Mapping[str, str] | None = None,
        cooldown_deadlines: Mapping[str, int] | None = None,
        request_schedule: RequestSchedule | None = None,
    ) -> RoutingResult:
        """Route a host-prepared phase without reconstructing its messages.

        The runner uses guarded dispatch and waits for the full verified reply.
        Supply rejected members only after verifying durable evidence of a
        pre-answer SDK rate-limit rejection for this exact request. When
        ``input_limit_failover`` is enabled, ``input_rejections`` restores the
        host's verified native input-limit receipts from the same phase.
        Both kinds of rejection count against the original pool attempt limit.
        Recover affinity with the last member confirmed for the same session.
        Recovery can also restore verified cooldown deadlines across phases
        when the complete expected destination map still matches the pool.
        Supply the runner's request schedule to consider its live pool
        cooldowns during selection. The runner acquires the selected slot.
        """
        manager = self._core._routing_manager
        if expected_destinations is not None or cooldown_deadlines is not None:
            await self._core._restore_guarded_pool_cooldowns(pool, cooldown_deadlines or {}, expected_destinations)
        schedule_cooldowns = (
            self._core._guarded_pool_schedule_cooldowns(pool, request_schedule) if request_schedule is not None else None
        )

        async def dispatch(provider, target, params):
            options = self._core._filter_provider_kwargs(provider, target.model, params, settings=manager.settings, from_pool=True)
            return await runner(provider, target, options)

        return await manager.execute(
            request, dispatch, pool=pool, guarded_pool=True, guarded_rejected_members=rejected_members,
            guarded_served_member=served_member, guarded_input_limit_failover=input_limit_failover,
            guarded_input_rejections=input_rejections,
            guarded_schedule_cooldowns=schedule_cooldowns,
        )

    # -- introspection ---------------------------------------------------

    def pools(self) -> dict[str, list[str]]:
        """Configured pools and their members.

        Example:
            ```python
            llm.routing.pools()
            # {'main': ['anthropic:claude-opus-5-5?effort=high', 'openai:gpt-5.4']}
            ```
        """
        return self._core._routing_manager.pools()

    def lanes(self) -> dict[str, str]:
        """Configured lanes and what each one points at."""
        return self._core._routing_manager.lanes()

    def profiles(self) -> dict[str, dict[str, Any]]:
        """Configured parameter profiles."""
        return self._core._routing_manager.profiles()

    def classifiers(self) -> list[str]:
        """The classifier chain, in the order it will actually run.

        Not the order from config: llmcore reorders it cheapest-first and, within
        a cost band, instructions before guesses.
        """
        return self._core._routing_manager.classifier_chain().names()

    def transforms(self) -> list[str]:
        """The transform chain, in order."""
        return self._core._routing_manager.transform_chain().names()

    def settings(self) -> dict[str, Any]:
        """The resolved routing settings, after config and environment."""
        from dataclasses import asdict

        resolved = asdict(self._core._routing_manager.settings)
        resolved["cooldowns"] = {
            str(kind): seconds for kind, seconds in resolved["cooldowns"].items()
        }
        return {key: (str(value) if hasattr(value, "value") else value) for key, value in resolved.items()}

    # -- health ----------------------------------------------------------

    def health(self) -> dict[str, dict[str, Any]]:
        """Per-target health: cooldowns, latency, failures, balance.

        What to read when a pool is behaving oddly. ``cooldown_remaining`` is
        in seconds, and ``unusable`` means an auth failure benched the target
        for the life of the process.
        """
        return self._core._routing_manager.health()

    async def clear_health(self, target: str | None = None) -> None:
        """Forget recorded health for one target, or all of them.

        The honest escape hatch for the case the design otherwise handles
        badly: you have topped up an account or fixed a key, and you should not
        have to restart the process to escape an ``unusable`` mark.

        Args:
            target: A target key (``"openai:gpt-5.4"``), or ``None`` for all.
        """
        await self._core._routing_manager.state.clear(target)

    async def probe_balances(self) -> dict[str, dict[str, Any]]:
        """Ask each pool member's provider for its remaining balance.

        Most vendors expose none, and those come back ``known: false`` rather
        than being omitted — "we asked and nobody knows" and "we did not ask"
        are different facts, and only the first justifies ranking a target
        below one with a known balance.
        """
        return await self._core._routing_manager.probe_balances()

    # -- explain ---------------------------------------------------------

    async def explain(
        self,
        message: str,
        *,
        system_message: str | None = None,
        session_id: str | None = None,
        target: str | None = None,
        pool: str | None = None,
        lane: str | None = None,
        profile: str | None = None,
        complexity: str | None = None,
        effort: str | None = None,
        tools: list[Tool] | None = None,
    ) -> RoutingPlan:
        """Decide where a message *would* go, without sending it.

        Runs the classifier chain for real — so a chain containing a paid
        classifier will make that one cheap call — but never calls the target
        model.

        Example:
            ```python
            plan = await llm.routing.explain("summarise this file")
            print(plan.summary())
            # lane=trivial via heuristic(0.65) pool=cheap -> gemini:gemini-3.8-flash ~$0.0004
            for candidate in plan.candidates:
                if not candidate.eligible:
                    print(candidate.target.spec(), "skipped:", candidate.reason)
            ```

        Returns:
            A :class:`~llmcore.routing.RoutingPlan`.
        """
        request = self._core._build_routing_request(
            message,
            system_message=system_message,
            session_id=session_id,
            tools=tools,
            hints={
                "target": target,
                "lane": lane,
                "complexity": complexity,
                "effort": effort,
            },
        )
        return await self._core._routing_manager.plan(
            request, target=target, pool=pool, lane=lane, profile=profile
        )

    async def why(self, message: str, **kwargs: Any) -> str:
        """:meth:`explain`, rendered as readable lines.

        For the CLI and for a quick look in a REPL, where a dataclass repr is
        the wrong shape.
        """
        plan = await self.explain(message, **kwargs)
        lines = [plan.summary()]
        if plan.classification is not None:
            rationale = plan.classification.rationale or "no rationale given"
            lines.append(f"  classifier: {plan.classification.source} — {rationale}")
        for candidate in plan.candidates:
            mark = "->" if plan.chosen and candidate.target.key == plan.chosen.key else "  "
            if candidate.eligible:
                score = f" score={candidate.score:.4g}" if candidate.score is not None else ""
                lines.append(f"  {mark} {candidate.target.spec()}{score}")
            else:
                lines.append(f"     {candidate.target.spec()} — skipped: {candidate.reason}")
        for note in plan.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)
