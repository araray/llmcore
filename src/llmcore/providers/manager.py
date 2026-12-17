# src/llmcore/providers/manager.py
"""
Provider Manager for LLMCore.

Handles the dynamic loading and management of LLM provider instances based on configuration.

UPDATED: Added log_raw_payloads parameter to __init__ for explicit control from LLMCore.
UPDATED: Added async initialize() method for future async provider initialization needs.
"""

import asyncio
import logging
import os
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping
from copy import deepcopy
from functools import partial
from importlib import import_module
from types import MappingProxyType
from typing import Any

# Assume ConfyConfig type for hinting
try:
    from confy.loader import Config as ConfyConfig
except ImportError:
    ConfyConfig = dict[str, Any]  # type: ignore


from ..exceptions import ConfigError, ProviderDependencyError, ProviderError
from .base import BaseProvider, ContextPayload, ModelCardLookup

from .retry_scope import owns_retries

logger = logging.getLogger(__name__)

ProviderAPIKeyResolver = Callable[[str, str, Mapping[str, Any]], str | None]
PROVIDER_MAP: dict[str, type[BaseProvider]]

# --- Mapping from config provider name string to class ---
# Native providers have dedicated implementations.  OpenAI-compatible
# services (DeepSeek, xAI, etc.) reuse OpenAIProvider with a
# custom ``base_url``.  The "google" alias maps to GeminiProvider for
# configs that use ``[providers.google]`` instead of ``[providers.gemini]``.
_BUILTIN_PROVIDER_TYPES: dict[str, tuple[str, str]] = {
    # Native providers
    "ollama": (".ollama_provider", "OllamaProvider"),
    "openai": (".openai_provider", "OpenAIProvider"),
    "anthropic": (".anthropic_provider", "AnthropicProvider"),
    "deepseek": (".deepseek_provider", "DeepSeekProvider"),
    "gemini": (".gemini_provider", "GeminiProvider"),
    "openrouter": (".openrouter_provider", "OpenRouterProvider"),
    "poe": (".poe_provider", "PoeProvider"),
    "vllm": (".vllm_provider", "VLLMProvider"),
    "mistral": (".mistral_provider", "MistralProvider"),
    "huggingface": (".huggingface_provider", "HuggingFaceProvider"),
    "kimi": (".kimi_provider", "KimiProvider"),
    "deepinfra": (".deepinfra_provider", "DeepInfraProvider"),
    "gpuai": (".gpuai_provider", "GpuAiProvider"),
    # Z.ai (Zhipu AI) — GLM family of models.
    "zai": (".zai_provider", "ZaiProvider"),
    # FriendliAI: Model APIs (serverless), Dedicated Endpoints, and Container.
    "friendli": (".friendli_provider", "FriendliProvider"),
    # fal.ai: generative-media marketplace (image/video/audio) behind one
    # queue. Media-only — chat_completion() intentionally raises.
    "fal": (".fal_provider", "FalProvider"),
    # ElevenLabs: voice/audio provider (TTS, streaming TTS, STT, SFX, music,
    # voice design). Media-only — chat_completion() intentionally raises.
    "elevenlabs": (".elevenlabs_provider", "ElevenLabsProvider"),
    # Replicate: one generic prediction adapter for the whole catalog, driven
    # by each model's published schema. Media-only.
    "replicate": (".replicate_provider", "ReplicateProvider"),
    # Higgsfield: generative image/video (Soul, plus hosted Kling and Hailuo)
    # behind one async request API. Media-only.
    "higgsfield": (".higgsfield_provider", "HiggsfieldProvider"),
    # Deepgram: speech/audio provider (STT/TTS/Voice Agent) — native SDK.
    "deepgram": (".deepgram_provider", "DeepgramProvider"),
    # Command Code: one key for 110+ models over three wire protocols, routed
    # per model from the live catalog (see commandcode_provider).
    "commandcode": (".commandcode_provider", "CommandCodeProvider"),
    "command_code": (".commandcode_provider", "CommandCodeProvider"),
    "command-code": (".commandcode_provider", "CommandCodeProvider"),
    # TypeSafe.ai: System One typed-judgment provider (noul/choice/score) —
    # not a chat API; the real surface is TypeSafeProvider.system_one().
    "typesafe": (".typesafe_provider", "TypeSafeProvider"),
    # Alias for TypeSafe: jev (the model family).
    "jev": (".typesafe_provider", "TypeSafeProvider"),
    # Alias: moonshot → kimi (Moonshot AI is the vendor; Kimi is the brand).
    "moonshot": (".kimi_provider", "KimiProvider"),
    # Alias for fal.ai: fal_ai.
    "fal_ai": (".fal_provider", "FalProvider"),
    # Alias for ElevenLabs: eleven_labs.
    "eleven_labs": (".elevenlabs_provider", "ElevenLabsProvider"),
    # Aliases for FriendliAI: friendliai (brand) / friendli_ai.
    "friendliai": (".friendli_provider", "FriendliProvider"),
    "friendli_ai": (".friendli_provider", "FriendliProvider"),
    # Aliases for Z.ai: glm (brand) and zhipu/zhipuai/bigmodel (vendor).
    "glm": (".zai_provider", "ZaiProvider"),
    "zhipu": (".zai_provider", "ZaiProvider"),
    "zhipuai": (".zai_provider", "ZaiProvider"),
    "bigmodel": (".zai_provider", "ZaiProvider"),
    # Alias: google → gemini
    "google": (".gemini_provider", "GeminiProvider"),
    # OpenAI-compatible providers
    "xai": (".openai_provider", "OpenAIProvider"),
    "groq": (".openai_provider", "OpenAIProvider"),
    "together": (".openai_provider", "OpenAIProvider"),
}
_PROVIDER_CLASS_MODULES = {name: module for module, name in _BUILTIN_PROVIDER_TYPES.values()}
_BUILTIN_MODEL_CARD_NAMESPACES = {
    "DeepSeekProvider": "deepseek",
    "KimiProvider": "kimi",
    "OpenRouterProvider": "openrouter",
}


def provider_type_names() -> tuple[str, ...]:
    """List registered provider types without importing their adapters."""
    return tuple(globals().get("PROVIDER_MAP", _BUILTIN_PROVIDER_TYPES))


def get_provider_type(name: str | None) -> type[BaseProvider] | None:
    """Return the adapter for a registered type, importing that adapter on demand."""
    if name is None:
        return None
    if "PROVIDER_MAP" in globals():
        return globals()["PROVIDER_MAP"].get(name)
    if spec := _BUILTIN_PROVIDER_TYPES.get(name):
        module, class_name = spec
        return getattr(import_module(module, __package__), class_name)
    return None


def provider_model_card_namespace(name: str | None) -> str | None:
    """Return a registered type's card namespace without importing its adapter.

    The type name is the default namespace. Adapters with a fixed namespace
    may share it across aliases. A runtime registration uses its class's
    `model_card_provider` attribute. Unknown types return None.
    """
    if name is None:
        return None
    if (adapters := globals().get("PROVIDER_MAP")) is not None:
        adapter = adapters.get(name)
        return (getattr(adapter, "model_card_provider", None) or name) if adapter is not None else None
    if spec := _BUILTIN_PROVIDER_TYPES.get(name):
        _, class_name = spec
        return _BUILTIN_MODEL_CARD_NAMESPACES.get(class_name, name)
    return None


def __getattr__(name: str) -> Any:
    if name == "PROVIDER_MAP":
        # Keep the original dictionary API for extensions that edit the registry.
        adapters = {
            key: getattr(import_module(module, __package__), class_name)
            for key, (module, class_name) in _BUILTIN_PROVIDER_TYPES.items()
        }
        return globals().setdefault(name, adapters)
    if module := _PROVIDER_CLASS_MODULES.get(name):
        return getattr(import_module(module, __package__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(globals().keys() | _PROVIDER_CLASS_MODULES.keys() | {"PROVIDER_MAP"})


# Runtime aliases: when a caller requests a provider by an alternative
# name (e.g. ``get_provider("google")``), resolve it to the canonical
# instance name (``"gemini"``) that appears in ``[providers.*]`` config.
# This is independent of ``PROVIDER_MAP`` which only governs *class*
# selection during init.
_PROVIDER_INSTANCE_ALIASES: dict[str, str] = {
    "google": "gemini",
    "moonshot": "kimi",
    "glm": "zai",
    "zhipu": "zai",
    "zhipuai": "zai",
    "bigmodel": "zai",
    "jev": "typesafe",
    "command_code": "commandcode",
    "command-code": "commandcode",
    "fal_ai": "fal",
    "eleven_labs": "elevenlabs",
    "friendliai": "friendli",
    "friendli_ai": "friendli",
}


def startup_provider_names(names: Iterable[str] | None) -> frozenset[str] | None:
    """Normalize an optional set of configured instances for initial loading."""
    if names is None:
        return None
    if not isinstance(names, Iterable) or isinstance(names, (str, bytes, Mapping)):
        raise ConfigError("startup_providers must contain configured provider names")
    values = tuple(names)
    if any(not isinstance(name, str) or not name.strip() for name in values):
        raise ConfigError("startup_providers must contain nonempty provider names")
    return frozenset(name.strip().lower() for name in values)


# Well-known defaults for providers that reuse OpenAIProvider.
# Keys must match the ``PROVIDER_MAP`` section names above.
# ``env_var``  - conventional environment variable for the API key
# ``base_url`` - vendor API endpoint (required, since the default
#                OpenAI base URL is wrong for these services)
_OPENAI_COMPATIBLE_DEFAULTS: dict[str, dict[str, str]] = {
    "xai": {
        "env_var": "XAI_API_KEY",
        "base_url": "https://api.x.ai/v1",
    },
    "groq": {
        "env_var": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "together": {
        "env_var": "TOGETHER_API_KEY",
        # api.together.xyz still serves chat but not /responses (404); the
        # canonical host is api.together.ai (Together docs and SDK v3).
        "base_url": "https://api.together.ai/v1",
    },
}


def _configured_provider_settings(instance: str, provider_type: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Resolve typed compatible endpoints before selecting a credential."""
    config = dict(settings)
    compatible_type = instance if provider_type == "openai" and instance in _OPENAI_COMPATIBLE_DEFAULTS else provider_type
    compatible = _OPENAI_COMPATIBLE_DEFAULTS.get(compatible_type)
    if compatible:
        config.setdefault("base_url", compatible["base_url"])
    if provider_type == "openai" or compatible:
        config["_provider_type"] = compatible_type
    # An empty variable name deliberately disables conventional lookup here.
    if config.get("api_key") or config.get("api_key_env_var") is not None:
        return config

    candidates = []
    # A reserved vendor name must not supply another vendor's credential.
    if (instance != provider_type or compatible) and (instance not in provider_type_names() or instance == compatible_type):
        candidates.append(f"{instance.upper()}_API_KEY")
    if compatible:
        candidates.append(compatible["env_var"])
    for variable in dict.fromkeys(candidates):
        if key := os.environ.get(variable):
            config["api_key"] = key
            logger.debug("Loaded API key for '%s' from environment variable '%s'.", instance, variable)
            break
    return config


class ProviderManager:
    """
    Manages the initialization and access to LLM providers.

    Reads configuration, instantiates configured providers, and provides
    access to them. It handles flexible API key management and passes the
    global raw payload logging setting to each provider instance.

    UPDATED: Now accepts an optional log_raw_payloads parameter for explicit
    control from LLMCore.create(), while maintaining backward compatibility.
    """

    _providers: dict[str, BaseProvider]
    _ephemeral_instances: set[str]
    _config: ConfyConfig
    _default_provider_name: str
    _event_logger: Any | None
    _log_raw_payloads_override: bool | None
    _initialized: bool

    def __init__(
        self,
        config: ConfyConfig,
        log_raw_payloads: bool = False,
        event_logger: Any | None = None,
        *,
        api_key_resolver: ProviderAPIKeyResolver | None = None,
        model_card_lookup: ModelCardLookup | None = None,
        require_default_provider: bool = True,
        startup_providers: Iterable[str] | None = None,
        _defer_configured_load: bool = False,
    ):
        """
        Initializes the ProviderManager and loads configured providers.

        Args:
            config: The main LLMCore configuration object (ConfyConfig instance).
            log_raw_payloads: Optional flag to enable raw payload logging for all
                             providers. This parameter takes precedence over the
                             config value 'llmcore.log_raw_payloads'. Default is False.
            event_logger: Optional structured event logger with a log_event()
                          method. When provided, provider retry and warm-up
                          lifecycle events are emitted.
            api_key_resolver: Optional missing-key resolver accepting the configured instance,
                              provider type, and effective provider settings.
            model_card_lookup: Optional exact-namespace lookup in this client's card library.
            require_default_provider: Require the configured default to load at startup.
            startup_providers: Configured instances to initialize at startup, or None for all.

        Raises:
            ConfigError: If the default provider is not configured or supported.
            ProviderError: If a configured provider fails to initialize.
        """
        self._config = config
        self._providers = {}
        self._missing_dependencies: dict[str, tuple[str, str]] = {}
        # Instances registered at runtime by a subsystem (media adapters, remote
        # compute runtimes) rather than loaded from [providers.*].
        self._ephemeral_instances: set[str] = set()
        self._log_raw_payloads_override = log_raw_payloads
        self._event_logger = event_logger
        self._initialized = False
        self._warm_up_complete = False
        self._closing = False
        self._require_default_provider = require_default_provider
        self._startup_providers = startup_provider_names(startup_providers)
        self._default_provider_name = self._config.get("llmcore.default_provider", "ollama").lower()
        logger.debug(
            f"ProviderManager initialized. Default provider set to '{self._default_provider_name}'."
        )

        self._api_key_resolver = api_key_resolver
        self._model_card_lookup = model_card_lookup
        if not _defer_configured_load:
            self._load_configured_providers()
            self._validate_default_provider()

    @classmethod
    async def create(
        cls,
        config: ConfyConfig,
        log_raw_payloads: bool = False,
        event_logger: Any | None = None,
        *,
        api_key_resolver: ProviderAPIKeyResolver,
        model_card_lookup: ModelCardLookup | None = None,
        require_default_provider: bool = True,
        startup_providers: Iterable[str] | None = None,
    ) -> "ProviderManager":
        """Construct configured providers with blocking credential reads off the event loop."""
        from .._cleanup import finish_cleanup

        manager = cls(
            config, log_raw_payloads, event_logger,
            api_key_resolver=api_key_resolver, model_card_lookup=model_card_lookup,
            require_default_provider=require_default_provider, startup_providers=startup_providers,
            _defer_configured_load=True,
        )
        try:
            for section_name, settings in manager._startup_provider_entries():
                await manager._load_configured_provider_async(section_name, settings, api_key_resolver, replace=True)
            manager._validate_default_provider()
        except asyncio.CancelledError as cancellation:
            await finish_cleanup(manager.close_providers(), cancellation=cancellation)
            raise
        except Exception:
            await finish_cleanup(manager.close_providers())
            raise
        return manager

    def _validate_default_provider(self) -> None:
        if not self._providers:
            logger.warning("No provider instances were successfully loaded.")
        if self._require_default_provider and self._default_provider_name not in self._providers:
            if dependency := self._missing_dependencies.get(self._default_provider_name):
                raise ProviderDependencyError(*dependency, instance=self._default_provider_name)
            raise ConfigError(
                f"Default provider '{self._default_provider_name}' is not configured or failed to load. "
                f"Loaded provider instances: {list(self._providers.keys())}"
            )

        self._initialized = True

    async def initialize(self) -> None:
        """Run optional async provider setup tasks.

        Providers are constructed in ``__init__`` or ``create``. This method is
        reserved for additive async lifecycle work such as provider warm-up. It
        is idempotent and safe to call multiple times.
        """
        if self._warm_up_complete:
            logger.debug("ProviderManager async initialize() already complete")
            return

        warm_up_enabled = self._config.get("llmcore.provider_warm_up_enabled", False)
        strict = self._config.get("llmcore.provider_warm_up_strict", False)
        if not warm_up_enabled:
            self._warm_up_complete = True
            self._log_provider_event(
                category="lifecycle",
                event_type="provider_warm_up_skipped",
                data={
                    "component": "providers.manager",
                    "enabled": False,
                    "strict": bool(strict),
                    "provider_count": len(self._providers),
                },
                severity="debug",
                tags=["provider", "warm_up"],
            )
            logger.debug("Provider warm-up disabled; async initialize() complete")
            return

        for provider_name, provider in self._providers.items():
            started_at = time.perf_counter()
            component = f"providers.{provider_name}"
            self._log_provider_event(
                category="lifecycle",
                event_type="provider_warm_up_started",
                data={
                    "provider_name": provider_name,
                    "component": component,
                    "strict": bool(strict),
                },
                severity="debug",
                tags=["provider", "warm_up"],
            )
            try:
                logger.debug("Warming up provider instance '%s'", provider_name)
                await provider.warm_up()
            except Exception as e:
                duration_ms = (time.perf_counter() - started_at) * 1000.0
                self._log_provider_event(
                    category="lifecycle",
                    event_type="provider_warm_up_failed",
                    data={
                        "provider_name": provider_name,
                        "component": component,
                        "strict": bool(strict),
                        "success": False,
                        "duration_ms": duration_ms,
                        "error_type": type(e).__name__,
                        "error_message": str(e),
                    },
                    severity="error" if strict else "warning",
                    tags=["provider", "warm_up"],
                )
                message = f"Provider '{provider_name}' warm-up failed: {e}"
                if strict:
                    raise ProviderError(provider_name, message) from e
                logger.warning(message)
            else:
                duration_ms = (time.perf_counter() - started_at) * 1000.0
                self._log_provider_event(
                    category="lifecycle",
                    event_type="provider_warm_up_completed",
                    data={
                        "provider_name": provider_name,
                        "component": component,
                        "strict": bool(strict),
                        "success": True,
                        "duration_ms": duration_ms,
                    },
                    severity="info",
                    tags=["provider", "warm_up"],
                )

        self._warm_up_complete = True
        logger.debug("ProviderManager async initialize() complete")

    async def chat_completion_with_retry(
        self,
        provider: BaseProvider,
        *,
        context: ContextPayload,
        model: str | None = None,
        stream: bool = False,
        tools: list[Any] | None = None,
        tool_choice: str | None = None,
        tracer: Any | None = None,
        operation: str = "chat_completion",
        raise_unexpected: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """Call a provider with config-driven retry for transient failures.

        ``ProviderError.retryable`` is the contract boundary: providers can set
        it explicitly, while legacy providers benefit from the inference in
        :class:`ProviderError`.  The policy is ``[llmcore] provider_retry_*``:
        three attempts in total by default for 429/5xx/timeout-like failures,
        and no retry for auth, config, context, or model errors.

        This method owns the retries of the call: while it runs, the vendor SDK
        underneath makes one attempt per request (see
        :mod:`llmcore.providers.retry_scope`), so the number of requests is the
        number of attempts configured here and not a multiple of it.

        Args:
            raise_unexpected: When true, an exception that is not a
                ``ProviderError`` (a ``ValueError`` for an unsupported
                parameter, a ``ContextLengthError``) is raised unchanged and
                not retried. When false it is wrapped in a ``ProviderError``.
        """
        target_model = model or getattr(provider, "default_model", None)
        invoke = partial(
            provider.chat_completion, context=context, model=target_model,
            stream=stream, tools=tools, tool_choice=tool_choice, **kwargs,
        )
        return await self._run_chat_attempts(
            provider, target_model, stream, invoke,
            tracer=tracer, operation=operation, raise_unexpected=raise_unexpected,
        )

    @owns_retries
    async def _run_chat_attempts(
        self,
        provider: BaseProvider,
        target_model: str | None,
        stream: bool,
        invoke: Callable[[], Awaitable[dict[str, Any] | AsyncGenerator[dict[str, Any], None]]],
        *,
        tracer: Any | None = None,
        operation: str = "chat_completion",
        raise_unexpected: bool = False,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """Apply the same retry policy to direct and host-admitted dispatch."""
        from ..tracing import add_span_attributes, create_span, record_span_exception

        retry_config = self._get_retry_policy()
        provider_name = provider.get_name()
        call_started_at = time.perf_counter()

        with create_span(tracer, f"provider.{operation}") as span:
            if span:
                add_span_attributes(
                    span,
                    {
                        "provider.name": provider_name,
                        "provider.model": target_model,
                        "provider.retry.enabled": retry_config["enabled"],
                        "provider.retry.max_attempts": retry_config["max_attempts"],
                    },
                )

            attempts = 0
            last_error: ProviderError | None = None
            while attempts < retry_config["max_attempts"]:
                attempts += 1
                try:
                    response = await invoke()
                    if span:
                        add_span_attributes(
                            span,
                            {
                                "provider.retry.attempts": attempts,
                                "provider.retry.succeeded_after_retry": attempts > 1,
                            },
                        )
                    if attempts > 1:
                        self._log_provider_event(
                            category="llm",
                            event_type="provider_retry_succeeded",
                            data=self._provider_retry_event_data(
                                provider_name=provider_name,
                                model_name=target_model,
                                operation=operation,
                                attempt=attempts,
                                retry_config=retry_config,
                                duration_ms=(time.perf_counter() - call_started_at) * 1000.0,
                                stream=stream,
                            ),
                            severity="info",
                            tags=["provider", "retry"],
                        )
                    return response

                except ProviderError as exc:
                    error = exc
                    self._complete_provider_error_context(error, provider_name, target_model)
                except Exception as exc:
                    if raise_unexpected:
                        raise
                    error = ProviderError(
                        provider_name,
                        str(exc),
                        model_name=target_model,
                        original_exception=exc,
                    )

                last_error = error
                if not self._should_retry_provider_error(error, attempts, retry_config):
                    exhausted = attempts >= retry_config["max_attempts"]
                    self._log_provider_event(
                        category="llm",
                        event_type=(
                            "provider_retry_exhausted"
                            if exhausted and error.retryable
                            else "provider_retry_not_attempted"
                        ),
                        data=self._provider_retry_event_data(
                            provider_name=provider_name,
                            model_name=target_model,
                            operation=operation,
                            attempt=attempts,
                            retry_config=retry_config,
                            error=error,
                            exhausted=exhausted,
                            duration_ms=(time.perf_counter() - call_started_at) * 1000.0,
                            stream=stream,
                        ),
                        severity="error",
                        tags=["provider", "retry"],
                    )
                    if span:
                        add_span_attributes(
                            span,
                            {
                                "provider.retry.attempts": attempts,
                                "provider.retry.retryable": error.retryable,
                                "provider.retry.exhausted": attempts >= retry_config["max_attempts"],
                                "provider.error.status_code": error.status_code,
                            },
                        )
                        record_span_exception(span, error)
                    raise error

                delay = self._retry_delay_seconds(error, attempts, retry_config)
                self._log_provider_event(
                    category="llm",
                    event_type="provider_retry_scheduled",
                    data=self._provider_retry_event_data(
                        provider_name=provider_name,
                        model_name=target_model,
                        operation=operation,
                        attempt=attempts,
                        retry_config=retry_config,
                        error=error,
                        delay_seconds=delay,
                        duration_ms=(time.perf_counter() - call_started_at) * 1000.0,
                        stream=stream,
                    ),
                    severity="warning",
                    tags=["provider", "retry"],
                )
                logger.warning(
                    "Provider %s model %s transient failure on attempt %s/%s; retrying in %.2fs: %s",
                    provider_name,
                    target_model,
                    attempts,
                    retry_config["max_attempts"],
                    delay,
                    error,
                )
                if span:
                    add_span_attributes(
                        span,
                        {
                            "provider.retry.last_delay_seconds": delay,
                            "provider.retry.last_status_code": error.status_code,
                            "provider.retry.retry_after_seconds": error.retry_after_seconds,
                        },
                    )
                if delay > 0:
                    await asyncio.sleep(delay)

            if last_error is not None:
                if span:
                    record_span_exception(span, last_error)
                raise last_error

            raise ProviderError(provider_name, "Provider call failed before any attempt.")

    def _log_provider_event(
        self,
        *,
        category: str,
        event_type: str,
        data: dict[str, Any],
        severity: str = "info",
        tags: list[str] | None = None,
    ) -> None:
        """Emit an optional structured provider event without affecting provider flow."""

        if self._event_logger is None:
            return

        try:
            self._event_logger.log_event(
                category=category,
                event_type=event_type,
                data=data,
                severity=severity,
                source="providers.manager",
                tags=tags or [],
            )
        except Exception as exc:
            logger.debug("ProviderManager event logging failed: %s", exc, exc_info=True)

    @staticmethod
    def _provider_retry_event_data(
        *,
        provider_name: str,
        model_name: str | None,
        operation: str,
        attempt: int,
        retry_config: dict[str, Any],
        error: ProviderError | None = None,
        delay_seconds: float | None = None,
        exhausted: bool | None = None,
        duration_ms: float | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "provider_name": provider_name,
            "component": f"providers.{provider_name}",
            "model": model_name,
            "operation": operation,
            "stream": stream,
            "attempt": attempt,
            "attempts": attempt,
            "max_attempts": retry_config["max_attempts"],
            "retry_enabled": retry_config["enabled"],
        }
        if delay_seconds is not None:
            data["delay_seconds"] = delay_seconds
        if exhausted is not None:
            data["exhausted"] = exhausted
        if duration_ms is not None:
            data["duration_ms"] = duration_ms
        if error is not None:
            data["retryable"] = error.retryable
            data["status_code"] = error.status_code
            data["retry_after_seconds"] = error.retry_after_seconds
            data["error"] = error.to_dict()
        return data

    def _get_retry_policy(self) -> dict[str, Any]:
        enabled = bool(self._config.get("llmcore.provider_retry_enabled", True))
        max_attempts = self._coerce_int(
            self._config.get("llmcore.provider_retry_max_attempts", 3),
            default=3,
            minimum=1,
        )
        if not enabled:
            max_attempts = 1

        return {
            "enabled": enabled,
            "max_attempts": max_attempts,
            "base_delay": self._coerce_float(
                self._config.get("llmcore.provider_retry_base_delay_seconds", 0.5),
                default=0.5,
                minimum=0.0,
            ),
            "max_delay": self._coerce_float(
                self._config.get("llmcore.provider_retry_max_delay_seconds", 30.0),
                default=30.0,
                minimum=0.0,
            ),
        }

    @staticmethod
    def _coerce_int(value: Any, *, default: int, minimum: int) -> int:
        try:
            coerced = int(value)
        except (TypeError, ValueError):
            coerced = default
        return max(minimum, coerced)

    @staticmethod
    def _coerce_float(value: Any, *, default: float, minimum: float) -> float:
        try:
            coerced = float(value)
        except (TypeError, ValueError):
            coerced = default
        return max(minimum, coerced)

    @staticmethod
    def _complete_provider_error_context(
        error: ProviderError, provider_name: str, model_name: str | None
    ) -> None:
        if not getattr(error, "provider_name", None) or error.provider_name == "Unknown":
            error.provider_name = provider_name
            error.provider = provider_name
        if getattr(error, "model_name", None) is None:
            error.model_name = model_name
            error.model = model_name

    @staticmethod
    def _should_retry_provider_error(
        error: ProviderError, attempt: int, retry_config: dict[str, Any]
    ) -> bool:
        return (
            bool(retry_config["enabled"])
            and bool(error.retryable)
            and attempt < int(retry_config["max_attempts"])
        )

    @staticmethod
    def _retry_delay_seconds(
        error: ProviderError, attempt: int, retry_config: dict[str, Any]
    ) -> float:
        max_delay = float(retry_config["max_delay"])
        if error.retry_after_seconds is not None:
            return min(float(error.retry_after_seconds), max_delay)
        exponential = float(retry_config["base_delay"]) * (2 ** max(0, attempt - 1))
        return min(exponential, max_delay)

    def _load_configured_providers(self) -> None:
        """
        Loads and initializes all providers defined in the [providers] configuration section.

        It determines the provider class based on a 'type' field, handles API key indirection
        via 'api_key_env_var', and passes the global `log_raw_payloads` setting.

        The log_raw_payloads value is determined by:
        1. The explicitly passed parameter to __init__ (if True)
        2. Otherwise, the config value 'llmcore.log_raw_payloads'
        """
        for section_name, settings in self._startup_provider_entries():
            self._load_configured_provider(section_name, settings, self._api_key_resolver)

    def _startup_provider_entries(self) -> tuple[tuple[str, Any], ...]:
        entries = self._configured_providers()
        if self._startup_providers is None:
            return tuple(entries.items())
        configured = {name.lower() for name in entries}
        selected = {
            name if name in configured else _PROVIDER_INSTANCE_ALIASES.get(name, name)
            for name in self._startup_providers
        }
        return tuple((name, settings) for name, settings in entries.items() if name.lower() in selected)

    def _has_scoped_configuration(self, name: str) -> bool:
        return self._startup_providers is not None and self._configured_provider_entry(name) is not None

    def _configured_providers(self) -> dict[str, Any]:
        providers = self._config.get("providers", {})
        if isinstance(providers, dict):
            return providers
        logger.warning("'[providers]' section is not a valid dictionary. No providers loaded.")
        return {}

    def _configured_provider_entry(self, name: str) -> tuple[str, Any] | None:
        return next(
            ((section, settings) for section, settings in self._configured_providers().items()
             if section.lower() == name),
            None,
        )

    def ensure_configured_provider(
        self, name: str, *, api_key_resolver: ProviderAPIKeyResolver | None = None
    ) -> bool:
        """Retry one missing provider without replacing any existing provider."""
        name = name.lower()
        if name in self._providers:
            return True
        if entry := self._configured_provider_entry(name):
            return self._load_configured_provider(*entry, api_key_resolver or self._api_key_resolver)
        return False

    async def ensure_configured_provider_async(
        self, name: str, *, api_key_resolver: ProviderAPIKeyResolver | None = None,
        _is_current: Callable[[], bool] | None = None,
    ) -> bool:
        """Retry one provider and discard unfinished credential reads on cancellation or close."""
        name = name.lower()
        if self._closing:
            return False
        if name in self._providers:
            return True
        if entry := self._configured_provider_entry(name):
            return await self._load_configured_provider_async(
                *entry, api_key_resolver or self._api_key_resolver, is_current=_is_current,
            )
        return False

    def _load_configured_provider(
        self, section_name: str, provider_specific_config: Any,
        api_key_resolver: ProviderAPIKeyResolver | None,
    ) -> bool:
        name = section_name.lower()
        self._missing_dependencies.pop(name, None)
        prepared = self._prepare_configured_provider(name, provider_specific_config)
        if prepared is None:
            return False
        provider_type, settings = prepared
        private_key = self._resolve_private_key(name, provider_type, settings, api_key_resolver)
        return self._initialize_configured_provider(name, provider_type, settings, private_key)

    async def _load_configured_provider_async(
        self, section_name: str, raw_settings: Any, resolver: ProviderAPIKeyResolver | None, *, replace: bool = False,
        is_current: Callable[[], bool] | None = None,
    ) -> bool:
        name = section_name.lower()
        prepared = self._prepare_configured_provider(name, raw_settings)
        if prepared is None:
            self._missing_dependencies.pop(name, None)
            return False
        provider_type, settings = prepared
        private_key = None
        if resolver is not None and not settings.get("api_key"):
            # The worker owns a snapshot and cannot mutate or publish an adapter.
            snapshot = deepcopy(settings)
            private_key = await asyncio.to_thread(self._resolve_private_key, name, provider_type, snapshot, resolver)
            if self._closing or (not replace and name in self._providers) or (is_current and not is_current()):
                return False
            current = self._configured_providers().get(section_name)
            if self._prepare_configured_provider(name, current, report=False) != (provider_type, snapshot):
                return False
            settings = snapshot
        self._missing_dependencies.pop(name, None)
        return self._initialize_configured_provider(name, provider_type, settings, private_key)

    @staticmethod
    def _prepare_configured_provider(name: str, raw: Any, *, report: bool = True) -> tuple[str, dict[str, Any]] | None:
        if not isinstance(raw, dict):
            if report:
                logger.warning("Config for provider '%s' is not a dict. Skipping.", name)
            return None
        kind = raw.get("type", name)
        if not isinstance(kind, str):
            if report:
                logger.warning("Provider type for section '%s' must be a string. Skipping.", name)
            return None
        provider_type = kind.lower()
        if provider_type not in provider_type_names():
            if report:
                logger.warning("Provider type '%s' for section '%s' is not supported. Skipping.", provider_type, name)
            return None
        settings = _configured_provider_settings(name, provider_type, raw)
        if not settings.get("api_key") and (variable := settings.get("api_key_env_var")):
            if api_key := os.environ.get(variable):
                settings["api_key"] = api_key
                if report:
                    logger.info("Loaded API key for provider '%s' from environment variable '%s'.", name, variable)
            elif report:
                logger.warning("Environment variable '%s' specified for provider '%s' but it is not set.", variable, name)
        return provider_type, settings

    @staticmethod
    def _resolve_private_key(
        name: str, provider_type: str, settings: dict[str, Any], resolver: ProviderAPIKeyResolver | None,
    ) -> str | None:
        if resolver is None or settings.get("api_key"):
            return None
        try:
            return resolver(name, provider_type, MappingProxyType(settings))
        except Exception:
            # Vault errors can include sensitive data.
            logger.warning("Private API key lookup failed for '%s'.", name)
            return None

    def _initialize_configured_provider(
        self, name: str, provider_type: str, settings: dict[str, Any], private_key: str | None,
    ) -> bool:
        if private_key:
            settings["api_key"] = private_key
        compatible = _OPENAI_COMPATIBLE_DEFAULTS.get(settings.get("_provider_type"))
        if compatible and not settings.get("api_key"):
            variable = settings.get("api_key_env_var") or compatible["env_var"]
            logger.warning("No API key for compatible provider '%s'. Set %s.", name, variable)
            return False

        log_raw_payloads = bool(self._log_raw_payloads_override or self._config.get("llmcore.log_raw_payloads", False))
        try:
            settings["_instance_name"] = name
            provider_class = get_provider_type(provider_type)
            if provider_class is None:
                return False
            provider = provider_class(settings, log_raw_payloads=log_raw_payloads)
            if isinstance(provider, BaseProvider):
                provider._model_card_lookup = self._model_card_lookup
            self._providers[name] = provider
            logger.debug("Provider instance '%s' (type: '%s') initialized.", name, provider_type)
            return True
        except ProviderDependencyError as exc:
            self._missing_dependencies[name] = (exc.package, exc.extra)
            logger.warning("Failed to initialize '%s'. %s", name, exc)
        except ImportError:
            logger.warning(
                "Failed to init '%s': install the missing provider library with 'pip install llmcore[%s]'.",
                name, provider_type,
            )
        except Exception as e:
            if private_key:
                logger.warning(
                    "Could not initialize provider '%s' with its private credential.",
                    name,
                )
            elif isinstance(e, ConfigError):
                logger.warning("Provider '%s' not configured: %s", name, e)
            else:
                logger.error(
                    "Failed to initialize provider '%s': %s", name, e,
                    exc_info=True,
                )
        return False

    def register_instance(
        self,
        name: str,
        provider_type: str,
        config: dict[str, Any],
        *,
        ephemeral: bool = False,
        replace: bool = False,
    ) -> BaseProvider:
        """Build and register a provider instance at runtime.

        Providers are normally constructed during ``__init__`` from
        ``[providers.*]``.  This adds one afterwards, which is what subsystems
        that *create* endpoints need: a remote GPU runtime that has just booted
        (see the Colab runtime design spec) or a media adapter discovered
        dynamically.

        Args:
            name: Instance name callers will pass to ``get_provider()``.
            provider_type: A key in :data:`PROVIDER_MAP`.
            config: Provider configuration, as a ``[providers.<name>]`` section
                would supply it.
            ephemeral: Mark the instance as owned by a subsystem, so
                ``close_providers()`` knows it was not user-configured. Purely
                informational today; consumed by the runtimes subsystem.
            replace: Allow replacing an existing instance of the same name.
                Without it, a collision raises rather than silently swapping a
                live provider out from under its callers.

        Returns:
            The constructed provider instance.

        Raises:
            ConfigError: If the type is unknown, the name collides without
                *replace*, or construction fails.
        """
        key = name.lower()
        provider_cls = get_provider_type(provider_type.lower())
        if provider_cls is None:
            raise ConfigError(
                f"Cannot register provider '{key}': type '{provider_type}' is not supported. "
                f"Known types: {', '.join(sorted(provider_type_names()))}"
            )
        if key in self._providers and not replace:
            raise ConfigError(
                f"Provider instance '{key}' already exists. Pass replace=True to swap it."
            )

        normalized_type = provider_type.lower()
        if normalized_type in _OPENAI_COMPATIBLE_DEFAULTS or (
            normalized_type == "openai" and key in _OPENAI_COMPATIBLE_DEFAULTS
        ):
            instance_config = _configured_provider_settings(key, normalized_type, config)
        else:
            instance_config = dict(config)
        instance_config["_instance_name"] = key
        log_raw = (
            self._log_raw_payloads_override
            if self._log_raw_payloads_override
            else self._config.get("llmcore.log_raw_payloads", False)
        )
        try:
            provider = provider_cls(instance_config, log_raw_payloads=log_raw)
            if isinstance(provider, BaseProvider):
                provider._model_card_lookup = self._model_card_lookup
        except ProviderDependencyError as exc:
            raise ProviderDependencyError(exc.package, exc.extra, instance=key) from None
        except Exception as e:
            raise ConfigError(f"Failed to register provider '{key}': {e}") from e

        previous = self._providers.get(key)
        self._providers[key] = provider
        self._missing_dependencies.pop(key, None)
        if ephemeral:
            self._ephemeral_instances.add(key)
        else:
            self._ephemeral_instances.discard(key)
        logger.info(
            "Registered provider instance '%s' (type=%s, ephemeral=%s)%s.",
            key,
            provider_type,
            ephemeral,
            " replacing an existing instance" if previous is not None else "",
        )
        return provider

    async def unregister_instance(self, name: str, *, close: bool = True) -> bool:
        """Remove a dynamically registered provider instance.

        Args:
            name: The instance name.
            close: Await the provider's ``close()`` before dropping it.

        Returns:
            ``True`` if an instance was removed, ``False`` if none existed.

        Raises:
            ConfigError: If *name* is the configured default provider, since
                removing it would leave the manager unable to serve a default.
        """
        key = name.lower()
        if key == self._default_provider_name:
            raise ConfigError(
                f"Refusing to unregister '{key}': it is the configured default provider."
            )
        provider = self._providers.pop(key, None)
        self._ephemeral_instances.discard(key)
        if provider is None:
            return False
        if close:
            try:
                await provider.close()
            except Exception as e:  # noqa: BLE001 - teardown must not raise
                logger.error("Error closing provider '%s' during unregister: %s", key, e)
        logger.info("Unregistered provider instance '%s'.", key)
        return True

    def is_ephemeral(self, name: str) -> bool:
        """Whether *name* was registered at runtime by a subsystem."""
        return name.lower() in self._ephemeral_instances

    @property
    def ephemeral_instances(self) -> list[str]:
        """Names of every runtime-registered instance."""
        return sorted(self._ephemeral_instances)

    def get_provider(self, name: str | None = None) -> BaseProvider:
        """
        Gets a provider instance by its configured name, or the default provider.

        Supports alias resolution: e.g. requesting ``"google"`` will resolve
        to the ``"gemini"`` instance if ``[providers.gemini]`` is configured.

        Args:
            name: The configuration section name of the provider instance.
                  If None, returns the default provider instance.

        Returns:
            The initialized BaseProvider instance.

        Raises:
            ConfigError: If the requested provider is not configured or loaded.
        """
        target_name_lower = name.lower() if name else self._default_provider_name
        provider_instance = self._providers.get(target_name_lower)
        if provider_instance is not None:
            return provider_instance
        canonical = _PROVIDER_INSTANCE_ALIASES.get(target_name_lower)
        if canonical and self._has_scoped_configuration(target_name_lower):
            canonical = None
        if canonical and (provider_instance := self._providers.get(canonical)) is not None:
            logger.debug("Resolved provider alias '%s' → '%s'.", target_name_lower, canonical)
            return provider_instance
        for instance in (target_name_lower, canonical):
            if instance and (dependency := self._missing_dependencies.get(instance)):
                raise ProviderDependencyError(*dependency, instance=instance)
        raise ConfigError(
            f"Provider instance '{target_name_lower}' not configured or failed to load. "
            f"Available instances: {list(self._providers.keys())}"
        )

    # ------------------------------------------------------------------
    # Dynamic target resolution (routing subsystem)
    # ------------------------------------------------------------------

    def resolve_target(
        self,
        target: Any,
        *,
        autoprovision: bool = True,
        cache: bool = True,
    ) -> BaseProvider:
        """Resolve a routing target to a provider instance, building one if needed.

        This is what stops config being an allow-list. ``get_provider()`` only
        ever sees instances built during ``__init__`` from ``[providers.*]``
        sections, so a provider that is registered in :data:`PROVIDER_MAP`, has
        its credential in the environment and its base URL in
        :data:`_OPENAI_COMPATIBLE_DEFAULTS` was still unreachable — config was
        acting as a whitelist when it should be a warm-up.

        Resolution order:

        1. **A configured instance wins.** An explicit ``instance``, or a
           provider name that matches a configured section, resolves to that
           preset. Existing setups keep behaving exactly as before.
        2. **Otherwise autoprovision**, when *autoprovision* is set and a
           credential is discoverable.
        3. **Otherwise raise**, naming the environment variable that was missing
           and the instances that *are* reachable.

        Args:
            target: A :class:`~llmcore.routing.models.Target` or a spec string.
            autoprovision: Build an instance when none is configured.
            cache: Keep an autoprovisioned instance for the process. ``False``
                is for one-off probes that should not linger.

        Returns:
            A ready provider instance.

        Raises:
            ConfigError: If the target cannot be resolved.
        """
        from ..routing.models import Target

        spec = Target.parse(target) if not isinstance(target, Target) else target
        requested = (spec.instance or spec.provider).lower()

        # 1. Presets win.
        if requested in self._providers:
            return self._providers[requested]
        if self._has_scoped_configuration(requested):
            raise ConfigError(f"Configured provider '{requested}' is unavailable in this client")
        alias = _PROVIDER_INSTANCE_ALIASES.get(requested)
        if alias and alias in self._providers:
            return self._providers[alias]
        if alias and self._has_scoped_configuration(alias):
            raise ConfigError(f"Configured provider '{alias}' is unavailable in this client")
        if spec.instance:
            # An explicit instance pin that does not exist is a configuration
            # error, not an invitation to build something similar.
            raise ConfigError(
                f"Target pins instance '{spec.instance}', which is not configured. "
                f"Configured instances: {sorted(self._providers)}."
            )

        provider_type = _PROVIDER_INSTANCE_ALIASES.get(
            spec.provider.lower(), spec.provider.lower()
        )
        if provider_type not in provider_type_names():
            raise ConfigError(
                f"Unknown provider '{spec.provider}'. Known provider types: "
                f"{sorted(k for k in provider_type_names() if k not in _PROVIDER_INSTANCE_ALIASES)}."
            )

        if not autoprovision:
            raise ConfigError(
                f"Provider '{spec.provider}' is not configured and autoprovisioning is "
                f"disabled (routing.autoprovision = false). Either add a "
                f"[providers.{spec.provider}] section or enable autoprovisioning."
            )

        # 2. Autoprovision.
        built = self._autoprovision(provider_type, spec, cache=cache)
        return built

    def resolution_problem(self, target: Any, *, autoprovision: bool = True) -> str | None:
        """Say why :meth:`resolve_target` would refuse *target*, without building anything.

        The router asks this while it plans, so a pool member with no key is
        marked unusable and the next member is chosen, where resolving it
        would raise in the middle of the call.

        Returns:
            ``None`` when the target can be resolved, otherwise the reason,
            worded like the ``ConfigError`` that ``resolve_target`` raises.
        """
        from ..routing.models import Target

        spec = Target.parse(target) if not isinstance(target, Target) else target
        requested = (spec.instance or spec.provider).lower()
        if requested in self._providers:
            return None
        if self._has_scoped_configuration(requested):
            return f"Configured provider '{requested}' is unavailable in this client"
        alias = _PROVIDER_INSTANCE_ALIASES.get(requested)
        if alias and alias in self._providers:
            return None
        if alias and self._has_scoped_configuration(alias):
            return f"Configured provider '{alias}' is unavailable in this client"
        if spec.instance:
            return f"instance '{spec.instance}' is not configured"

        provider_type = _PROVIDER_INSTANCE_ALIASES.get(
            spec.provider.lower(), spec.provider.lower()
        )
        if provider_type not in provider_type_names():
            return f"unknown provider '{spec.provider}'"
        if not autoprovision:
            return (
                f"provider '{spec.provider}' has no [providers.{spec.provider}] section "
                f"and routing.autoprovision is false"
            )
        if provider_type == "ollama":
            return None
        api_key, env_tried = self._discover_credential(
            provider_type, _OPENAI_COMPATIBLE_DEFAULTS.get(provider_type)
        )
        if api_key:
            return None
        return (
            f"provider '{spec.provider}' is not configured and no credential was found; "
            f"set one of: {', '.join(env_tried)}"
        )

    def _autoprovision(self, provider_type: str, spec: Any, *, cache: bool) -> BaseProvider:
        """Build an ephemeral instance for *provider_type*.

        Raises:
            ConfigError: If no credential can be found, or construction fails.
        """
        from ..routing.models import Target

        assert isinstance(spec, Target)
        config: dict[str, Any] = {}

        compat = _OPENAI_COMPATIBLE_DEFAULTS.get(provider_type)
        if compat:
            config["base_url"] = compat["base_url"]

        api_key, env_tried = self._discover_credential(provider_type, compat)
        if api_key:
            config["api_key"] = api_key
        if spec.model:
            config["default_model"] = spec.model

        # Ollama and vLLM need no key; vLLM needs a base_url it cannot guess, so
        # it is reported as unresolvable rather than pointed at localhost.
        needs_key = provider_type not in ("ollama",)
        if needs_key and not api_key:
            raise ConfigError(
                f"Provider '{spec.provider}' is not configured and no credential was "
                f"found. Set one of: {', '.join(env_tried)} — or add a "
                f"[providers.{spec.provider}] section. Reachable instances: "
                f"{sorted(self._providers)}."
            )

        # A distinct name so an autoprovisioned instance never shadows a preset
        # the user may add later, and is visible as such in diagnostics.
        name = provider_type if cache else f"{provider_type}@transient"
        try:
            instance = self.register_instance(
                name, provider_type, config, ephemeral=True, replace=True
            )
        except Exception as exc:
            raise ConfigError(
                f"Could not autoprovision provider '{spec.provider}': {exc}"
            ) from exc

        logger.info(
            "Autoprovisioned provider '%s' (type=%s) for a dynamic target; "
            "no [providers.%s] section was configured.",
            name,
            provider_type,
            provider_type,
        )
        if not cache:
            self._ephemeral_instances.discard(name.lower())
            self._providers.pop(name.lower(), None)
        return instance

    @staticmethod
    def _discover_credential(
        provider_type: str, compat: dict[str, str] | None
    ) -> tuple[str | None, list[str]]:
        """Find a credential for *provider_type* in the environment.

        Mirrors the conventions each provider already honours, so a key that
        works for a configured section also works for a dynamic target. Returns
        the key plus the variables that were tried, so a failure can tell the
        caller exactly what to set.
        """
        candidates: list[str] = []
        if compat:
            candidates.append(compat["env_var"])
        # The spellings each provider module accepts, in its own order.
        extra: dict[str, tuple[str, ...]] = {
            "openai": ("OPENAI_API_KEY",),
            "anthropic": ("ANTHROPIC_API_KEY",),
            "gemini": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
            "deepseek": ("DEEPSEEK_API_KEY",),
            "kimi": ("MOONSHOT_API_KEY",),
            "mistral": ("MISTRAL_API_KEY",),
            "zai": ("ZAI_API_KEY", "GLM_API_KEY"),
            "friendli": ("FRIENDLI_TOKEN", "FRIENDLIAI_API_KEY"),
            "deepinfra": ("DEEPINFRA_API_KEY", "DEEPINFRA_TOKEN"),
            "gpuai": ("GPUAI_API_KEY", "GPU_AI_API_KEY"),
            "openrouter": ("OPENROUTER_API_KEY",),
            "commandcode": ("CMD_API_KEY", "COMMAND_CODE_API_KEY", "COMMANDCODE_API_KEY"),
            "poe": ("POE_API_KEY",),
            "huggingface": ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
            "deepgram": ("DEEPGRAM_API_KEY",),
            "elevenlabs": ("ELEVENLABS_API_KEY", "ELEVEN_API_KEY"),
            "fal": ("FAL_KEY", "FAL_API_KEY"),
            "replicate": ("REPLICATE_API_TOKEN", "REPLICATE_API_KEY"),
            "higgsfield": ("HIGGSFIELD_API_KEY", "HIGGSFIELD_KEY"),
            "typesafe": ("TYPESAFE_API_KEY",),
            "vllm": ("VLLM_API_KEY",),
        }
        candidates.extend(extra.get(provider_type, ()))
        # An unconfigured Kimi route uses the Moonshot endpoint.
        if provider_type != "kimi":
            candidates.append(f"{provider_type.upper()}_API_KEY")

        seen: list[str] = []
        for name in candidates:
            if name in seen:
                continue
            seen.append(name)
            value = os.environ.get(name)
            if value:
                return value, seen
        return None, seen

    def get_default_provider(self) -> BaseProvider:
        """Gets the instance of the configured default provider."""
        return self.get_provider(self._default_provider_name)

    def configured_name(self, provider: BaseProvider, preferred: str | None = None) -> str | None:
        """Return a dispatchable configured name for this exact adapter object, if available."""
        name = (preferred or provider.get_name()).lower()
        if self._providers.get(name) is provider:
            return name
        return next((key for key, adapter in self._providers.items() if adapter is provider), None)

    def get_available_providers(self) -> list[str]:
        """Lists the names of all successfully loaded provider instances."""
        return list(self._providers.keys())

    def update_log_raw_payloads_setting(self, enable: bool) -> None:
        """
        Updates the `log_raw_payloads_enabled` setting for all managed provider instances.

        Args:
            enable: True to enable raw payload logging, False to disable.
        """
        logger.info(f"ProviderManager updating raw payload logging for all providers to: {enable}")
        self._log_raw_payloads_override = enable
        for provider_name, provider_instance in self._providers.items():
            try:
                provider_instance.log_raw_payloads_enabled = enable
            except Exception as e_update:
                logger.error(
                    f"Error updating raw_payload_logging for provider '{provider_name}': {e_update}"
                )

    async def close_providers(self) -> None:
        """Closes connections or cleans up resources for all loaded providers."""
        self._closing = True
        logger.info("Closing provider connections...")
        close_tasks = [
            self._close_single_provider(name, provider)
            for name, provider in self._providers.items()
        ]
        if close_tasks:
            results = await asyncio.gather(*close_tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger.error(f"Error during provider closure: {result}", exc_info=result)
        logger.info("Provider connections closure attempt complete.")

    async def close_all(self) -> None:
        """
        Alias for close_providers() to maintain API compatibility.

        LLMCore.close() calls ProviderManager.close_all(), so this method
        delegates to close_providers() which does the actual cleanup.
        """
        await self.close_providers()

    async def _close_single_provider(self, name: str, provider: BaseProvider):
        """Helper coroutine to close a single provider and log errors."""
        try:
            await provider.close()
            logger.info(f"Provider instance '{name}' closed.")
        except Exception as e:
            logger.error(f"Error closing provider instance '{name}': {e}", exc_info=True)
