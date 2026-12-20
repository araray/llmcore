# src/llmcore/providers/openrouter_provider.py
"""
LLMCore provider for OpenRouter — a unified gateway to 300+ AI models.

OpenRouter's API is fully OpenAI-compatible (same ``/chat/completions``
request/response format), so this provider **subclasses OpenAIProvider**
and overrides only what differs:

- Authentication: ``OPENROUTER_API_KEY`` (env) or config key
- Base URL: ``https://openrouter.ai/api/v1``
- Model IDs: ``provider/model-name`` format (e.g., ``openai/gpt-5.4-mini``)
- Custom headers: ``HTTP-Referer``, ``X-OpenRouter-Title`` (+ legacy
  ``X-Title``), ``X-OpenRouter-Categories`` for rankings
- Model discovery: the full paginated ``/models`` catalogue (every output
  modality), with each model's reasoning efforts, used to clamp ``effort``
- Provider preferences (``provider=``, or ``provider_preferences`` in config,
  e.g. ``{"zdr": true, "data_collection": "deny"}``), multi-model fallback
  (``models=[...]``), plugins, prompt caching and the other extensions in the
  OpenRouter vendor profile (``openai_provider._VENDOR_PROFILES``)

Shared with the other OpenAI-compatible vendors (OpenAIProvider): the
``reasoning_details`` of each assistant turn are returned by
``assistant_replay_metadata()`` and replayed unmodified (Gemini 3 and Claude
send encrypted reasoning only), failures reported inside an HTTP 200 raise,
``native_search=True`` adds the ``web`` plugin, and usage carries OpenRouter's
``cost``.

Backends:
- **openai** (default): the ``openai`` SDK (or ``transport = "httpx"``).
- **sdk**: the ``openrouter`` SDK (1.3.x), sending the same request body.

Audited against the live API and openrouter SDK 1.3.179 on 2026-11-16.
"""

import asyncio
import inspect
import json
import logging
import os
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import nullcontext
from contextvars import ContextVar
from decimal import Decimal, InvalidOperation
from typing import Any

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# --- Optional SDK imports ---
openrouter_sdk_available = False
try:
    import openrouter as openrouter_sdk

    openrouter_sdk_available = True
except ImportError:
    openrouter_sdk = None  # type: ignore

from ..context.recovery import ContextRecoveryDispatch, ContextRequestRejected, is_native_context_rejection
from ..exceptions import ConfigError, ProviderError
from ..models import ModelDetails, Tool
from ..routing.http_observation import HttpCapture, chat_http_hooks, http_scope
from ..routing.reservations import GuardedAttempt, SpendError, SpendUnconfirmed, reported_token_counts
from ..sessions.completion import NativeStreamEvidence
from .base import ContextPayload
from .openrouter_endpoint_prices import (
    OPENROUTER_MODELS_URL,
    OpenRouterEndpointPrice,
    read_canonical_model,
    read_endpoint_prices,
)
from .openrouter_generation import (
    OpenRouterAccountingLookup,
    OpenRouterGenerationUsage,
    generation_identifier,
    generation_usage,
)
from .openrouter_guarded_stream import guarded_chat_frames
from .openrouter_key_usage import key_usage
from .openrouter_spending import (
    OPENROUTER_CHARGE_METADATA,
    OPENROUTER_FINISH_REASON_METADATA,
    OpenRouterAccountingPending,
    OpenRouterTextQuote,
    managed_charge_receipt,
    openrouter_lookup_options,
)
from ..sessions.openrouter_pending import OpenRouterStreamTerminal

# We inherit from OpenAIProvider for the core chat logic.
# Import is deferred to avoid circular imports if needed.
try:
    from .openai_provider import OpenAIProvider, nearest_effort, openai_available
except ImportError:
    OpenAIProvider = None  # type: ignore
    openai_available = False

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-5.4-mini"
_KEY_USAGE_TIMEOUT = 8.0
_KEY_USAGE_MAX_BYTES = 256 * 1024
_GENERATION_LOOKUP_TIMEOUT = 20.0
_GENERATION_RETRY_DELAYS = (0.25, 0.75, 1.5, 2.5, 4.0, 5.0)
_generation_in_lookup: ContextVar[str | None] = ContextVar("openrouter_generation_in_lookup", default=None)


def _redact_generation_log(record: logging.LogRecord) -> bool:
    # HTTPX's ordinary request logger includes the query string.
    if generation := _generation_in_lookup.get():
        message = record.getMessage()
        if generation in message:
            record.msg = message.replace(generation, "[redacted]")
            record.args = ()
    return True


def _openrouter_throttle(provider: str, model: str, body: Any, headers: Mapping | None = None) -> ProviderError:
    # SDK versions can hand us either the error object or its envelope.
    body = body if isinstance(body, Mapping) else {}
    detail = body.get("error", body)
    detail = detail if isinstance(detail, Mapping) else {}
    metadata = detail.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    source = metadata.get("limit_source")
    scope = None
    if source == "upstream_provider_shared_pool":
        scope = "route"
    elif source in ("openrouter_free_tier_per_minute", "openrouter_free_tier_daily"):
        scope = "account"
    retry_after = ProviderError._parse_retry_after(headers)
    reset = headers.get("x-ratelimit-reset", "") if headers is not None else ""
    if retry_after is None and scope == "account" and len(reset) == 13 and reset.isascii() and reset.isdecimal():
        retry_after = max(0.0, int(reset) / 1000 - time.time())
    return ProviderError(
        provider, "OpenRouter throttled the generation request", model_name=model, status_code=429,
        rate_limit_scope=scope, retry_after_seconds=retry_after,
        retryable=False if any(code in ("insufficient_quota", "billing_hard_limit_reached")
                               for code in (detail.get("code"), metadata.get("provider_code"))) else None,
    )


class OpenRouterProvider(OpenAIProvider):
    """
    LLMCore provider for OpenRouter.

    Extends ``OpenAIProvider`` since the API is fully OpenAI-compatible.
    Adds OpenRouter-specific features: rich model discovery, provider
    preferences, multi-model routing, and custom ranking headers.

    Configuration (``[providers.openrouter]``)::

        [providers.openrouter]
        type = "openrouter"
        api_key_env_var = "OPENROUTER_API_KEY"
        default_model = "openai/gpt-5.4-mini"
        # Optional OpenRouter-specific settings:
        app_url = "https://myapp.com"          # HTTP-Referer for rankings
        app_title = "My App"                   # X-OpenRouter-Title for dashboard
        app_categories = "cli-agent"           # X-OpenRouter-Categories
        provider_preferences = { zdr = true }  # merged into every request
        backend = "openai"                     # "openai" (default) or "sdk"
        timeout = 120
    """

    #: OpenRouter is a chat-completions gateway; it exposes no image or audio
    #: endpoints of its own.
    _MEDIA_CAPABILITIES: frozenset[Any] = frozenset()
    # This stream dialect applies to every configured OpenRouter instance.
    supports_usage_trailer_replay = True
    _VENDOR_PROFILE_NAME = "openrouter"
    usage_cost_currency = "USD"


    # OpenRouter-specific state
    _app_url: str | None = None
    _app_title: str | None = None
    _backend: str = "openai"  # "openai" or "sdk"
    _openrouter_client: Any | None = None  # openrouter.OpenRouter SDK client
    _openrouter_http: Any | None = None  # caller-owned native SDK HTTP client
    _models_cache: list[dict[str, Any]] | None = None
    _app_categories: str | None = None
    _provider_preferences: dict[str, Any] = {}  # replaced per instance
    model_card_provider = "openrouter"
    requires_explicit_managed_quote = True

    @property
    def supports_chat_http_observation(self) -> bool:
        return type(self) is OpenRouterProvider

    def buffered_chat_destination_revision(self) -> str | None:
        if self._backend != "sdk":
            return super().buffered_chat_destination_revision()
        return None

    @property
    def supports_stream_completion_receipts(self) -> bool:
        return not self._native_openai and self._responses_policy == "never"

    def _listed(self, model_id: str) -> dict[str, Any] | None:
        """The cached listing entry for ``model_id`` (indexed lazily)."""
        by_id = getattr(self, "_models_by_id", None)
        if not by_id and self._models_cache:
            by_id = self._models_by_id = {m.get("id"): m for m in self._models_cache if m.get("id")}
        return (by_id or {}).get(model_id)

    def __init__(self, config: dict[str, Any], log_raw_payloads: bool = False):
        """
        Initializes the OpenRouterProvider.

        Args:
            config: Configuration dictionary from ``[providers.openrouter]``.
                Required: ``api_key`` or ``api_key_env_var`` or env
                    ``OPENROUTER_API_KEY``.
                Optional:
                    ``default_model``: Default model (default: ``openai/gpt-5.4-mini``).
                    ``app_url``: Your app URL for OpenRouter rankings.
                    ``app_title``: Your app name for the OpenRouter dashboard.
                    ``backend``: ``"openai"`` (default) or ``"sdk"``.
                    ``timeout``: Request timeout in seconds (default: 120).
            log_raw_payloads: Whether to log raw request/response payloads.
        """
        # Resolve API key before calling super().__init__
        api_key = config.get("api_key")
        api_key_env_var = config.get("api_key_env_var", "OPENROUTER_API_KEY")
        if not api_key:
            api_key = os.environ.get(api_key_env_var)
        if not api_key:
            api_key = os.environ.get("OPENROUTER_API_KEY")

        if not api_key:
            raise ConfigError(
                "OpenRouter API key not found. Set OPENROUTER_API_KEY "
                "environment variable or configure api_key in config."
            )

        if httpx is None:
            raise ImportError("Install namandu-llmcore[openrouter] to use the openrouter HTTP transport.")

        # Store OpenRouter-specific config before calling super
        self._app_url = config.get("app_url")
        self._app_title = config.get("app_title")
        self._app_categories = config.get("app_categories")
        self._backend = config.get("backend", "openai")
        self._provider_preferences = dict(config.get("provider_preferences") or {})
        self._guarded_endpoint = config.get("guarded_endpoint")
        self._models_by_id: dict[str, dict[str, Any]] = {}

        # Build config for OpenAIProvider base class
        openai_config = {
            **config,
            "api_key": api_key,
            "base_url": config.get("base_url", OPENROUTER_BASE_URL),
            "default_model": config.get("default_model", DEFAULT_OPENROUTER_MODEL),
            "timeout": config.get("timeout", 120),
        }

        # Initialize the OpenAI-compatible base
        if OpenAIProvider is None or not openai_available:
            raise ImportError(
                "OpenAI library not installed. OpenRouter provider requires "
                "'openai' package. Install with 'pip install namandu-llmcore[openai]'."
            )

        super().__init__(openai_config, log_raw_payloads)

        # Set OpenRouter-specific headers on the underlying httpx client
        if self._client and hasattr(self._client, "_custom_headers"):
            extra_headers = {}
            if self._app_url:
                extra_headers["HTTP-Referer"] = self._app_url
            if self._app_title:
                # X-OpenRouter-Title is current; X-Title is still honoured.
                extra_headers["X-OpenRouter-Title"] = self._app_title
                extra_headers["X-Title"] = self._app_title
            if self._app_categories:
                extra_headers["X-OpenRouter-Categories"] = str(self._app_categories)
            if extra_headers:
                self._client = self._client.with_options(
                    default_headers=extra_headers
                )
                # The direct transport has to send these too, or the two
                # transports would identify this app differently to OpenRouter.
                self._direct_headers.update(extra_headers)

        # Optionally initialize the native OpenRouter SDK client
        if self._backend == "sdk":
            if not openrouter_sdk_available:
                logger.warning(
                    "OpenRouter SDK ('openrouter' package) not installed. "
                    "Falling back to OpenAI-compatible mode."
                )
                self._backend = "openai"
            else:
                try:
                    sdk_kwargs: dict[str, Any] = {
                        "api_key": api_key,
                        "http_referer": self._app_url,
                        "x_open_router_title": self._app_title,
                        "timeout_ms": int(float(openai_config["timeout"]) * 1000),
                    }
                    if self._app_categories:
                        sdk_kwargs["x_open_router_categories"] = str(self._app_categories)
                    if openai_config["base_url"].rstrip("/") != OPENROUTER_BASE_URL:
                        sdk_kwargs["server_url"] = openai_config["base_url"]
                    if self.supports_chat_http_observation:
                        self._openrouter_http = httpx.AsyncClient(
                            follow_redirects=True, event_hooks=chat_http_hooks(httpx),
                        )
                        sdk_kwargs["async_client"] = self._openrouter_http
                    self._openrouter_client = openrouter_sdk.OpenRouter(**sdk_kwargs)
                    logger.debug("OpenRouter SDK client initialized.")
                except Exception as e:
                    logger.warning(
                        f"Failed to init OpenRouter SDK client: {e}. "
                        f"Falling back to OpenAI-compatible mode."
                    )
                    self._backend = "openai"

        logger.info(
            f"OpenRouterProvider initialized (backend={self._backend}, "
            f"model={self.default_model})"
        )

    def get_name(self) -> str:
        """Returns 'openrouter' as the provider name."""
        return self._provider_instance_name or "openrouter"

    async def get_key_usage(self) -> dict[str, Any]:
        """Read the current key's reported usage and limits at the configured API root."""
        try:
            report = key_usage(await self._read_account_json("key", "Current key"))
        except (ValueError, InvalidOperation, RecursionError):
            raise ProviderError(self.get_name(), "Invalid current key response") from None
        if not report:
            raise ProviderError(self.get_name(), "Current key response contains no usage or limit data")
        return report

    async def get_generation_usage(
        self, generation_id: str, *, wait_for_record: bool = False,
        lookup_observer: Callable[[OpenRouterAccountingLookup], None] | None = None,
    ) -> OpenRouterGenerationUsage:
        """Read accounting, optionally waiting briefly for a missing generation record.

        A synchronous lookup observer receives metadata for each completed or
        interrupted read. Its output and failures do not affect the accounting result.
        """
        selected = generation_identifier(generation_id)
        logging.getLogger("httpx").addFilter(_redact_generation_log)
        active = _generation_in_lookup.set(selected)
        try:
            if not wait_for_record:
                return await self._observe_generation_lookup(selected, lookup_observer)
            async with asyncio.timeout(_GENERATION_LOOKUP_TIMEOUT):
                for delay in _GENERATION_RETRY_DELAYS:
                    try:
                        return await self._observe_generation_lookup(selected, lookup_observer)
                    except ProviderError as exc:
                        if exc.status_code != 404:
                            raise
                    await asyncio.sleep(delay)
                return await self._observe_generation_lookup(selected, lookup_observer)
        finally:
            _generation_in_lookup.reset(active)

    async def _observe_generation_lookup(self, selected, observer):
        if observer is None:
            return await self._generation_usage_once(selected)
        started = time.monotonic_ns()
        outcome, status = "interrupted", None
        try:
            usage = await self._generation_usage_once(selected)
        except TimeoutError:
            outcome = "timed_out"
            raise
        except ProviderError as exc:
            status = exc.status_code
            outcome = "refused" if status is not None else "unavailable"
            raise
        else:
            outcome, status = "received", 200
            return usage
        finally:
            event = OpenRouterAccountingLookup(time.monotonic_ns() - started, outcome, status)
            try:
                result = observer(event)
                if inspect.iscoroutine(result):
                    result.close()
            except (Exception, asyncio.CancelledError):
                # An optional observer does not change fee validation or the retry policy.
                pass

    async def _generation_usage_once(self, selected: str) -> OpenRouterGenerationUsage:
        try:
            payload = await self._read_account_json("generation", "Generation usage", params={"id": selected})
            return generation_usage(payload, selected)
        except (ValueError, InvalidOperation, RecursionError):
            raise ProviderError(self.get_name(), "Invalid generation usage response") from None

    async def _read_account_json(self, path: str, operation: str, *, params: dict[str, str] | None = None) -> Any:
        body = bytearray()
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json", "Accept-Encoding": "identity"}
        # Isolate account traffic from model retries, event hooks, and captures.
        try:
            async with asyncio.timeout(_KEY_USAGE_TIMEOUT):
                async with httpx.AsyncClient(base_url=self._direct_base_url(), follow_redirects=False) as client:
                    async with client.stream("GET", path, headers=headers, params=params) as response:
                        if response.status_code != 200:
                            retry_after = (
                                ProviderError._parse_retry_after(response.headers)
                                if path == "generation" and response.status_code == 429 else None
                            )
                            raise ProviderError(self.get_name(), f"{operation} lookup refused",
                                                status_code=response.status_code, retry_after_seconds=retry_after)
                        if response.headers.get("content-encoding", "identity").casefold() != "identity":
                            raise ProviderError(self.get_name(), f"Unexpected encoding in {operation.lower()} response")
                        async for chunk in response.aiter_bytes():
                            if len(body) + len(chunk) > _KEY_USAGE_MAX_BYTES:
                                raise ProviderError(self.get_name(), f"{operation} response exceeds the byte limit")
                            body.extend(chunk)
        except (TimeoutError, httpx.TimeoutException):
            raise TimeoutError(f"{operation} lookup timed out") from None
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise ProviderError(self.get_name(), f"Could not read {operation.lower()} data") from None
        return json.loads(body, parse_float=Decimal)

    # ------------------------------------------------------------------
    # Model Discovery (overrides OpenAIProvider)
    # ------------------------------------------------------------------

    async def get_models_details(self) -> list[ModelDetails]:
        """Discovers available models from the OpenRouter ``/models`` API.

        OpenRouter's model listing is much richer than OpenAI's — it includes
        pricing, input/output modalities, context lengths, provider info,
        supported parameters, and knowledge cutoff dates.

        Returns:
            List of ``ModelDetails`` populated with OpenRouter metadata.
        """
        if self._direct_base_url() != OPENROUTER_BASE_URL:
            return await super().get_models_details()

        details_list = []
        try:
            models_data = await self._fetch_models()
            for model in models_data:
                model_id = model.get("id", "")
                if not model_id:
                    continue

                context_length = model.get("context_length")
                if type(context_length) is not int or context_length < 1:
                    context_length = None
                top_provider = model.get("top_provider", {}) or {}
                max_output = top_provider.get("max_completion_tokens")
                architecture = model.get("architecture", {}) or {}
                input_modalities = architecture.get("input_modalities", [])
                output_modalities = architecture.get("output_modalities", [])
                supported_params = model.get("supported_parameters", [])

                # Derive capabilities from modalities and parameters
                supports_vision = "image" in input_modalities
                supports_audio_in = "audio" in input_modalities
                supports_tools = "tools" in supported_params
                reasoning = model.get("reasoning") or {}
                supports_reasoning = bool(reasoning) or (
                    "reasoning" in supported_params
                    or "include_reasoning" in supported_params
                )
                supports_json = (
                    "response_format" in supported_params
                    or "structured_outputs" in supported_params
                )

                # Parse pricing (OpenRouter prices are per-token strings)
                pricing = model.get("pricing", {}) or {}
                input_price_per_token = float(pricing.get("prompt", "0") or "0")
                output_price_per_token = float(
                    pricing.get("completion", "0") or "0"
                )

                details = ModelDetails(
                    id=model_id,
                    display_name=model.get("name"),
                    context_length=context_length,
                    max_output_tokens=int(max_output) if max_output else None,
                    supports_streaming=True,
                    supports_tools=supports_tools,
                    supports_vision=supports_vision,
                    supports_reasoning=supports_reasoning,
                    provider_name=self.get_name(),
                    metadata={
                        "display_name": model.get("name"),
                        "description": model.get("description"),
                        "input_modalities": input_modalities,
                        "output_modalities": output_modalities,
                        "supported_parameters": supported_params,
                        "pricing_per_token": {
                            "input": input_price_per_token,
                            "output": output_price_per_token,
                        },
                        "pricing_per_million": {
                            "input": input_price_per_token * 1_000_000,
                            "output": output_price_per_token * 1_000_000,
                        },
                        "pricing": pricing,
                        "reasoning": reasoning,
                        "supports_audio_input": supports_audio_in,
                        "supports_structured_output": supports_json,
                        "endpoints": model.get("endpoints"),
                        "default_parameters": model.get("default_parameters"),
                        "knowledge_cutoff": model.get("knowledge_cutoff"),
                        "expiration_date": model.get("expiration_date"),
                        "is_moderated": top_provider.get("is_moderated", False),
                        "canonical_slug": model.get("canonical_slug"),
                    },
                )
                details_list.append(details)

            logger.info(
                f"Discovered {len(details_list)} models from OpenRouter."
            )
        except Exception as e:
            logger.error(
                f"Failed to list models from OpenRouter: {e}", exc_info=True
            )
            raise ProviderError(self.get_name(), f"Failed to list models: {e}")
        return details_list

    async def get_model_endpoint_prices(
        self, model: str, *, endpoint: str | None = None,
    ) -> tuple[OpenRouterEndpointPrice, ...]:
        """Read public endpoint rates without using the configured credential."""
        return await read_endpoint_prices(model, endpoint=endpoint)

    async def _fetch_models(self) -> list[dict[str, Any]]:
        """The whole OpenRouter catalogue (no auth needed).

        ``/models`` is paginated (``limit`` up to 1000, ``offset``,
        ``total_count``) and lists only text-output models unless asked for
        ``output_modalities=all``: 468 of 724 models on 2026-11-16. Cached for
        the provider's lifetime; a failure raises instead of returning ``[]``.
        """
        if self._models_cache is not None:
            return self._models_cache
        models: list[dict[str, Any]] = []
        offset = 0
        async with httpx.AsyncClient(timeout=60) as client:
            while True:
                resp = await client.get(
                    OPENROUTER_MODELS_URL,
                    params={"output_modalities": "all", "limit": 1000, "offset": offset},
                )
                resp.raise_for_status()
                data = resp.json()
                page = data.get("data") or []
                models.extend(page)
                total = data.get("total_count")
                offset += len(page)
                if not page or total is None or offset >= int(total):
                    break
        self._models_cache = models
        self._models_by_id = {m.get("id"): m for m in models if m.get("id")}
        logger.debug("Fetched %d models from OpenRouter.", len(models))
        return models

    # ------------------------------------------------------------------
    # Context Length (overrides OpenAIProvider)
    # ------------------------------------------------------------------

    def get_max_context_length(self, model: str | None = None) -> int:
        """Returns the maximum context length for an OpenRouter model.

        Resolution:
        1. Model Card Registry (``openrouter`` provider key)
        2. Cached model listing from API
        3. Fallback: 128000
        """
        model_name = model or self.default_model

        # 1. Model card registry
        try:
            from ..model_cards.registry import get_model_card_registry

            registry = get_model_card_registry()
            card = registry.get("openrouter", model_name)
            window = card.get_context_length() if card is not None else None
            if type(window) is int and window > 0:
                return window
        except Exception:
            pass

        # 2. Cached models from API
        window = (self._listed(model_name) or {}).get("context_length")
        if type(window) is int and window > 0:
            return window

        # 3. Fallback
        return self._assume_context_length(128000)

    # ------------------------------------------------------------------
    # Chat Completion (extends OpenAIProvider with OpenRouter features)
    # ------------------------------------------------------------------

    @property
    def supports_native_context_recovery(self) -> bool:
        return self._backend == "openai" and self._transport == "sdk"

    @property
    def supports_native_stream_context_recovery(self) -> bool:
        return self.supports_native_context_recovery

    @property
    def supports_guarded_context_recovery(self) -> bool:
        return self.supports_native_context_recovery and bool(self._guarded_endpoint) and self._responses_policy == "never"

    @staticmethod
    def _is_context_input_rejection(error: BaseException) -> bool:
        from openai import APIStatusError

        if not isinstance(error, APIStatusError) or error.status_code != 400 or not isinstance(error.body, Mapping):
            return False
        detail = error.body.get("error", error.body)
        if not isinstance(detail, Mapping):
            return False
        metadata = detail.get("metadata")
        if isinstance(metadata, Mapping) and "error_type" in metadata:
            return detail.get("code") == 400 and metadata["error_type"] == "context_length_exceeded"
        return is_native_context_rejection(error)

    def chat_destination_revision(self) -> str | None:
        from llmcore.routing.destination import native_chat_revision

        if not self.supports_native_stream_context_recovery:
            return None
        return native_chat_revision(self._client)

    async def prepare_managed_text_quote(
        self, model: str, output_limit: int, *, bind_canonical: bool = True, local_tools: bool = False,
        reasoning_effort: str | None = None, advertise_structured_outputs: bool = False,
    ) -> OpenRouterTextQuote:
        """Pin this configured instance and verify its public catalog before a guarded send."""
        endpoint = self._guarded_endpoint
        if not isinstance(endpoint, str) or not endpoint:
            raise SpendError("OpenRouter lacks guarded transport for this instance. Configure guarded_endpoint.")
        if (not self.supports_native_context_recovery or self._responses_policy != "never" or self._client is None
                or str(self._client.base_url).rstrip("/") != OPENROUTER_BASE_URL
                or self._direct_base_url() != OPENROUTER_BASE_URL):
            raise SpendError("Managed OpenRouter spending requires the official Chat Completions destination over the OpenAI SDK")
        if reasoning_effort is not None and not bind_canonical:
            raise SpendError("Managed reasoning effort requires a canonical OpenRouter quote")
        try:
            canonical = await read_canonical_model(model, reasoning_effort=reasoning_effort) if bind_canonical else None
            catalog = await self.get_model_endpoint_prices(model, endpoint=endpoint)
        except ProviderError as exc:
            raise SpendError(exc.message) from None
        return OpenRouterTextQuote.from_catalog(
            catalog, model, endpoint, output_limit, configured_instance=self.get_name(), canonical_model=canonical,
            local_tools=local_tools, reasoning_effort=reasoning_effort,
            advertise_structured_outputs=advertise_structured_outputs,
        )

    async def _prepare_managed_text(
        self, context, model, attempt: GuardedAttempt, *, stream: bool = False, tools=None, response_format=None,
    ):
        quote = attempt.quote
        guard = attempt.guard
        if (not isinstance(quote, OpenRouterTextQuote) or quote.model != model or not attempt.expected_destination_revision
                or not all(callable(getattr(guard, name, None)) for name in ("bind_openrouter_generation", "require_settled"))
                or "charge" not in inspect.signature(guard.finish).parameters):
            raise SpendError("Managed OpenRouter requires a pinned text quote, destination and charge-aware guard")
        current = await self.prepare_managed_text_quote(
            model, quote.output_limit, bind_canonical=quote.canonical_model is not None,
            local_tools=quote.local_tools, reasoning_effort=quote.reasoning_effort,
            advertise_structured_outputs=quote.structured_outputs,
        )
        if quote != current:
            raise SpendError("The OpenRouter model revision or endpoint tariff changed after preview")
        messages = [self._build_message_payload(message, model) for message in context]
        body = quote.body(messages, stream=stream, tools=tools, response_format=response_format)
        if attempt.tool_result_capture is not None:
            attempt.tool_result_capture.observe(body["messages"])
        return body, attempt._sdk_sender(self._client)

    async def _finish_unconfirmed_managed_attempt(self, attempt, reservation, rejection=None):
        """Retain one official POST rejection's lookup identity for accounting only."""
        try:
            bind = getattr(attempt.guard, "bind_openrouter_rejection", None)
            if rejection is None or not callable(bind) or not 400 <= rejection.status_code <= 599:
                return
            response = rejection.response
            if response.request.method != "POST" or str(response.request.url) != f"{OPENROUTER_BASE_URL}/chat/completions":
                return
            candidates = response.headers.get_list("X-Generation-Id")
            if len(candidates) != 1:
                return
            try:
                identifier = generation_identifier(candidates[0])
            except ValueError:
                return
            try:
                await bind(reservation, identifier, rejection.status_code)
            except ValueError:
                raise SpendUnconfirmed("OpenRouter rejection accounting could not be bound to the dispatched attempt") from None
        finally:
            await attempt._finish(reservation, usage=None, model=None)

    async def _managed_text_completion(
        self, context, model, attempt: GuardedAttempt, http_capture, *, response_format=None,
    ) -> dict:
        from openai import APIStatusError
        from openai.types.chat import ChatCompletion

        quote = attempt.quote
        body, send = await self._prepare_managed_text(context, model, attempt, response_format=response_format)
        reservation = await attempt._admit()
        try:
            with http_scope(http_capture) if http_capture is not None else nullcontext():
                completion = await send("/chat/completions", cast_to=ChatCompletion, body=body,
                                        options={"follow_redirects": False})
            raw = completion.model_dump(exclude_none=True)
            if attempt.observation is not None:
                attempt.observation.received(raw, sdk=True)
            choice, = raw["choices"]
            if (raw.get("model") not in (quote.model, quote.canonical_model or quote.model)
                    or raw.get("provider") != quote.serving_provider
                    or choice.get("finish_reason") not in {"stop", "length"}
                    or not isinstance(choice["message"].get("content"), str)
                    or choice["message"].get("tool_calls") or choice["message"].get("function_call")):
                raise SpendUnconfirmed("The OpenRouter completion did not confirm the pinned text route")
            generation_id = generation_identifier(raw.get("id"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._finish_unconfirmed_managed_attempt(
                attempt, reservation, exc if isinstance(exc, APIStatusError) else None,
            )
            throttle = self._sdk_rate_limit_error(exc, model) if isinstance(exc, APIStatusError) and exc.status_code == 429 else None
            raise SpendUnconfirmed(
                "The dispatched OpenRouter generation has no verified managed settlement", provider_error=throttle,
            ) from None
        raw[OPENROUTER_CHARGE_METADATA] = await self._settle_managed_text(
            attempt, reservation, generation_id, self.extract_response_content(raw), raw["model"],
            finish_reason=choice["finish_reason"],
        )
        raw[OPENROUTER_FINISH_REASON_METADATA] = choice["finish_reason"]
        return raw

    async def _managed_text_stream(
        self, context, model, attempt: GuardedAttempt, http_capture, tools=None,
        context_recovery: ContextRecoveryDispatch | None = None, *, response_format=None,
    ) -> AsyncGenerator[dict, None]:
        from openai import APIStatusError, AsyncAPIResponse

        quote = attempt.quote
        body, send = await self._prepare_managed_text(
            context, model, attempt, stream=True, tools=tools, response_format=response_format,
        )
        context_evidence = context_recovery.check(body) if context_recovery is not None else None
        evidence = NativeStreamEvidence(allow_tools=bool(tools), allow_usage_trailer=True)
        pieces = []
        trailer_seen = False
        reservation = await attempt._admit()
        generation = None
        response = None
        try:
            with http_scope(http_capture) if http_capture is not None else nullcontext():
                response = await send(
                    "/chat/completions", cast_to=AsyncAPIResponse[Any], body=body, stream=True,
                    options={"follow_redirects": False, "headers": {"X-Stainless-Raw-Response": "stream"}},
                )
            frames = None
            try:
                media_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                if media_type != "text/event-stream":
                    raise SpendUnconfirmed("OpenRouter did not return a server-sent event stream")
                header_generation = response.headers.get("x-generation-id")
                frames = guarded_chat_frames(
                    response.iter_lines(), on_error=lambda error: self._managed_stream_error(error, model),
                )
                if quote.local_tools:
                    frames = self._compat_stream(frames, model, verify_stream_terminal=True)
                async for frame in frames:
                    if (trailer_seen or not isinstance(frame.get("id"), str) or not frame["id"]
                            or (header_generation is not None and frame["id"] != header_generation)
                            or frame.get("model") not in (quote.model, quote.canonical_model or quote.model)
                            or frame.get("provider") not in (None, quote.serving_provider)):
                        raise SpendUnconfirmed("OpenRouter stream frames did not confirm one pinned generation")
                    delta = self.extract_delta_content(frame)
                    if not isinstance(delta, str):
                        raise SpendUnconfirmed("OpenRouter stream did not contain plain text")
                    counts = reported_token_counts(frame)
                    was_finished = evidence.finish_reason is not None
                    evidence.observe(frame, delta, reported_usage=counts is not None)
                    if evidence.invalid or (frame.get("usage") is not None and (counts is None or not evidence.finish_reason)):
                        raise SpendUnconfirmed("OpenRouter stream did not supply a valid terminal text receipt")
                    if generation is None:
                        generation_id = generation_identifier(evidence.response_id)
                        # A charge can arrive even if the rest of the stream never reaches this process.
                        generation = await attempt.guard.bind_openrouter_generation(reservation, generation_id)
                    trailer_seen = counts is not None
                    if attempt.completion_key:
                        if not (was_finished and trailer_seen):
                            yield {key: frame[key] for key in ("id", "model", "choices") if key in frame}
                    elif delta:
                        pieces.append(delta)
                        yield {"model": frame["model"], "choices": [{"delta": {"content": delta}}]}
            finally:
                try:
                    if frames is not None:
                        await frames.aclose()
                finally:
                    await response.close()
            evidence.require_terminal(allow_rejection=attempt.allow_tool_proposal_rejection)
            if not trailer_seen:
                raise SpendUnconfirmed("OpenRouter stream ended without its usage trailer")
            generation_id = generation_identifier(evidence.response_id)
        except (asyncio.CancelledError, GeneratorExit):
            await attempt._finish(reservation, usage=None, model=None)
            raise
        except Exception as exc:
            await self._finish_unconfirmed_managed_attempt(
                attempt, reservation, exc if response is None and isinstance(exc, APIStatusError) else None,
            )
            if response is None and context_evidence is not None and self._is_context_input_rejection(exc):
                raise ContextRequestRejected(context_evidence) from None
            if isinstance(exc, SpendUnconfirmed):
                raise
            http_throttle = isinstance(exc, APIStatusError) and exc.status_code == 429
            throttle = self._sdk_rate_limit_error(exc, model) if http_throttle else None
            if isinstance(exc, ProviderError) and exc.status_code == 429:
                throttle = exc
            raise SpendUnconfirmed(
                "The dispatched OpenRouter stream has no verified managed settlement", provider_error=throttle,
                rejected_before_response=response is None and http_throttle,
            ) from None
        if attempt.observation is not None:
            attempt.observation.mark_stream_drained()
        terminal = OpenRouterStreamTerminal(generation_id)
        if attempt.stage_native_openrouter:
            yield terminal
        managed = await self._settle_managed_text(
            attempt, reservation, generation_id, "".join(pieces), evidence.reported_model, native_staged=terminal.staged,
            finish_reason=evidence.finish_reason, bound_generation=generation,
        )
        if attempt.observation is not None:
            attempt.observation.received({"model": evidence.reported_model, "usage": managed["usage"]}, sdk=True)
        yield {
            "model": evidence.reported_model, "provider": quote.serving_provider, "usage": managed["usage"],
            OPENROUTER_CHARGE_METADATA: managed,
            OPENROUTER_FINISH_REASON_METADATA: evidence.finish_reason,
        }

    async def _settle_managed_text(
        self, attempt: GuardedAttempt, reservation, generation_id, response, reported_model, *, native_staged=False,
        finish_reason: str | None = None, bound_generation: str | None = None,
    ) -> dict:
        quote, guard = attempt.quote, attempt.guard
        try:
            stage = getattr(guard, "stage_openrouter_completion", None)
            if callable(stage) and attempt.completion_key is None:
                generation, staged = await stage(
                    reservation, generation_id, response, reported_model, attempt.expected_destination_revision,
                    **({"finish_reason": finish_reason} if "finish_reason" in inspect.signature(stage).parameters else {}),
                )
            else:
                generation = bound_generation or await guard.bind_openrouter_generation(reservation, generation_id)
                staged = False
            defer = getattr(guard, "defer_openrouter_accounting", None)
            host_recovery = (staged or native_staged) and callable(defer) and defer(reservation) is True
            try:
                charge = await self.get_generation_usage(
                    generation_id, wait_for_record=not host_recovery, **openrouter_lookup_options(guard, reservation),
                )
            except (ProviderError, TimeoutError) as exc:
                if staged or (native_staged and (isinstance(exc, TimeoutError) or exc.status_code in {404, 429})):
                    raise OpenRouterAccountingPending(
                        "OpenRouter accounting is pending for the saved completion",
                        provider_error=exc if host_recovery and isinstance(exc, ProviderError) else None,
                    ) from None
                raise
            record, _ = managed_charge_receipt(quote.record(), generation, charge)
            await guard.finish(reservation, usage=None, model=None, charge=charge)
        except (asyncio.CancelledError, OpenRouterAccountingPending):
            raise
        except Exception:
            await attempt._finish(reservation, usage=None, model=None)
            raise SpendUnconfirmed("The dispatched OpenRouter generation has no verified managed settlement") from None
        try:
            await guard.require_settled(attempt=reservation, model=quote.model, quote=quote.record(), generation_sha256=generation,
                                        **record["usage"], **({"reported_fee_usd": record["reported_fee_usd"]} if quote.local_tools else {}))
        except Exception:
            raise SpendUnconfirmed("The OpenRouter charge exceeded or could not confirm its reservation") from None
        return {**record, "attempt": reservation}

    async def chat_completion(
        self,
        context: ContextPayload,
        model: str | None = None,
        stream: bool = False,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        context_recovery: ContextRecoveryDispatch | None = None,
        verify_stream_terminal: bool = False,
        http_capture: HttpCapture | None = None,
        guarded_attempt: GuardedAttempt | None = None,
        disable_sdk_retries: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """Sends a chat completion request via OpenRouter.

        Supports all standard OpenAI parameters plus OpenRouter extensions:

        - ``provider``: Dict with provider preferences (``order``,
          ``allow_fallbacks``, ``require``, ``ignore``, etc.)
        - ``models``: List of model IDs for automatic fallback routing.
        - ``reasoning``: Dict with reasoning config (``effort``, ``max_tokens``).

        These are extracted from ``**kwargs`` and passed as top-level
        request body fields.

        Args:
            context: List of LLMCore Message objects.
            model: OpenRouter model ID (e.g., ``"anthropic/claude-sonnet-4"``).
            stream: If True, returns an async generator.
            tools: Optional list of Tool definitions.
            tool_choice: Tool choice mode.
            **kwargs: Standard generation params + OpenRouter extensions.

        Returns:
            Dict or async generator with OpenAI-normalized response.
        """
        if guarded_attempt is not None:
            local_tools = getattr(guarded_attempt.quote, "local_tools", False)
            if (
                (local_tools and not (stream and guarded_attempt.completion_key))
                or (tools and not local_tools) or tool_choice not in (None, "auto")
                or (verify_stream_terminal and not local_tools) or kwargs.keys() - {"response_format"}
            ):
                raise SpendError("Managed OpenRouter requires a pinned text or local-function request")
            if context_recovery is not None and (
                not local_tools or context_recovery.policy.target or context_recovery.policy.image_limits
            ):
                context_recovery.refuse_configuration("Managed OpenRouter context recovery requires its original text route")
            model_name = model or self.default_model
            if stream:
                return self._managed_text_stream(
                    context, model_name, guarded_attempt, http_capture, tools, context_recovery, **kwargs,
                )
            return await self._managed_text_completion(context, model_name, guarded_attempt, http_capture, **kwargs)
        kwargs = self._shape_request(model or self.default_model, kwargs, exact_effort=verify_stream_terminal)
        if verify_stream_terminal:
            kwargs["verify_stream_terminal"] = True
        if http_capture is not None:
            kwargs["http_capture"] = http_capture
        if context_recovery is not None:
            if not self.supports_native_context_recovery:
                context_recovery.refuse_configuration("OpenRouter context recovery requires Chat Completions over the OpenAI SDK")
            kwargs = self._recovery_request(model or self.default_model, kwargs, context_recovery)
            kwargs["context_recovery"] = context_recovery
        if self._backend == "sdk" and self._openrouter_client:
            return await self._chat_completion_sdk(
                context, model, stream, tools, tool_choice, disable_sdk_retries=disable_sdk_retries, **kwargs,
            )
        return await super().chat_completion(
            context, model, stream, tools, tool_choice,
            **({"disable_sdk_retries": True} if disable_sdk_retries else {}), **kwargs,
        )

    def _managed_stream_error(self, payload: object, model_name: str) -> SpendUnconfirmed:
        code = payload.get("code") if isinstance(payload, Mapping) else None
        status = code if type(code) is int and 400 <= code <= 599 else None
        provider_error = (
            self._in_band_error(payload, model_name) if status == 429
            else ProviderError(self.get_name(), "OpenRouter reported a stream error",
                               model_name=model_name, status_code=status, retryable=False)
        )
        return SpendUnconfirmed(
            "OpenRouter reported an error before the stream finished",
            provider_error=provider_error, in_band=True,
        )

    def _sdk_rate_limit_error(self, error, model_name: str) -> ProviderError:
        return _openrouter_throttle(self.get_name(), model_name, error.body, error.response.headers)

    def _http_rate_limit_error(self, response, model_name: str) -> ProviderError:
        try:
            body = response.json()
        except (ValueError, RecursionError):
            body = None
        return _openrouter_throttle(self.get_name(), model_name, body, response.headers)

    def _raise_http_error(self, response, model_name: str) -> None:
        if response.status_code == 429:
            raise self._http_rate_limit_error(response, model_name) from None
        super()._raise_http_error(response, model_name)

    def _in_band_error(self, error: Any, model_name: str) -> ProviderError:
        if isinstance(error, Mapping) and error.get("code") == 429:
            return _openrouter_throttle(self.get_name(), model_name, error)
        return super()._in_band_error(error, model_name)

    @staticmethod
    def _recovery_request(
        model: str, kwargs: dict[str, Any], recovery: ContextRecoveryDispatch,
    ) -> dict[str, Any]:
        extra = kwargs.get("extra_body") or {}
        if not isinstance(extra, dict) or {"messages", "tools", "response_format", "model", "stream"} & extra.keys():
            recovery.refuse_configuration("OpenRouter context recovery requires an unmodified native request body")
        options = {**extra, **kwargs}
        preferences = options.get("provider") or {}
        if (
            model.startswith("openrouter/") or "@" in model or not isinstance(preferences, dict)
            or any(options.get(key) for key in ("models", "route", "preset", "plugins", "transforms", "native_search"))
        ):
            recovery.refuse_configuration("OpenRouter context recovery requires one model without gateway fallbacks or transforms")
        for key in ("only", "order"):
            if key in preferences and (
                not isinstance(preferences[key], (list, tuple)) or len(preferences[key]) > 1
                or any(not isinstance(name, str) or not name for name in preferences[key])
            ):
                recovery.refuse_configuration("OpenRouter context recovery accepts at most one upstream provider")
        return {
            **kwargs, "provider": {**preferences, "allow_fallbacks": False}, "transforms": [],
        }

    def _shape_request(
        self, model_name: str, kwargs: dict[str, Any], *, exact_effort: bool = False,
    ) -> dict[str, Any]:
        """OpenRouter-specific request shaping, shared by both backends.

        - ``provider_preferences`` from config merge under a caller's
          ``provider=`` (the caller wins key by key).
        - ``effort`` is clamped to the model's ``supported_efforts`` (from the
          cached listing), or dropped for a model without reasoning.
        """
        kwargs = dict(kwargs)
        if self._provider_preferences:
            kwargs["provider"] = {**self._provider_preferences, **dict(kwargs.get("provider") or {})}
        if exact_effort or "effort" not in kwargs:
            return kwargs
        listed = self._listed(model_name)
        if listed is not None:
            efforts = (listed.get("reasoning") or {}).get("supported_efforts") or []
            requested = str(kwargs["effort"]).strip().lower()
            if not listed.get("reasoning"):
                logger.debug("OpenRouter model %s has no reasoning; effort dropped.", model_name)
                kwargs.pop("effort")
            elif efforts and requested not in efforts:
                kwargs["effort"] = nearest_effort(requested, efforts) or requested
        return kwargs

    async def _chat_completion_sdk(
        self,
        context: ContextPayload,
        model: str | None = None,
        stream: bool = False,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        verify_stream_terminal: bool = False,
        http_capture: HttpCapture | None = None,
        disable_sdk_retries: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """Chat completion through the ``openrouter`` SDK.

        Sends the same body as the default path (messages built by the shared
        payload builder, so tool calls, images and replayed reasoning survive)
        and returns the same dict shapes. A parameter the SDK has no field for
        is an error, not a silent drop.
        """
        model_name = model or self.default_model
        body: dict[str, Any] = {
            "model": model_name,
            "messages": [self._build_message_payload(m, model_name) for m in context],
            "stream": stream,
        }
        if tools:
            body["tools"] = [{"type": "function", "function": t.model_dump()} for t in tools]
        if tool_choice:
            body["tool_choice"] = tool_choice
        params = dict(kwargs)
        body.update(params.pop("extra_body", None) or {})
        effort = params.pop("effort", None)
        if effort is not None:
            body["reasoning"] = {**dict(params.pop("reasoning", None) or {}), "effort": effort}
        if params.pop("native_search", False):
            self._apply_native_search(params, model_name)
        body.update(params)
        if disable_sdk_retries:
            body["retries"] = None  # Override the SDK's default backoff.

        allowed = set(inspect.signature(self._openrouter_client.chat.send_async).parameters)
        unknown = sorted(k for k in body if k not in allowed)
        if unknown:
            raise ValueError(f"The openrouter SDK has no parameter {unknown[0]!r}; use backend='openai'.")
        try:
            with http_scope(http_capture) if http_capture is not None else nullcontext():
                result = await self._openrouter_client.chat.send_async(**body)
        except Exception as e:
            if getattr(e, "status_code", None) == 429 and (response := getattr(e, "raw_response", None)) is not None:
                raise self._http_rate_limit_error(response, model_name) from None
            raise ProviderError(
                self.get_name(),
                f"OpenRouter SDK error: {e}",
                model_name=model_name,
                status_code=getattr(e, "status_code", None),
            ) from e

        if not stream:
            response = _sdk_dump(result)
            self._raise_in_band(response, model_name)
            return response

        async def _chunks() -> AsyncGenerator[dict[str, Any], None]:
            try:
                close_stream = verify_stream_terminal or http_capture is not None
                async with result if close_stream else nullcontext():
                    async for event in result:
                        yield _sdk_dump(getattr(event, "data", event))
            except ProviderError:
                raise
            except Exception as e:
                raise ProviderError(
                    self.get_name(), f"OpenRouter SDK stream error: {e}", model_name=model_name
                ) from e

        return self._compat_stream(_chunks(), model_name, verify_stream_terminal=verify_stream_terminal)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Close both the OpenAI and OpenRouter SDK clients."""
        # Close OpenRouter SDK client if present
        if self._openrouter_client:
            try:
                if hasattr(self._openrouter_client, "__aexit__"):
                    await self._openrouter_client.__aexit__(None, None, None)
                elif hasattr(self._openrouter_client, "close"):
                    self._openrouter_client.close()
            except Exception as e:
                logger.debug(f"Error closing OpenRouter SDK client: {e}")
            self._openrouter_client = None

        # The SDK only closes HTTP clients it creates itself.
        if client := self._openrouter_http:
            self._openrouter_http = None
            try:
                await client.aclose()
            except Exception as e:
                logger.debug("Error closing OpenRouter HTTP client (%s)", type(e).__name__)

        # Close the OpenAI base client
        await super().close()
        logger.debug("OpenRouterProvider closed.")


def _sdk_dump(obj: Any) -> dict[str, Any]:
    """An SDK model as the wire-shaped dict the extractors read."""
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return dict(dump(by_alias=True, exclude_none=True, mode="json"))
    return dict(obj) if isinstance(obj, dict) else {}
