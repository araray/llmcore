# src/llmcore/providers/vllm_provider.py
"""
vLLM provider implementation for the LLMCore library.

Integrates with self-hosted `vLLM <https://github.com/vllm-project/vllm>`_
inference servers. vLLM exposes an OpenAI-compatible surface at
``/v1/chat/completions``, ``/v1/completions``, ``/v1/embeddings``, and
``/v1/models``, so this provider **subclasses** :class:`OpenAIProvider`
and overrides only what differs:

- **Authentication**: vLLM's ``--api-key`` is an optional shared secret
  with no canonical environment variable. We honour ``api_key`` /
  ``api_key_env_var`` in config and fall back to the literal string
  ``"EMPTY"`` (the OpenAI SDK refuses empty keys; vLLM accepts any
  string when ``--api-key`` is not set).
- **Base URL**: required. There is no default because vLLM is
  self-hosted. A missing ``base_url`` raises :class:`ConfigError`.
- **Model discovery**: ``/v1/models`` returns vLLM's
  :class:`ModelCard` with a ``max_model_len`` field. We fetch it via
  :mod:`httpx` directly to guarantee access to that extra field
  regardless of OpenAI SDK version, and cache the result.
- **Context length**: delegates to the discovered cache first,
  ignoring the OpenAI model-name heuristics in the parent (they are
  irrelevant for arbitrary vLLM-served models).
- **Supported parameters**: adds vLLM-specific knobs
  (``structured_outputs``, ``guided_json``, ``guided_regex``,
  ``guided_choice``, ``guided_grammar``, ``prompt_logprobs``,
  ``kv_transfer_params``, ``min_p``, ``top_k``, ``repetition_penalty``,
  etc.) and declares ``extra_body`` so :meth:`chat_completion` can
  forward non-OpenAI fields as top-level JSON keys through the SDK.
  Removes OpenAI-only params (``service_tier``, ``prompt_cache_key``,
  ``web_search_options``, ``verbosity``, ``prediction``) that vLLM
  ignores or rejects.
- **Tokenisation**: local counters are advisory. Call
  :meth:`count_rendered_chat_tokens` to request the configured server's
  tokenizer count for a specific chat payload, including its tool schemas.
- **chat_completion**: inherited from :class:`OpenAIProvider`, with a
  lightweight override that repackages vLLM-specific kwargs into
  ``extra_body`` so they bypass the parent's kwarg whitelist and reach
  the server as top-level JSON fields.

Tool-calling support cannot be detected from the client: it depends on
whether the server was launched with ``--enable-auto-tool-choice`` and
the matching ``--tool-call-parser`` for the model family. We publish
a best-effort heuristic on ``ModelDetails.supports_tools`` based on the
model ID substring, biased toward ``True`` so callers aren't blocked.
Errors from unsupported combinations surface via the inherited
:class:`ProviderError` path.

Multi-instance config is supported out of the box: any ``[providers.*]``
section with ``type = "vllm"`` is mapped to this class by
:class:`ProviderManager`, and ``get_name()`` returns the section name
(via ``_instance_name``) so metrics and logs remain distinguishable.

Audited against vLLM ``c02ebf136e`` (v0.34.0rc0, 2026-11-16) from source; no
live server was available. Notes from that audit:

* The ``guided_*`` request fields were removed in v0.12 and are now accepted as
  unknown extras -- HTTP 200 with *unconstrained* output. They are translated
  to ``structured_outputs`` here (with a deprecation warning).
* Reasoning comes back as ``message.reasoning``; on the way in vLLM renames
  ``reasoning_content`` to ``reasoning``, so the shared replay
  (``assistant_replay_metadata``) works as is.
* Without a configured ``default_model``, the first model the server lists is
  used once :meth:`get_models_details` has run (a vLLM server usually serves
  one model).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import AsyncGenerator, Mapping
from dataclasses import replace
from hashlib import sha256
from typing import Any
from urllib.parse import urlsplit, urlunsplit

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore[assignment]

from ..context.budgeting import ContextWindowEvidence, RenderedChatTokenCount
from ..context.recovery import ChatInputRejection, ContextRecoveryDispatch, ContextRequestRejected
from ..exceptions import ConfigError, ContextLengthError, ProviderError
from ..models import Message, ModelDetails, Tool
from ..models import Role as LLMCoreRole
from ..routing.destination import native_chat_revision
from ..routing.reservations import GuardedAttempt, SpendError
from .base import ContextPayload

# Deferred import mirrors the OpenRouter pattern and guards against
# the ``openai`` SDK being absent at import time.
try:
    from .openai_provider import OpenAIProvider, openai_available
except ImportError:
    OpenAIProvider = None  # type: ignore[assignment,misc]
    openai_available = False

logger = logging.getLogger(__name__)

_VLLM_INPUT_LIMIT = re.compile(
    r"^This model's maximum context length is ([0-9]{1,15}) tokens\. However, your prompt contains "
    r"([0-9]{1,15}) input tokens, which exceeds this limit even without any output tokens\."
)

#: Default model served by vLLM when the user does not specify one in
#: config. Chosen as a small, broadly-available instruct model; users
#: almost always override.
DEFAULT_VLLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

#: Set of kwargs that, when passed to :meth:`chat_completion`, should
#: be moved from top-level ``**kwargs`` into ``extra_body`` so the
#: OpenAI SDK forwards them as top-level JSON keys to vLLM. These are
#: the vLLM-specific extensions the OpenAI wire protocol does not know
#: about. Every key here MUST also be declared in
#: :meth:`get_supported_parameters` so the parent's whitelist check
#: passes.
_VLLM_EXTRA_BODY_KEYS: frozenset[str] = frozenset(
    {
        "structured_outputs",
        # guided_* are not here: vLLM removed them, and chat_completion
        # translates them into structured_outputs (_GUIDED_TO_STRUCTURED).
        "prompt_logprobs",
        "kv_transfer_params",
        "min_p",
        "top_k",
        "repetition_penalty",
        "length_penalty",
        "skip_special_tokens",
        "spaces_between_special_tokens",
        "add_generation_prompt",
        "continue_final_message",
        "echo",
        "include_stop_str_in_output",
        "min_tokens",
        "ignore_eos",
        "chat_template",
        "chat_template_kwargs",
        "mm_processor_kwargs",
        # Present in the chat request schema at v0.34 (source audit).
        "thinking_token_budget",
        "include_reasoning",
        "stop_token_ids",
        "truncate_prompt_tokens",
        "bad_words",
        "allowed_token_ids",
        "cache_salt",
        "priority",
        "media_io_kwargs",
        "documents",
        "vllm_xargs",
        "repetition_detection",
        "return_token_ids",
    }
)

#: Removed request fields (v0.12) -> their ``structured_outputs`` key. vLLM
#: now ignores the old names silently (200, unconstrained output).
_GUIDED_TO_STRUCTURED: dict[str, str] = {
    "guided_json": "json",
    "guided_regex": "regex",
    "guided_choice": "choice",
    "guided_grammar": "grammar",
    "guided_whitespace_pattern": "whitespace_pattern",
}

#: OpenAI-only parameters that vLLM silently ignores or rejects.
#: Stripped from the inherited ``get_supported_parameters`` output so
#: users get a clear ``ValueError`` instead of a confusing server
#: response.
_OPENAI_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "service_tier",
        "prompt_cache_key",
        "prompt_cache_retention",
        "web_search_options",
        "verbosity",
        "prediction",
        "audio",  # vLLM chat endpoint does not accept audio output parity
        "modalities",
    }
)

#: Model-name substrings that suggest tool-calling support. Advisory
#: only; vLLM's actual tool-calling depends on server launch flags.
_TOOL_CAPABLE_SUBSTRINGS: tuple[str, ...] = (
    "llama-3",
    "llama3",
    "qwen2.5",
    "qwen3",
    "mistral",
    "mixtral",
    "hermes",
    "command-r",
    "deepseek",
    "granite",
    "functionary",
)

#: Model-name substrings that suggest vision/multimodal support.
_VISION_CAPABLE_SUBSTRINGS: tuple[str, ...] = (
    "-vl",
    "-vision",
    "llava",
    "pixtral",
    "molmo",
    "internvl",
    "phi-3.5-vision",
    "phi-4-multimodal",
)


class VLLMProvider(OpenAIProvider):  # type: ignore[misc,valid-type]
    """LLMCore provider for self-hosted vLLM inference servers.

    Reuses the OpenAI-compatible client, message serialization, and tool
    handling. This subclass discovers vLLM context limits, adapts generation
    parameters, and supplies token-count estimates for hosted models. Direct
    HTTPX Chat Completions supports exchange observation and, for eligible
    requests, buffered stream guards.

    Configuration example (``[providers.vllm]``)::

        [providers.vllm]
        base_url = "http://localhost:8000/v1"
        default_model = "meta-llama/Llama-3.1-8B-Instruct"
        # api_key or api_key_env_var — only if vLLM launched with --api-key
        timeout = 240

    Multi-instance is supported — use ``type = "vllm"`` in any
    ``[providers.*]`` section::

        [providers.vllm_prod]
        type = "vllm"
        base_url = "http://vllm.prod.internal:8000/v1"
        api_key_env_var = "VLLM_PROD_TOKEN"
        default_model = "meta-llama/Llama-3.3-70B-Instruct"
    """

    #: vLLM serves language models over an OpenAI-compatible surface. It has no
    #: image, speech or audio endpoints, so it declares nothing — inheriting
    #: OpenAI's declaration would make the router call endpoints that 404.
    #: (Embeddings/rerank are a tracked gap; see the provider modernization plan §8.)
    _MEDIA_CAPABILITIES: frozenset[Any] = frozenset()
    _whisper_timestamps_by_default = False
    shared_chat_model_card_namespace = "vllm"
    _chat_response_schema_default = True

    #: Per-model cache of ``max_model_len`` discovered from
    #: ``/v1/models``. Populated on :meth:`get_models_details` call;
    #: consulted by :meth:`get_max_context_length`. Process-local;
    #: stale if the vLLM server is restarted with a different model.
    _vllm_model_cache: dict[str, int]
    _stream_include_usage = True
    _allow_named_tool_stop = True
    _rendered_chat_tokenizer: bool | str = "auto"
    _rendered_chat_tokenizer_timeout_ms = 5000
    _chat_tokenizer = "vllm"
    _chat_template_defaults: Mapping[str, Any] | None = None
    _context_catalog_ttl_ms = 15000
    _catalog_timeout_ms = 5000
    _catalog_checked_at: float | None = None
    _catalog_refresh: asyncio.Task[list[ModelDetails]] | None = None

    def __init__(self, config: dict[str, Any], log_raw_payloads: bool = False):
        """Initialise the vLLM provider.

        Args:
            config: Configuration dictionary from ``[providers.vllm]``.

                Required:
                    ``base_url``: URL of the vLLM server, including the
                    ``/v1`` suffix (e.g. ``http://localhost:8000/v1``).

                Optional:
                    ``api_key``: Shared secret if the server was launched
                        with ``--api-key``. Defaults to ``"EMPTY"``.
                    ``api_key_env_var``: Name of an environment variable
                        to read the API key from.
                    ``default_model``: HuggingFace repo id or local name
                        of the model the server is serving. Defaults to
                        :data:`DEFAULT_VLLM_MODEL`.
                    ``timeout``: Request timeout in seconds. Defaults to
                        240 (local cold-starts can be slow).
                    ``fallback_context_length``: Hard cap on context
                        length used when ``max_model_len`` is not yet
                        discovered.
                    ``stream_include_usage``: Request the final token
                        usage chunk on streaming calls (default true).
                    ``allow_named_tool_stop``: Recognize a complete,
                        explicitly named tool call with a stop marker on direct HTTPX streams.
                    ``chat_template_kwargs``: Default template variables
                        for this provider instance. Request variables take
                        precedence for matching keys.
                    ``rendered_chat_tokenizer``: Use the serving tokenizer when
                        a caller marks tight context ("auto"), always when
                        requested (true), or only estimate locally (false).
                    ``rendered_chat_tokenizer_timeout_ms``: Total wall-clock
                        limit for one serving tokenizer measurement. Defaults to 5000.
                    ``whisper_timestamps_by_default``: Request verbose word and
                        segment timings on compatible Whisper deployments (default false).
                    ``chat_tokenizer``: ``"vllm"`` (default) or
                        ``"llama_cpp"`` for an explicitly configured
                        llama.cpp-compatible server.
                    ``supports_thinking_token_budget``: Whether this
                        deployment accepts separate reasoning budgets.
                        Set to false for a server without reasoning configured.

            log_raw_payloads: If True, request/response payloads are
                logged at DEBUG level (inherited from
                :class:`OpenAIProvider`).

        Raises:
            ConfigError: If ``base_url`` is missing or ``chat_tokenizer`` is invalid.
            ImportError: If the ``openai`` Python SDK is not installed.
        """
        # --- 1. base_url is required; no sensible default exists. ---
        # Checked before the ImportError so users with config issues
        # get the actionable error first.
        base_url = config.get("base_url")
        if not base_url:
            raise ConfigError(
                "vLLM provider requires 'base_url' in config (e.g. "
                "'http://localhost:8000/v1'). There is no default because "
                "vLLM is self-hosted."
            )
        tokenizer = config.get("chat_tokenizer", "vllm")
        if tokenizer not in ("vllm", "llama_cpp"):
            raise ConfigError("vLLM chat_tokenizer must be 'vllm' or 'llama_cpp'.")
        supports_thinking_token_budget = config.get("supports_thinking_token_budget", True)
        if type(supports_thinking_token_budget) is not bool:
            raise ConfigError("vLLM supports_thinking_token_budget must be a boolean.")

        self._stream_include_usage = config.get("stream_include_usage", True)
        if type(self._stream_include_usage) is not bool:
            raise ConfigError("vLLM stream_include_usage must be a boolean")
        self._allow_named_tool_stop = config.get("allow_named_tool_stop", True)
        if type(self._allow_named_tool_stop) is not bool:
            raise ConfigError("vLLM allow_named_tool_stop must be a boolean")
        self._rendered_chat_tokenizer = config.get("rendered_chat_tokenizer", "auto")
        if type(self._rendered_chat_tokenizer) is not bool and self._rendered_chat_tokenizer != "auto":
            raise ConfigError('vLLM rendered_chat_tokenizer must be a boolean or "auto"')
        tokenizer_timeout = config.get("rendered_chat_tokenizer_timeout_ms", self._rendered_chat_tokenizer_timeout_ms)
        if type(tokenizer_timeout) is not int or not 0 < tokenizer_timeout <= 2**31 - 1:
            raise ConfigError("vLLM rendered_chat_tokenizer_timeout_ms must be a positive integer")
        self._rendered_chat_tokenizer_timeout_ms = tokenizer_timeout
        self._context_catalog_ttl_ms = config.get("context_catalog_ttl_ms", self._context_catalog_ttl_ms)
        self._catalog_timeout_ms = config.get("catalog_timeout_ms", self._catalog_timeout_ms)
        if type(self._context_catalog_ttl_ms) is not int or not 0 <= self._context_catalog_ttl_ms <= 2**31 - 1:
            raise ConfigError("vLLM context_catalog_ttl_ms must be a nonnegative integer")
        if type(self._catalog_timeout_ms) is not int or not 0 < self._catalog_timeout_ms <= 2**31 - 1:
            raise ConfigError("vLLM catalog_timeout_ms must be a positive integer")
        template_defaults = config.get("chat_template_kwargs")
        if template_defaults is not None and not isinstance(template_defaults, Mapping):
            raise ConfigError("vLLM chat_template_kwargs must be a mapping")
        self._chat_template_defaults = dict(template_defaults) if template_defaults else None

        if httpx is None:
            raise ImportError("Install namandu-llmcore[vllm] to use the vllm HTTP transport.")
        supports_thinking_token_budget = config.get("supports_thinking_token_budget", True)
        if type(supports_thinking_token_budget) is not bool:
            raise ConfigError("vLLM supports_thinking_token_budget must be a boolean.")

        if OpenAIProvider is None or not openai_available:
            raise ImportError(
                "OpenAI library not installed. vLLM provider requires the "
                "'openai' package (reused as an OpenAI-compatible client). "
                "Install with 'pip install namandu-llmcore[openai]' or 'pip install openai'."
            )

        # --- 2. Resolve API key with documented fallbacks. ---
        api_key = config.get("api_key")
        api_key_env_var = config.get("api_key_env_var")
        if not api_key and api_key_env_var:
            api_key = os.environ.get(api_key_env_var)
        if not api_key:
            # vLLM accepts any non-empty string when --api-key is not set;
            # the OpenAI SDK refuses empty keys, so use a literal sentinel.
            api_key = "EMPTY"

        # --- 3. Build the OpenAI-shaped config for the parent. ---
        # Use a copy so we don't mutate the caller's dict, and keep every
        # key the caller provided so config helpers (``_instance_name``,
        # ``organization``, ``project``, etc.) flow through unchanged.
        openai_config: dict[str, Any] = {
            **config,
            "api_key": api_key,
            "base_url": base_url,
            "default_model": config.get("default_model", DEFAULT_VLLM_MODEL),
            "timeout": float(config.get("timeout", 240.0)),
        }

        # Set the instance name eagerly so it is available even if a
        # test patches the parent's __init__ (which is what normally
        # populates ``self._provider_instance_name`` via BaseProvider).
        # The parent __init__ will re-assign this from the same config
        # key, so production behaviour is unchanged.
        self._provider_instance_name = config.get("_instance_name")

        # Parent __init__ builds the ``AsyncOpenAI`` client with our
        # base_url. It also loads a tiktoken encoding, which is wrong
        # for arbitrary vLLM-served models — we clear it below.
        super().__init__(openai_config, log_raw_payloads=log_raw_payloads)

        # --- 4. Post-parent initialisation. ---
        # tiktoken is irrelevant for arbitrary vLLM-served models; clear
        # the encoding so count_tokens falls back to approximation rather
        # than silently producing GPT-specific token counts.
        self._encoding = None

        # Stash the user-supplied fallback context length (if any) and
        # allocate the model cache.
        self._fallback_context_length: int | None = None
        raw_fallback = config.get("fallback_context_length")
        if raw_fallback is not None:
            try:
                self._fallback_context_length = int(raw_fallback)
            except (TypeError, ValueError):
                logger.warning(
                    "Ignoring invalid 'fallback_context_length' in vLLM config: %r",
                    raw_fallback,
                )
        self._vllm_model_cache = {}
        self._input_modalities: dict[str, frozenset[str] | None] = {}
        self._chat_tokenizer = tokenizer
        self._supports_thinking_token_budget = supports_thinking_token_budget
        #: Whether default_model came from config; if not, discovery picks
        #: the server's own model.
        self._default_model_configured = bool(config.get("default_model"))

        logger.info(
            "VLLMProvider initialised: base_url=%s, default_model=%s, instance=%s",
            base_url,
            openai_config["default_model"],
            self._provider_instance_name or "vllm",
        )

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    def get_name(self) -> str:
        """Return the instance name, or ``"vllm"`` if unset."""
        return self._provider_instance_name or "vllm"

    # ------------------------------------------------------------------
    # Model discovery
    # ------------------------------------------------------------------

    @staticmethod
    def _observe_catalog_result(task: asyncio.Task[list[ModelDetails]]) -> None:
        if not task.cancelled():
            task.exception()

    async def get_models_details(self) -> list[ModelDetails]:
        """Refresh the serving catalog, joining any refresh already in progress."""
        task = self._catalog_refresh
        if task is None or task.done():
            task = asyncio.create_task(self._fetch_models_details())
            # A cancelled caller may be the last waiter. Observe the bounded
            # refresh's exception even when nobody is still awaiting it.
            task.add_done_callback(self._observe_catalog_result)
            self._catalog_refresh = task
        # A short seat deadline should not cancel discovery for other callers.
        return [row.model_copy(deep=True) for row in await asyncio.shield(task)]

    async def discover_context_window(self, model: str) -> ContextWindowEvidence:
        """Resolve preparation against a recent catalog from this adapter."""
        refreshed = (self._catalog_checked_at is None or
                     (time.monotonic() - self._catalog_checked_at) * 1000 >= self._context_catalog_ttl_ms)
        if refreshed or (self._catalog_refresh is not None and not self._catalog_refresh.done()):
            await self.get_models_details()
            refreshed = True
        if (tokens := self._vllm_model_cache.get(model)) is not None:
            return ContextWindowEvidence(tokens, "provider_catalog" if refreshed else "provider_cache", "advertised")
        discovery = "missing_window" if model in self._input_modalities else "missing_model"
        return replace(self.get_context_window_evidence(model), discovery=discovery)

    async def _fetch_models_details(self) -> list[ModelDetails]:
        """Read vLLM-specific metadata from the authenticated direct client."""
        try:
            async with asyncio.timeout(self._catalog_timeout_ms / 1000):
                resp = await self._get_http().get("/models")
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict) or not isinstance(data.get("data"), list):
                raise ValueError("Expected a model list")
        except TimeoutError:
            raise ProviderError(self.get_name(), "Timed out listing vLLM models") from None
        except httpx.HTTPStatusError as e:
            raise ProviderError(
                self.get_name(),
                f"Failed to list vLLM models: HTTP {e.response.status_code}",
            ) from None
        except httpx.HTTPError:
            raise ProviderError(
                self.get_name(),
                "Transport error listing vLLM models",
            ) from None
        except ValueError:
            raise ProviderError(
                self.get_name(),
                "Malformed vLLM model catalog",
            ) from None

        results: list[ModelDetails] = []
        model_windows = {}
        input_modalities = {}
        for entry in data["data"]:
            if not isinstance(entry, dict):
                continue
            mid = entry.get("id")
            if not mid or not isinstance(mid, str):
                continue

            ctx_raw = entry.get("max_model_len")
            ctx: int | None = None
            if type(ctx_raw) is int and ctx_raw > 0:
                ctx = ctx_raw
            elif isinstance(ctx_raw, str):
                # Tolerate string-typed max_model_len from custom proxies.
                try:
                    ctx_int = int(ctx_raw)
                    if ctx_int > 0:
                        ctx = ctx_int
                except (TypeError, ValueError):
                    pass

            if ctx is not None:
                model_windows[mid] = ctx
            architecture = entry.get("architecture")
            advertised = architecture.get("input_modalities") if isinstance(architecture, dict) else None
            modalities = (
                frozenset(advertised)
                if isinstance(advertised, list) and advertised and all(isinstance(item, str) for item in advertised)
                else None
            )
            input_modalities[mid] = modalities

            results.append(
                ModelDetails(
                    id=mid,
                    provider_name=self.get_name(),
                    context_length=ctx,
                    supports_streaming=True,
                    supports_tools=self._heuristic_supports_tools(mid),
                    supports_vision=self._heuristic_supports_vision(mid) if modalities is None else "image" in modalities,
                    model_type="chat",
                    metadata={
                        "owned_by": entry.get("owned_by"),
                        "created": entry.get("created"),
                        "max_model_len": ctx,
                        "root": entry.get("root"),
                        "parent": entry.get("parent"),
                    },
                )
            )
        self._vllm_model_cache = model_windows
        self._input_modalities = input_modalities
        self._catalog_checked_at = time.monotonic()
        if results and not getattr(self, "_default_model_configured", True):
            self.default_model = results[0].id
        return results

    async def close(self) -> None:
        task = self._catalog_refresh
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._catalog_refresh = None
        self._catalog_checked_at = None
        self._vllm_model_cache = {}
        self._input_modalities = {}
        await super().close()

    @staticmethod
    def _heuristic_supports_tools(model_id: str) -> bool:
        """Advisory: does the model likely support tool calling?

        vLLM's actual tool-calling requires ``--enable-auto-tool-choice``
        and a matching ``--tool-call-parser`` at server launch, both
        invisible to clients. This heuristic biases toward ``True`` for
        known tool-capable families so callers aren't blocked; the
        server's real response wins on mismatch.
        """
        m = model_id.lower()
        return any(sub in m for sub in _TOOL_CAPABLE_SUBSTRINGS)

    @staticmethod
    def _heuristic_supports_vision(model_id: str) -> bool:
        """Advisory: does the model likely accept image input?"""
        m = model_id.lower()
        return any(sub in m for sub in _VISION_CAPABLE_SUBSTRINGS)

    # ------------------------------------------------------------------
    # Context length
    # ------------------------------------------------------------------

    def get_max_context_length(self, model: str | None = None) -> int:
        """Return the maximum context window for a vLLM-served model.

        Four-tier resolution:

        1. Cached ``max_model_len`` from a prior
           :meth:`get_models_details` call.
        2. User-supplied ``fallback_context_length`` from config.
        3. Model card in the client library, using the instance before the shared vLLM namespace.
        4. ``4096`` with a warning log (emitted at most once per model).

        Args:
            model: Target model id. If None, uses ``self.default_model``.

        Returns:
            The context length in tokens.
        """
        return self.get_context_window_evidence(model).tokens

    def get_context_window_evidence(self, model: str | None = None) -> ContextWindowEvidence:
        """Describe the adapter's offline selection, without doing model discovery."""
        model_name = model or self.default_model

        # 1. Dynamically discovered value.
        cached = self._vllm_model_cache.get(model_name)
        if cached is not None:
            return ContextWindowEvidence(cached, "provider_cache")

        # 2. Config override.
        if self._fallback_context_length is not None:
            return ContextWindowEvidence(self._fallback_context_length, "configured_fallback")

        # 3. Registry fallback.
        try:
            if (card := self._chat_model_card(model_name)) is not None:
                limit = card.get_context_length()
                if type(limit) is int and limit > 0:
                    return ContextWindowEvidence(limit, "model_card")
        except Exception:  # pragma: no cover - registry may not be loaded
            pass

        # 4. Last resort.
        logger.warning(
            "Unknown context length for vLLM model '%s'. Falling back to "
            "4096. Call get_models_details() before generation to discover "
            "the authoritative value, or set fallback_context_length in "
            "config.",
            model_name,
        )
        return ContextWindowEvidence(4096, "default_fallback")

    def rendered_chat_input_identity(
        self, messages: list[Message], model: str, response_format: dict[str, Any] | None,
    ) -> str | None:
        """Fingerprint the tokenizer input for one standalone text request."""
        if self._chat_tokenizer != "vllm":
            return None
        if [message.role for message in messages] not in ([LLMCoreRole.USER], [LLMCoreRole.SYSTEM, LLMCoreRole.USER]):
            return None
        payload = [self._build_message_payload(message, model) for message in messages]
        if any(not isinstance(row["content"], str) for row in payload):
            return None
        return sha256(json.dumps(
            [model, payload, self._chat_template_defaults, response_format], ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()

    async def count_rendered_chat_tokens(
        self,
        messages: list[Message],
        model: str | None = None,
        *,
        tools: list[Tool] | None = None,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        near_limit: bool = False,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ) -> RenderedChatTokenCount | None:
        """Count a chat prompt with the serving template and current model window.

        A request with an effort override uses local estimates. The server's
        generation endpoint may transform the effort before rendering, and
        /tokenize does not accept that control.
        """
        mode = self._rendered_chat_tokenizer
        if reasoning_effort is not None or mode is False or (mode == "auto" and not near_limit):
            return None

        model_name = model or self.default_model
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [self._build_message_payload(message, model_name) for message in messages],
        }
        template = {**(self._chat_template_defaults or {}), **(chat_template_kwargs or {})}
        if template:
            payload["chat_template_kwargs"] = template
        if tools:
            payload["tools"] = [{"type": "function", "function": tool.model_dump()} for tool in tools]
        try:
            async with asyncio.timeout(self._rendered_chat_tokenizer_timeout_ms / 1000):
                if self._chat_tokenizer == "llama_cpp":
                    if response_format is not None:
                        return None
                    return await self._count_llama_cpp_chat(payload, model_name)
                if response_format is not None:
                    payload["response_format"] = response_format
                payload["return_token_strs"] = False
                result = await self._tokenizer_response("tokenize", payload, model_name)
        except TimeoutError:
            raise ProviderError(self.get_name(), "Serving chat tokenizer measurement timed out", model_name=model_name) from None
        if result is None:
            return None
        count, window = result.get("count"), result.get("max_model_len")
        if type(count) is int and count >= 0 and type(window) is int and window > 0:
            return RenderedChatTokenCount(count, window)
        raise ProviderError(self.get_name(), "Invalid vLLM chat tokenizer counts", model_name=model_name)

    async def _tokenizer_response(self, operation: str, body: dict, model_name: str) -> dict | None:
        base = urlsplit(self._direct_base_url())
        root = base.path.rstrip("/").removesuffix("/v1")
        url = urlunsplit(base._replace(path=f"{root}/{operation}", fragment=""))
        try:
            response = await self._get_http().post(url, json=body, follow_redirects=False)
        except httpx.HTTPError as exc:
            raise ProviderError(self.get_name(), "Chat tokenizer request failed", model_name=model_name) from exc
        if response.status_code in {404, 405, 501}:
            return None
        if not response.is_success:
            self._raise_http_error(response, model_name)
        try:
            result = response.json()
            if isinstance(result, dict):
                return result
        except ValueError:
            pass
        raise ProviderError(self.get_name(), "Invalid chat tokenizer response", model_name=model_name)

    async def _count_llama_cpp_chat(self, body: dict, model_name: str) -> RenderedChatTokenCount | None:
        # Text templates alone cannot account for the server's image or audio embeddings.
        if any(not isinstance(message.get("content"), (str, type(None))) for message in body["messages"]):
            return None
        rendering = {**body, "add_generation_prompt": True}
        if body.get("tools"):
            rendering["tool_choice"] = "auto"
        result = await self._tokenizer_response("apply-template", rendering, model_name)
        if result is None:
            return None
        prompt = result.get("prompt")
        if not isinstance(prompt, str):
            raise ProviderError(self.get_name(), "Invalid llama.cpp chat template response", model_name=model_name)
        tokenized = await self._tokenizer_response(
            "tokenize", {"content": prompt, "add_special": True, "parse_special": True}, model_name,
        )
        if tokenized is None:
            return None
        tokens = tokenized.get("tokens")
        if not isinstance(tokens, list) or any(type(token) is not int or token < 0 for token in tokens):
            raise ProviderError(self.get_name(), "Invalid llama.cpp tokenizer response", model_name=model_name)
        evidence = self.get_context_window_evidence(model_name)
        if evidence.source == "default_fallback":
            return None
        return RenderedChatTokenCount(len(tokens), evidence.tokens)

    @staticmethod
    def _httpx_error_body(response: Any) -> dict[str, Any]:
        if response.status_code != 400:
            return {}
        try:
            payload = response.json()
        except ValueError:
            return {}
        error = payload.get("error") if isinstance(payload, dict) else None
        return error if isinstance(error, dict) else {}

    @staticmethod
    def _prompt_overflow_counts(error: dict[str, Any]) -> tuple[int, int] | None:
        """Read authoritative serving counts from a recognized context rejection."""
        actual, limit = None, None
        if error.get("type") == "exceed_context_size_error":
            actual, limit = error.get("n_prompt_tokens"), error.get("n_ctx")
        elif error.get("type") == "BadRequestError" and error.get("param") == "input_tokens" and error.get("code") == 400:
            message = error.get("message")
            if isinstance(message, str) and (match := _VLLM_INPUT_LIMIT.match(message)):
                limit, actual = map(int, match.groups())
        if type(actual) is int and type(limit) is int and 0 < limit < actual < 2**63:
            return actual, limit
        return None

    def _raise_http_error(self, response: Any, model_name: str) -> None:
        if counts := self._prompt_overflow_counts(self._httpx_error_body(response)):
            actual, limit = counts
            raise ContextLengthError(
                model_name, limit, actual, "The server rejected the rendered prompt at its context limit.",
            )
        super()._raise_http_error(response, model_name)

    # ------------------------------------------------------------------
    # Supported parameters
    # ------------------------------------------------------------------

    def get_supported_parameters(self, model: str | None = None) -> dict[str, Any]:
        """Return the parameter schema for the vLLM chat endpoint.

        Starts from :meth:`OpenAIProvider.get_supported_parameters` and:

        - Removes OpenAI-only keys (see :data:`_OPENAI_ONLY_KEYS`).
        - Adds vLLM-specific generation knobs.
        - Declares ``extra_body`` so :meth:`chat_completion` can smuggle
          vLLM extensions past the parent's whitelist check.

        Args:
            model: Target model id; currently unused for vLLM since the
                schema is the same across all served models. Accepted
                for signature compatibility.

        Returns:
            A dict describing the union of OpenAI-standard and
            vLLM-specific kwargs. Values are JSON-Schema-like snippets.
        """
        params = super().get_supported_parameters(model)

        # Strip parameters vLLM does not implement.
        for key in _OPENAI_ONLY_KEYS:
            params.pop(key, None)

        # Declare ``extra_body`` so ``chat_completion`` can pass
        # vLLM-specific top-level JSON fields through the SDK without
        # tripping the parent's whitelist.
        params.setdefault("extra_body", {"type": "object"})

        # vLLM-specific kwargs. Each must be accepted by the parent's
        # whitelist check (or moved into ``extra_body`` by our override
        # of ``chat_completion``).
        vllm_extensions: dict[str, dict[str, Any]] = {
            # Structured-output constraints (exactly one of these may be
            # set; vLLM enforces the mutual exclusion server-side).
            "structured_outputs": {
                "type": "object",
                "description": (
                    "vLLM StructuredOutputsParams. One of: json (schema), "
                    "regex, choice (list), grammar (lark/gbnf), "
                    "json_object (bool), structural_tag."
                ),
            },
            # Legacy guided_* knobs: removed by vLLM in v0.12 and translated
            # into structured_outputs by chat_completion.
            "guided_json": {
                "type": ["object", "string"],
                "description": "Deprecated: becomes structured_outputs.json.",
            },
            "guided_regex": {"type": "string"},
            "guided_choice": {"type": "array", "items": {"type": "string"}},
            "guided_grammar": {"type": "string"},
            "guided_whitespace_pattern": {"type": "string"},
            "guided_decoding_backend": {
                "type": "string",
                "description": "Deprecated and ignored: the backend is a server setting now.",
            },
            # Advanced sampling.
            "prompt_logprobs": {
                "type": "integer",
                "minimum": 0,
                "maximum": 32,
                "description": "Return per-token logprobs over the prompt.",
            },
            "min_p": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "top_k": {"type": "integer"},
            "repetition_penalty": {"type": "number"},
            "length_penalty": {"type": "number"},
            "min_tokens": {"type": "integer", "minimum": 0},
            "ignore_eos": {"type": "boolean"},
            "include_stop_str_in_output": {"type": "boolean"},
            # Tokenisation / chat-template plumbing.
            "skip_special_tokens": {"type": "boolean"},
            "spaces_between_special_tokens": {"type": "boolean"},
            "add_generation_prompt": {"type": "boolean"},
            "continue_final_message": {"type": "boolean"},
            "echo": {"type": "boolean"},
            "chat_template": {"type": "string"},
            "chat_template_kwargs": {"type": "object"},
            # Multimodal processor kwargs.
            "mm_processor_kwargs": {"type": "object"},
            # Disaggregated-serving hint (advanced).
            "kv_transfer_params": {"type": "object"},
            # Request fields added since (chat request schema, v0.34).
            "thinking_token_budget": {"type": "integer"},
            "include_reasoning": {"type": "boolean"},
            "stop_token_ids": {"type": "array", "items": {"type": "integer"}},
            "truncate_prompt_tokens": {"type": "integer", "minimum": -1},
            "bad_words": {"type": "array", "items": {"type": "string"}},
            "allowed_token_ids": {"type": "array", "items": {"type": "integer"}},
            "cache_salt": {"type": "string"},
            "priority": {"type": "integer"},
            "media_io_kwargs": {"type": "object"},
            "documents": {"type": "array", "items": {"type": "object"}},
            "vllm_xargs": {"type": "object"},
            "repetition_detection": {"type": "object"},
            "return_token_ids": {"type": "boolean"},
        }
        if not self._supports_thinking_token_budget:
            vllm_extensions.pop("thinking_token_budget")
        params.update(vllm_extensions)
        return params

    # ------------------------------------------------------------------
    # Chat completion override
    # ------------------------------------------------------------------

    @property
    def supports_chat_http_observation(self) -> bool:
        """Use the shared Chat Completions tap on the direct vLLM client."""
        return self._transport == "httpx" and self._responses_policy == "never"

    supports_chat_read_timeout = supports_chat_http_observation

    @property
    def supports_stream_completion_receipts(self) -> bool:
        """Verify the terminal Chat Completions stream on the pinned HTTP route."""
        return self.supports_chat_http_observation

    def named_tool_stream_stop(self, choice: object, tools: list[Tool] | None) -> str | None:
        """Identify the exact advertised function requested by the explicit wire choice."""
        if not self._allow_named_tool_stop or not self.supports_stream_completion_receipts:
            return None
        if not isinstance(choice, dict) or choice.keys() != {"type", "function"} or choice["type"] != "function":
            return None
        function = choice["function"]
        if isinstance(function, dict) and function.keys() == {"name"}:
            name = function["name"]
            if isinstance(name, str) and name and any(tool.name == name for tool in tools or ()):
                return name
        return None

    @property
    def supports_guarded_buffered_chat(self) -> bool:
        return self._transport == "httpx" and self._responses_policy == "never"

    @property
    def supports_guarded_chat_stream(self) -> bool:
        return self.supports_guarded_buffered_chat

    @property
    def supports_httpx_context_recovery(self) -> bool:
        return self.supports_chat_http_observation

    supports_native_context_recovery = supports_httpx_context_recovery
    supports_native_stream_context_recovery = supports_httpx_context_recovery
    supports_guarded_context_recovery = supports_httpx_context_recovery

    @staticmethod
    def _httpx_context_rejection(response, evidence: ChatInputRejection) -> ContextRequestRejected | None:
        error = VLLMProvider._httpx_error_body(response)
        if counts := VLLMProvider._prompt_overflow_counts(error):
            actual, window = counts
            evidence = replace(evidence, context_window=min(window, evidence.context_window),
                               serving_input_tokens=actual, serving_context_window=window)
        if counts or error.get("code") == "context_length_exceeded":
            return ContextRequestRejected(evidence)
        return None

    def chat_destination_revision(self) -> str | None:
        if self.supports_guarded_buffered_chat:
            return native_chat_revision(self._get_http())
        return None

    async def _guarded_completion(
        self, attempt: GuardedAttempt, stream: bool, named_tool_stop: str | None,
        context_recovery: ContextRecoveryDispatch | None, messages: list[dict], params: dict,
    ) -> dict | AsyncGenerator[dict[str, Any], None]:
        from functools import partial

        extensions = {"thinking_token_budget"}
        extra_body = params.get("extra_body", {})
        if "chat_template_kwargs" in extra_body:
            template = extra_body["chat_template_kwargs"]
            if (not isinstance(template, dict) or template.keys() != {"enable_thinking"}
                    or type(template["enable_thinking"]) is not bool):
                raise SpendError("Guarded vLLM chat template options require only a Boolean enable_thinking")
            extensions.add("chat_template_kwargs")
        text_extensions = frozenset(extensions)
        output_key = "max_completion_tokens" if "max_completion_tokens" in params else "max_tokens"
        if stream:
            return attempt.stream_httpx(
                self._get_http(), messages, params, output_key=output_key,
                chunks=partial(self._httpx_chat_chunks, verify_stream_terminal=True, require_done=True),
                extract_text=self.extract_delta_content, check_response=self._raise_http_error,
                text_extensions=text_extensions, named_tool_stop=named_tool_stop,
                context_recovery=context_recovery, classify_context_rejection=self._httpx_context_rejection,
            )
        return await attempt.create_httpx(
            self._get_http(), messages, params, output_key=output_key,
            check_response=self._raise_http_error, text_extensions=text_extensions,
            context_recovery=context_recovery, classify_context_rejection=self._httpx_context_rejection,
        )

    async def chat_completion(
        self,
        context: ContextPayload,
        model: str | None = None,
        stream: bool = False,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        guarded_attempt: GuardedAttempt | None = None,
        context_recovery: ContextRecoveryDispatch | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """Dispatch a chat completion to vLLM's OpenAI-compatible endpoint.

        vLLM-specific kwargs (see :data:`_VLLM_EXTRA_BODY_KEYS`) are
        moved into ``extra_body`` so the OpenAI SDK forwards them as
        top-level JSON fields. All other logic — message payload
        construction, streaming, tool-call extraction, error mapping,
        observability — is inherited unchanged from
        :class:`OpenAIProvider`.

        Args:
            context: List of :class:`~llmcore.models.Message`.
            model: Target model id; falls back to ``self.default_model``.
            stream: If True, returns an async generator of chunk dicts.
            tools: Optional tool definitions.
            tool_choice: Optional tool-choice directive.
            **kwargs: Standard generation params + any vLLM extension
                declared in :meth:`get_supported_parameters`.

        Returns:
            A dict (non-streaming) or async generator of dicts
            (streaming), in OpenAI-normalised shape.

        Raises:
            ProviderError: On API / connection / timeout errors.
            ValueError: If a kwarg is not declared in
                :meth:`get_supported_parameters`.
            ContextLengthError: When vLLM reports the request exceeds
                ``max_model_len`` (mapping inherited from parent).
        """
        await self._check_input_modalities(context, model or self.default_model)
        if context_recovery is not None:
            if not self.supports_httpx_context_recovery:
                context_recovery.refuse_configuration("vLLM context recovery requires a compatible direct HTTPX request")
            if guarded_attempt is None:
                kwargs["context_recovery"] = context_recovery
        if guarded_attempt is not None:
            from functools import partial

            if not self.supports_guarded_buffered_chat:
                raise SpendError("A guarded vLLM request requires direct Chat Completions over HTTP")
            named_stop = self.named_tool_stream_stop(tool_choice, tools) if stream else None
            kwargs["_http_dispatch"] = partial(self._guarded_completion, guarded_attempt, stream, named_stop, context_recovery)

        if stream and self._stream_include_usage:
            kwargs.setdefault("stream_options", {"include_usage": True})

        # Pop vLLM-specific keys from kwargs and merge into extra_body.
        # The parent's whitelist check will then see only
        # OpenAI-standard keys plus ``extra_body`` itself.
        extra_body: dict[str, Any] = {}
        caller_extra = kwargs.pop("extra_body", None)
        if isinstance(caller_extra, dict):
            extra_body.update(caller_extra)

        self._translate_guided(kwargs, extra_body)
        for key in list(kwargs.keys()):
            if key in _VLLM_EXTRA_BODY_KEYS:
                extra_body[key] = kwargs.pop(key)

        if self._chat_template_defaults:
            overrides = extra_body.get("chat_template_kwargs", {})
            if isinstance(overrides, Mapping):
                extra_body["chat_template_kwargs"] = {**self._chat_template_defaults, **overrides}

        if context_recovery is not None and extra_body.get("truncate_prompt_tokens") is not None:
            context_recovery.refuse_configuration("Native context recovery requires provider prompt truncation to be disabled")

        if extra_body:
            kwargs["extra_body"] = extra_body

        return await super().chat_completion(
            context,
            model=model,
            stream=stream,
            tools=tools,
            tool_choice=tool_choice,
            **kwargs,
        )

    async def _check_input_modalities(self, context: ContextPayload, model: str) -> None:
        required = set()
        for message in context:
            metadata = message.metadata or {}
            if "content_parts" in metadata:
                parts = metadata["content_parts"]
                if isinstance(parts, list):
                    kinds = {part["type"] for part in parts
                             if isinstance(part, dict) and isinstance(part.get("type"), str)}
                    required.update(modality for kind, modality in (("image_url", "image"), ("input_audio", "audio"))
                                    if kind in kinds)
            else:
                if metadata.get("inline_images"):
                    required.add("image")
                if metadata.get("inline_audio"):
                    required.add("audio")
        if not required:
            return
        if model not in self._input_modalities:
            try:
                await self.get_models_details()
            except ProviderError:
                return  # Older compatible peers may omit capability discovery.
        if (modalities := self._input_modalities.get(model)) is not None and (missing := required - modalities):
            raise ProviderError(
                self.get_name(), f"The selected model does not accept {', '.join(sorted(missing))} input",
                model_name=model, retryable=False,
            )

    @staticmethod
    def _translate_guided(kwargs: dict[str, Any], extra_body: dict[str, Any]) -> None:
        """Move removed ``guided_*`` fields into ``structured_outputs``.

        vLLM dropped them in v0.12 and now answers 200 with unconstrained
        output when they are sent, so passing them through was a silent
        loss of the constraint.
        """
        found = [k for k in (*_GUIDED_TO_STRUCTURED, "guided_decoding_backend") if k in kwargs]
        found += [k for k in (*_GUIDED_TO_STRUCTURED, "guided_decoding_backend") if k in extra_body]
        if not found:
            return
        current = extra_body.get("structured_outputs") or kwargs.pop("structured_outputs", None) or {}
        structured = dict(current) if isinstance(current, dict) else {}
        for source in (kwargs, extra_body):
            for old, new in _GUIDED_TO_STRUCTURED.items():
                if old in source:
                    structured.setdefault(new, source.pop(old))
            source.pop("guided_decoding_backend", None)
        logger.warning(
            "vLLM removed %s in v0.12 (they are ignored, not enforced); sent as "
            "structured_outputs instead. Use structured_outputs={...} directly.",
            ", ".join(sorted(set(found))),
        )
        if structured:
            extra_body["structured_outputs"] = structured

    async def create_embeddings(
        self,
        input_texts: str | list[str],
        *,
        model: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Embeddings from the served model (``/v1/embeddings``).

        The model defaults to ``default_embedding_model`` from config, else
        the provider's model: the inherited default (OpenAI's
        ``text-embedding-3-small``) does not exist on a vLLM server.
        """
        target = model or self.config.get("default_embedding_model") or self.default_model
        return await super().create_embeddings(input_texts, model=target, **kwargs)

    # ------------------------------------------------------------------
    # Token counting (approximation)
    # ------------------------------------------------------------------

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Approximate token count for raw text.

        vLLM serves arbitrary models whose tokenisers are not
        ``tiktoken``-compatible, so we fall back to a 4-character
        heuristic. This is advisory (used for context budgeting, not
        billing). Exact counts via vLLM's ``/tokenize`` endpoint are
        deferred to a follow-up PR.
        """
        if not text:
            return 0
        return (len(text) + 3) // 4

    async def count_message_tokens(self, messages: list[Message], model: str | None = None) -> int:
        """Approximate token count for a message list.

        Mirrors the non-tiktoken branch of
        :meth:`OpenAIProvider.count_message_tokens`.
        """
        if not messages:
            return 0
        total = 0
        for m in messages:
            role_str = m.role.value if hasattr(m.role, "value") else str(m.role)
            total += len(m.content) + len(role_str)
        # ~15 overhead tokens per message, divided by 4 chars/token.
        return (total + len(messages) * 15) // 4
