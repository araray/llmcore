# src/llmcore/providers/kimi_provider.py
"""Kimi (Moonshot AI) provider implementation for the LLMCore library.

Handles interactions with the Kimi Open Platform (Moonshot AI) using the
OpenAI-compatible Chat Completions endpoint plus several Moonshot-specific
extensions and auxiliary REST endpoints.

Supported features
------------------
- **Chat completion** (text, streaming) via the ``openai`` SDK (AsyncOpenAI)
  pointed at the Moonshot base URL.
- **Thinking / reasoning**, per family (live-verified 2026-11-16):

  - K3 (``kimi-k3``, ``kimi-k3.1-pro``, ``-highspeed``): always thinks with
    Preserved Thinking; depth is ``reasoning_effort`` (low/high/max, default
    max). The ``thinking`` field is not used.
  - ``kimi-k2.7-code``: ``thinking.type`` may only be ``"enabled"`` (a
    ``"disabled"`` is a 400), ``keep`` is always ``"all"``.
  - ``kimi-k2.6``: ``{"type": "enabled" | "disabled", "keep": "all" | null}``.

  llmcore's ``effort`` maps onto each family (``"none"`` disables thinking
  where that is possible). Thinking is carried across turns by sending each
  assistant turn's ``reasoning_content`` back:
  :meth:`assistant_replay_metadata` returns it (streams included). Without
  it, a K3 tool loop stops reasoning after the first call (measured).
- **Reasoning content** — the ``reasoning_content`` field on assistant
  messages (both streaming delta and non-streaming message), exposed via
  :meth:`extract_reasoning_content` / :meth:`extract_delta_reasoning_content`.
- **Vision (multimodal input)** — image *and video* understanding through the
  content-parts protocol.  Images/videos are supplied via message metadata
  (``inline_images`` / ``inline_videos``) or pre-built ``content_parts``.
  Sources may be base64 data URIs (``data:image/png;base64,...``) or Moonshot
  file references (``ms://<file_id>``).
- **Structured output** — ``response_format`` of ``{"type": "json_object"}``
  or ``{"type": "json_schema", "json_schema": {...}}`` (MFJS schema).
- **Partial Mode** — prefix-completion via ``"partial": true`` on the last
  assistant message (supplied through ``metadata["partial"]``).
- **Tool calling** — OpenAI-compatible ``tools`` / ``tool_choice`` with
  ``reasoning_content`` preservation for multi-step tool loops under thinking.
- **Responses API** — ``responses_api = "always"`` routes chat through
  Moonshot's ``/v1/responses``.
- **Dynamic tools** (K3) — a system message whose ``metadata["tools"]`` holds
  tools becomes ``{"role": "system", "tools": [...]}``, declaring tools for the
  turns that follow.
- **Accurate token counting** via the Moonshot
  ``POST /v1/tokenizers/estimate-token-count`` endpoint (tiktoken fallback).
- **Dynamic model discovery** via ``GET /v1/models`` which, unlike vanilla
  OpenAI, returns rich capability metadata (``context_length``,
  ``supports_image_in``, ``supports_video_in``, ``supports_reasoning``).
- **Balance check** (``GET /v1/users/me/balance``) and **file upload**
  (``POST /v1/files``) auxiliary helpers for vision file references.

What this provider does *not* do
--------------------------------
Moonshot exposes **no audio/speech endpoints** (no TTS / STT / transcription)
and no image-generation endpoint.  The corresponding :class:`BaseProvider`
methods therefore retain their default ``NotImplementedError`` behaviour.

Transport
---------
Two clients are maintained:

- ``AsyncOpenAI`` for ``/v1/chat/completions`` (SSE parsing, retries, timeout).
- A raw ``httpx.AsyncClient`` for the Moonshot-specific REST endpoints
  (model discovery with extra fields, token estimate, balance, file upload).

References
----------
- https://platform.kimi.ai/docs  (Kimi Open Platform)
- https://platform.kimi.ai/docs/api/chat
- https://platform.kimi.ai/docs/api/list-models
- https://platform.kimi.ai/docs/guide/use-kimi-k2-thinking-model
- https://platform.kimi.ai/docs/guide/use-kimi-vision-model

Kimi Code (coding plan) keys work against ``base_url =
"https://api.kimi.com/coding/v1"``; with that base URL the key defaults to
``KIMI_API_KEY``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncGenerator
from typing import Any, Literal
from urllib.parse import urlsplit

try:
    import httpx

    httpx_available = True
except ImportError:  # pragma: no cover - httpx is a hard dep of openai
    httpx_available = False
    httpx = None  # type: ignore

try:
    from openai import AsyncOpenAI
    from openai._exceptions import (
        APIConnectionError as OpenAIAPIConnectionError,
    )
    from openai._exceptions import (
        APIError as OpenAIAPIError,
    )
    from openai._exceptions import (
        APIStatusError as OpenAIAPIStatusError,
    )
    from openai._exceptions import (
        APITimeoutError as OpenAIAPITimeoutError,
    )
    from openai._exceptions import (
        OpenAIError,
    )

    openai_available = True
except ImportError:
    openai_available = False
    AsyncOpenAI = None  # type: ignore
    OpenAIError = Exception  # type: ignore
    OpenAIAPIError = Exception  # type: ignore
    OpenAIAPIStatusError = Exception  # type: ignore
    OpenAIAPIConnectionError = Exception  # type: ignore
    OpenAIAPITimeoutError = Exception  # type: ignore

from ..context.native_input import CHAT_COMPLETIONS_API, RESPONSES_API
from ..context.recovery import ContextRecoveryDispatch, ContextRequestRejected, ContextRetryRefused
from ..exceptions import ConfigError, ContextLengthError, ProviderDependencyError, ProviderError
from ..model_cards.registry import get_model_card_registry
from ..models import Message, ModelDetails, Tool, ToolCall
from ..models import Role as LLMCoreRole
from . import openai_responses as rsp
from llmcore.routing.destination import native_chat_revision
from llmcore.routing.http_observation import HttpCapture, http_scope, native_chat_http_client
from llmcore.routing.reservations import GuardedAttempt, SpendError
from .._tiktoken_cache import cached_encoding
from .base import BaseProvider, ContextPayload, carry_replay_to_tail
from .openai_provider import nearest_effort
from .openai_sdk import route_bound_openai
from .retry_scope import retry_aware

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: International (``.ai``) OpenAI-compatible API endpoint.  NOTE: keys from
#: ``platform.kimi.ai`` and ``platform.kimi.com`` (``api.moonshot.cn``) are
#: **not** interchangeable — mixing them yields a 401.
_BASE_URL_DEFAULT = "https://api.moonshot.ai/v1"

#: Default model when none configured: the K3.1 Pro flagship (multimodal,
#: 1M context, always-on reasoning).
_DEFAULT_MODEL = "kimi-k3.1-pro"

#: Context-length fallback, from the live GET /v1/models (2026-11-16). The
#: moonshot-v1 series and the kimi-k2 previews are no longer listed.
_CONTEXT_LENGTHS: dict[str, int] = {
    "kimi-k3.1-pro": 1_048_576,
    "kimi-k2.7-code": 262_144,
    "kimi-k3.1-pro-highspeed": 1_048_576,
    "kimi-k2.6": 262_144,
    "kimi-k2.7-code-highspeed": 262_144,
    "kimi-k3": 1_048_576,
    "kimi-for-coding": 262_144,  # Kimi Code (api.kimi.com/coding)
}

#: Host of the Kimi Code (coding plan) endpoint; its keys default to
#: KIMI_API_KEY instead of MOONSHOT_API_KEY.
_KIMI_CODE_HOST = "api.kimi.com"

#: Effort levels K3 reasoning_effort takes (GET /v1/models, 2026-11-16).
_K3_EFFORTS = ("low", "high", "max")

#: "invalid temperature: only 1 is allowed for this model": a value this model
#: fixes. The parameter is dropped and the request retried (measured live).
_RX_ONLY_ALLOWED = re.compile(r"invalid ([a-z_]+): only .*? allowed for this model", re.I)

#: Valid thinking mode types.
ThinkingType = Literal["enabled", "disabled"]

#: Valid ``thinking.keep`` values (Preserved Thinking).
ThinkingKeep = Literal["all"]

#: Sampling parameters that are *fixed* (and rejected when overridden) by the
#: K3, k2.7 and k2.5/k2.6 families ("invalid temperature: only 1 is allowed",
#: "invalid top_p: only 0.95 is allowed"). Stripped for those models.
_FIXED_SAMPLING_KEYS = frozenset(
    {"temperature", "top_p", "n", "presence_penalty", "frequency_penalty"}
)


def _model_family(model: str) -> str:
    """Return a coarse family label for capability gating.

    Args:
        model: The model identifier.

    Returns:
        One of ``"k3"``, ``"k2.7"``, ``"k2.6"``, ``"k2.5"``, ``"k2-thinking"``,
        ``"k2"``, ``"moonshot-v1"``, or ``"unknown"``.
    """
    m = model.lower()
    if m.startswith("kimi-k3"):
        return "k3"
    if m.startswith(("kimi-k2.7", "kimi-for-coding")):
        return "k2.7"
    if m.startswith("kimi-k2.6"):
        return "k2.6"
    if m.startswith("kimi-k2.5"):
        return "k2.5"
    if m.startswith("kimi-k2-thinking"):
        return "k2-thinking"
    if m.startswith("kimi-k2"):
        return "k2"
    if m.startswith("moonshot-v1"):
        return "moonshot-v1"
    return "unknown"


def _model_supports_thinking_param(model: str) -> bool:
    """Whether the ``thinking`` request field is accepted by *model*.

    ``kimi-k2.5``/``kimi-k2.6`` take it with both types; ``kimi-k2.7-code``
    only with ``"enabled"``. K3 "does not use the ``thinking`` parameter"
    (its depth is ``reasoning_effort``); ``moonshot-v1`` has no thinking.
    """
    return _model_family(model) in ("k2.5", "k2.6", "k2.7")


def _model_supports_thinking_keep(model: str) -> bool:
    """Whether the ``thinking.keep`` (Preserved Thinking) field is accepted.

    Per Moonshot docs, ``keep`` is a ``kimi-k2.6``-only extension.
    """
    return _model_family(model) == "k2.6"


def _model_has_fixed_sampling(model: str) -> bool:
    """Whether *model* rejects custom sampling parameters.

    ``kimi-k2.5`` / ``kimi-k2.6`` use fixed temperature/top_p/n/penalties and
    return ``invalid_request_error`` if these are supplied with non-default
    values.
    """
    return _model_family(model) in ("k3", "k2.7", "k2.5", "k2.6", "k2-thinking")


class KimiProvider(BaseProvider):
    """First-class Kimi (Moonshot AI) provider with native thinking + vision.

    Configuration keys (under ``[providers.kimi]``):

    - ``api_key`` / ``api_key_env_var`` — API credential (env default:
      ``MOONSHOT_API_KEY``).
    - ``base_url`` — Override the API URL (default:
      ``https://api.moonshot.ai/v1``).  Use ``https://api.moonshot.cn/v1`` for
      the China platform (keys are **not** interchangeable).
    - ``default_model`` — Default model ID (default: ``kimi-k2.6``).
    - ``timeout`` — HTTP request timeout in seconds (default: 300).
    - ``thinking`` — Default thinking mode: ``"enabled"`` or ``"disabled"``
      (default: ``"enabled"``).  Applied only to thinking-capable models.
    - ``thinking_keep`` — Default Preserved-Thinking setting: ``"all"`` or
      ``null`` (default: ``null``).  Applied only to ``kimi-k2.6``.
    - ``responses_api`` — ``"never"`` (default) or ``"always"`` (Moonshot's
      ``/v1/responses``).
    """

    #: Parameters a model refused ("only X is allowed"), learned per model.
    _REJECTED_PARAMS: dict[str, set[str]] = {}
    supports_stream_completion_receipts = True
    supports_usage_trailer_replay = True
    supports_native_context_recovery = True
    supports_native_stream_context_recovery = True

    default_model: str
    _client: AsyncOpenAI | None
    _http: Any  # httpx.AsyncClient | None
    _encoding: Any  # tiktoken.Encoding | None
    _default_thinking: ThinkingType
    _default_keep: ThinkingKeep | None
    _base_url: str
    _api_key: str

    def __init__(self, config: dict[str, Any], log_raw_payloads: bool = False):
        """Initialize the Kimi provider.

        Args:
            config: Provider-specific configuration dict from
                ``[providers.kimi]``.
            log_raw_payloads: Whether to log raw request/response payloads.

        Raises:
            ConfigError: If the ``openai`` SDK is missing or no API key found.
        """
        super().__init__(config, log_raw_payloads)

        if not openai_available:
            raise ProviderDependencyError("openai", "kimi")

        # --- API key ---
        base_url_cfg = str(config.get("base_url") or _BASE_URL_DEFAULT)
        default_env = "MOONSHOT_API_KEY"
        try:
            endpoint = urlsplit(base_url_cfg)
            if endpoint.scheme == "https" and endpoint.hostname == _KIMI_CODE_HOST and endpoint.port in (None, 443):
                default_env = "KIMI_API_KEY"
        except ValueError:
            raise ConfigError("Invalid Kimi base URL.") from None
        api_key = config.get("api_key") or os.environ.get(
            config.get("api_key_env_var", default_env)
        )
        if not api_key:
            api_key = os.environ.get(default_env)
        if not api_key:
            raise ConfigError(
                "Kimi (Moonshot) API key not found. Set MOONSHOT_API_KEY or "
                "configure providers.kimi.api_key / api_key_env_var."
            )
        self._api_key = api_key

        # --- Model / timeout ---
        self.default_model = config.get("default_model", _DEFAULT_MODEL)
        timeout = config.get("timeout", 300)

        # --- Thinking-mode defaults ---
        thinking_raw = config.get("thinking", "enabled")
        if thinking_raw not in ("enabled", "disabled"):
            logger.warning("Invalid thinking value '%s'; defaulting to 'enabled'.", thinking_raw)
            thinking_raw = "enabled"
        self._default_thinking = thinking_raw  # type: ignore[assignment]

        keep_raw = config.get("thinking_keep", None)
        if keep_raw in (None, "", "null", "none", "None"):
            self._default_keep = None
        elif keep_raw == "all":
            self._default_keep = "all"
        else:
            logger.warning("Invalid thinking_keep value '%s'; defaulting to null.", keep_raw)
            self._default_keep = None

        responses_api = str(config.get("responses_api", "never")).lower()
        if responses_api not in ("never", "always"):
            raise ConfigError(
                f"Kimi responses_api must be 'never' or 'always', not {responses_api!r}."
            )
        self.responses_api = responses_api
        #: model id -> valid reasoning efforts, from GET /v1/models
        self._discovered_efforts: dict[str, list[str]] = {}

        # --- Base URL (normalize to ensure a single trailing /v1) ---
        base_url = config.get("base_url", _BASE_URL_DEFAULT)
        self._base_url = base_url.rstrip("/")

        # --- Clients ---
        try:
            self._client = route_bound_openai(retry_aware(AsyncOpenAI))(
                api_key=api_key,
                base_url=self._base_url,
                timeout=timeout,
                http_client=native_chat_http_client(timeout, observe_responses=True),
            )
            # Raw httpx client for Moonshot-specific endpoints.  The origin is
            # the base_url without the trailing ``/v1`` so we can address
            # ``/v1/...`` paths uniformly.
            self._http = (
                httpx.AsyncClient(
                    base_url=self._origin(),
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=timeout,
                )
                if httpx_available
                else None
            )
            logger.debug(
                "Kimi clients initialized (default_model=%s, "
                "thinking=%s, keep=%s).",
                self.default_model,
                self._default_thinking,
                self._default_keep,
            )
        except Exception as e:
            raise ConfigError(f"Kimi client initialization failed: {e}")

        # --- Tokenizer fallback (approximate; estimate endpoint is preferred) ---
        self._encoding = cached_encoding("cl100k_base")

    def _origin(self) -> str:
        """Return the scheme+host origin (base_url with a trailing ``/v1``
        segment stripped), suitable as an httpx ``base_url`` for ``/v1/*`` paths.
        """
        b = self._base_url
        if b.endswith("/v1"):
            return b[: -len("/v1")]
        return b

    # =========================================================================
    # BaseProvider interface
    # =========================================================================

    model_card_provider = "kimi"

    def get_name(self) -> str:
        return self._provider_instance_name or "kimi"

    async def get_models_details(self) -> list[ModelDetails]:
        """Discover available models via ``GET /v1/models``.

        Moonshot's model list response carries richer capability metadata than
        vanilla OpenAI: ``context_length``, ``supports_image_in``,
        ``supports_video_in`` and ``supports_reasoning``.  These are mapped onto
        :class:`ModelDetails` (with video capability recorded in ``metadata``).

        Falls back to the OpenAI SDK ``models.list()`` if the raw HTTP call
        is unavailable, and consults the model-card registry to fill gaps.
        """
        provider = self.get_name()
        try:
            registry = get_model_card_registry()
        except Exception:
            registry = None

        raw_models: list[dict[str, Any]] = []

        # Prefer the raw HTTP call to capture the extra capability fields.
        if self._http is not None:
            try:
                resp = await self._http.get("/v1/models")
                resp.raise_for_status()
                raw_models = resp.json().get("data", []) or []
            except Exception as e:
                logger.debug("Raw Kimi /v1/models failed (%s); falling back to SDK.", e)

        if not raw_models and self._client is not None:
            try:
                sdk_resp = await self._client.models.list()
                for m in sdk_resp.data:
                    entry = {"id": m.id, "owned_by": getattr(m, "owned_by", None),
                             "created": getattr(m, "created", None)}
                    # OpenAI SDK keeps unknown fields in ``model_extra``.
                    extra = getattr(m, "model_extra", None)
                    if isinstance(extra, dict):
                        entry.update(extra)
                    raw_models.append(entry)
            except OpenAIError as e:
                raise ProviderError(self.get_name(), f"Failed to fetch models: {e}")

        result: list[ModelDetails] = []
        for m in raw_models:
            mid = m.get("id", "")
            if not mid:
                continue

            ctx = m.get("context_length") or self.get_max_context_length(mid)
            efforts = ((m.get("reasoning") or {}).get("effort") or {}).get("valid") or (
                m.get("reasoning_efforts") or {}
            ).get("valid_efforts")
            if efforts:
                self._discovered_efforts[mid] = list(efforts)
            supports_vision = bool(m.get("supports_image_in", False))
            supports_video = bool(m.get("supports_video_in", False))
            supports_reasoning = bool(m.get("supports_reasoning", False))
            supports_tools = True  # All current Kimi/Moonshot models support tools.

            # Registry overlay (authoritative when present).
            if registry:
                try:
                    card = registry.get(provider, mid)
                except Exception:
                    card = None
                if card and card.capabilities:
                    caps = card.capabilities
                    supports_tools = caps.tool_use or caps.function_calling
                    supports_vision = supports_vision or caps.vision
                    supports_video = supports_video or caps.video_input
                    supports_reasoning = supports_reasoning or caps.reasoning

            result.append(
                ModelDetails(
                    id=mid,
                    context_length=int(ctx),
                    supports_streaming=True,
                    supports_tools=supports_tools,
                    supports_vision=supports_vision,
                    supports_reasoning=supports_reasoning,
                    provider_name=provider,
                    metadata={
                        "owned_by": m.get("owned_by"),
                        "created": m.get("created"),
                        "supports_video_in": supports_video,
                        "supports_thinking": _model_supports_thinking_param(mid),
                        "reasoning_efforts": efforts or [],
                        "thinking_type": (m.get("reasoning") or {}).get("type"),
                        "dynamic_tools": bool((m.get("tools") or {}).get("dynamic_load")),
                    },
                )
            )
        return result

    def get_supported_parameters(self, model: str | None = None) -> dict[str, Any]:
        """Return the set of supported API parameters for Kimi models."""
        return {
            "temperature": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "n": {"type": "integer", "minimum": 1, "maximum": 5},
            "max_tokens": {"type": "integer", "minimum": 1},
            "max_completion_tokens": {"type": "integer", "minimum": 1},
            "presence_penalty": {"type": "number", "minimum": -2.0, "maximum": 2.0},
            "frequency_penalty": {"type": "number", "minimum": -2.0, "maximum": 2.0},
            "stop": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
            "response_format": {"type": "object"},
            "stream_options": {"type": "object"},
            "prompt_cache_key": {"type": "string"},
            "prompt_cache_options": {"type": "object"},
            "safety_identifier": {"type": "string"},
            "logprobs": {"type": "boolean"},
            "top_logprobs": {"type": "integer", "minimum": 0, "maximum": 20},
            "prediction": {"type": "object"},
            "parallel_tool_calls": {"type": "boolean"},
            # llmcore's cross-provider knob, mapped per family.
            "effort": {
                "type": "string",
                "enum": ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
            },
            # K3 reasoning depth, sent as given.
            "reasoning_effort": {"type": "string", "enum": ["none", "low", "medium", "high", "max"]},
            # Kimi/Moonshot-specific
            "thinking": {
                "type": "object",
                "description": (
                    'Thinking-mode control (kimi-k2.5/k2.6): '
                    '{"type": "enabled"|"disabled", "keep": "all"|null}.'
                ),
            },
            "thinking_keep": {
                "type": "string",
                "enum": ["all"],
                "description": "Preserved Thinking (kimi-k2.6): keep historical reasoning_content.",
            },
        }

    def get_max_context_length(self, model: str | None = None) -> int:
        """Return the maximum context length for a Kimi/Moonshot model."""
        model_name = model or self.default_model
        limit = _CONTEXT_LENGTHS.get(model_name)
        if limit is not None:
            return limit

        # Try the model-card registry.
        try:
            card = self._chat_model_card(model_name)
            if card is not None and (window := card.get_context_length()) is not None:
                return window
        except Exception:
            pass

        # Family-based heuristic.
        fam = _model_family(model_name)
        if fam == "k3":
            return 1_048_576
        if fam in ("k2.7", "k2.5", "k2.6", "k2", "k2-thinking"):
            return 262_144
        if fam == "moonshot-v1":
            return 131_072

        logger.warning(
            "Unknown context length for Kimi model '%s'. Falling back to 131072.",
            model_name,
        )
        return self._assume_context_length(131_072)

    # =========================================================================
    # Chat completion
    # =========================================================================

    def _resolve_thinking(
        self, model_name: str, kwargs: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Resolve the ``thinking`` request object from kwargs + defaults.

        Pops ``thinking`` and ``thinking_keep`` from *kwargs* so they are not
        forwarded verbatim to the OpenAI SDK.

        Args:
            model_name: The target model (capability gating).
            kwargs: Mutable request kwargs (modified in place).

        Returns:
            A ``{"type": ..., "keep"?: ...}`` dict suitable for injection into
            the request body, or ``None`` when the model does not support the
            ``thinking`` parameter.
        """
        thinking = kwargs.pop("thinking", "__unset__")
        keep = kwargs.pop("thinking_keep", "__unset__")

        if not _model_supports_thinking_param(model_name):
            # Silently ignore for non-thinking-capable models.
            if thinking != "__unset__" or keep != "__unset__":
                logger.debug(
                    "Model '%s' does not accept the 'thinking' parameter; ignoring.",
                    model_name,
                )
            return None

        # Resolve type.
        if thinking == "__unset__" or thinking is None:
            t_type: str = self._default_thinking
            t_keep: str | None = self._default_keep
        elif isinstance(thinking, dict):
            t_type = thinking.get("type", self._default_thinking)
            t_keep = thinking.get("keep", self._default_keep)
        elif isinstance(thinking, bool):
            t_type = "enabled" if thinking else "disabled"
            t_keep = self._default_keep
        elif isinstance(thinking, str):
            t_type = thinking
            t_keep = self._default_keep
        else:
            t_type = self._default_thinking
            t_keep = self._default_keep

        if t_type not in ("enabled", "disabled"):
            logger.warning("Invalid thinking.type '%s'; using 'enabled'.", t_type)
            t_type = "enabled"
        if t_type == "disabled" and _model_family(model_name) == "k2.7":
            # "invalid thinking: only type=enabled is allowed for this model"
            logger.warning("Model '%s' always thinks; thinking='disabled' ignored.", model_name)
            t_type = "enabled"

        # Explicit per-request keep override.
        if keep != "__unset__":
            t_keep = keep

        obj: dict[str, Any] = {"type": t_type}

        # ``keep`` is a kimi-k2.6-only extension and only meaningful with
        # type=enabled.
        if (
            t_keep == "all"
            and t_type == "enabled"
            and _model_supports_thinking_keep(model_name)
        ):
            obj["keep"] = "all"
        elif t_keep == "all" and not _model_supports_thinking_keep(model_name):
            logger.debug(
                "thinking.keep='all' ignored for model '%s' (kimi-k2.6 only).",
                model_name,
            )

        return obj

    supports_inline_chat_image_data = True

    @staticmethod
    def _normalize_media_part(item: Any, kind: str) -> dict[str, Any] | None:
        """Normalize an inline image/video entry into a content-part dict.

        Accepted *item* forms:
            - ``str`` — a base64 data URI (``data:image/png;base64,...``) or a
              Moonshot file reference (``ms://<file_id>``).
            - ``dict`` with a ``url`` key (optionally pre-shaped as
              ``{"image_url"|"video_url": {...}}`` — passed through).

        Args:
            item: The raw inline entry.
            kind: ``"image_url"`` or ``"video_url"``.

        Returns:
            A content-part dict, or ``None`` if the item cannot be normalized.
        """
        if isinstance(item, str):
            return {"type": kind, kind: {"url": item}}
        if isinstance(item, dict):
            from llmcore.providers.inline_media import inline_image_data_url

            # Already a full content part (passthrough).
            if item.get("type") in ("image_url", "video_url"):
                return item
            # ``{"url": "..."}`` or ``{"image_url": {...}}`` shapes.
            if kind in item:
                inner = item[kind]
                if isinstance(inner, str):
                    inner = {"url": inner}
                return {"type": kind, kind: inner}
            if "url" in item:
                return {"type": kind, kind: {"url": item["url"]}}
            if kind == "image_url" and (url := inline_image_data_url(item)):
                return {"type": kind, kind: {"url": url}}
        logger.warning("Skipping unrecognized inline %s entry", kind)
        return None

    def _build_message_payload(self, msg: Message) -> dict[str, Any]:
        """Build a Moonshot-format message dict from an llmcore Message.

        Handles:
        - Multimodal user content (``inline_images`` / ``inline_videos`` /
          ``content_parts`` from ``metadata``).
        - Assistant ``tool_calls`` + ``reasoning_content`` preservation
          (required for multi-step thinking + tool loops, and for Preserved
          Thinking with ``thinking.keep="all"``).
        - Partial Mode (``metadata["partial"] = True`` on the last assistant
          message).
        - Tool result messages (``tool_call_id``).
        """
        role_str = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
        metadata = msg.metadata or {}

        # K3 dynamic tools: a system message that declares tools for the turns
        # that follow ({"role": "system", "tools": [...]}, no content).
        if role_str == "system" and metadata.get("tools"):
            declared = []
            for t in metadata["tools"]:
                if isinstance(t, Tool):
                    declared.append({"type": "function", "function": t.model_dump()})
                else:
                    declared.append(dict(t))
            out: dict[str, Any] = {"role": "system", "tools": declared}
            if msg.content:
                out["content"] = msg.content
            return out

        # --- Resolve content (string or multimodal array) ---
        content: Any = msg.content

        if "content_parts" in metadata:
            # Caller supplied fully-formed Moonshot content parts.
            content = metadata["content_parts"]
        else:
            inline_images = metadata.get("inline_images") or []
            inline_videos = metadata.get("inline_videos") or []
            if inline_images or inline_videos:
                parts: list[dict[str, Any]] = []
                # Text first or last is acceptable; Moonshot docs put media
                # first then the text instruction.  Preserve that ordering.
                for img in inline_images:
                    p = self._normalize_media_part(img, "image_url")
                    if p:
                        parts.append(p)
                for vid in inline_videos:
                    p = self._normalize_media_part(vid, "video_url")
                    if p:
                        parts.append(p)
                if msg.content:
                    parts.append({"type": "text", "text": msg.content})
                content = parts

        msg_dict: dict[str, Any] = {"role": role_str, "content": content}

        # Tool message needs tool_call_id.
        if msg.role == LLMCoreRole.TOOL and msg.tool_call_id:
            msg_dict["tool_call_id"] = msg.tool_call_id

        # Assistant message may carry tool_calls, reasoning_content, partial.
        # First-class Message.tool_calls (R-2) takes precedence over the legacy
        # metadata channel so native tool-role results pair correctly.
        if role_str == "assistant":
            tool_calls = getattr(msg, "tool_calls", None) or metadata.get("tool_calls")
            if tool_calls:
                msg_dict["tool_calls"] = tool_calls
            # Moonshot/kimi REJECTS an empty *or null* assistant content
            # ("the message at position N with role 'assistant' must not be
            # empty"), unlike OpenAI which accepts it (with or without
            # tool_calls).  Two cases produce an empty assistant turn: a
            # tool-calling turn with no prose, and the spurious empty-text
            # assistant message wairu/llmcore stores when a response is
            # tool_calls-only.  Both must carry a non-empty placeholder.
            if not msg_dict.get("content"):
                msg_dict["content"] = " "
            if "reasoning_content" in metadata:
                # Preserved Thinking: forward historical reasoning as-is.
                msg_dict["reasoning_content"] = metadata["reasoning_content"]
            if metadata.get("partial"):
                msg_dict["partial"] = True

        # Optional name field (also used by Partial Mode role-play personas).
        name = metadata.get("name")
        if name:
            msg_dict["name"] = name

        return msg_dict

    @property
    def supports_chat_http_observation(self) -> bool:
        return True

    def supports_recorded_stream(self, model: str | None = None) -> bool:
        return self.supports_stream_completion_receipts

    supports_guarded_chat_stream = True
    supports_guarded_context_recovery = True

    @property
    def supports_guarded_tool_cutoff_receipts(self) -> bool:
        return self.responses_api == "always"

    @property
    def supports_guarded_buffered_chat(self) -> bool:
        return self.responses_api != "always"

    def supports_guarded_buffered_chat_for_model(self, model: str) -> bool:
        return self.responses_api == "always" and self.chat_destination_for_model(model) is not None

    def stream_receipt_options(self) -> dict[str, Any]:
        return {"verify_stream_terminal": True} if self.responses_api == "always" else {}

    def chat_destination_revision(self) -> str | None:
        api = RESPONSES_API if self.responses_api == "always" else CHAT_COMPLETIONS_API
        return native_chat_revision(self._client, api=api)

    async def chat_completion(
        self,
        context: ContextPayload,
        model: str | None = None,
        stream: bool = False,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        guarded_attempt: GuardedAttempt | None = None,
        disable_sdk_retries: bool = False,
        context_recovery: ContextRecoveryDispatch | None = None,
        http_capture: HttpCapture | None = None,
        verify_stream_terminal: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """Perform a chat completion against the Kimi (Moonshot) API.

        Extends the OpenAI-compatible flow with:

        - Automatic ``thinking`` injection (capability-gated by model family).
        - Fixed-sampling-parameter stripping for ``kimi-k2.5`` / ``kimi-k2.6``.
        - ``reasoning_content`` extraction in both streaming and non-streaming
          modes (see :meth:`extract_reasoning_content`).
        - Multimodal (image + video) content assembly.

        Additional kwargs accepted:

        - ``thinking``: ``dict | str | bool | None`` — override thinking mode.
        - ``thinking_keep``: ``"all" | None`` — Preserved Thinking (k2.6).
        - ``response_format``: structured-output control.
        - ``prompt_cache_key`` / ``safety_identifier``: passthrough.

        Returns:
            A response dict (``stream=False``) or an async generator of chunk
            dicts (``stream=True``).
        """
        if not self._client:
            raise ProviderError(self.get_name(), "Client not initialized.")

        model_name = model or self.default_model

        # Validate kwargs (reject genuinely unknown parameters early).
        supported = self.get_supported_parameters(model_name)
        for key in list(kwargs.keys()):
            if key not in supported:
                raise ValueError(f"Unsupported parameter '{key}' for Kimi provider.")

        # Validate context.
        if not (isinstance(context, list) and all(isinstance(m, Message) for m in context)):
            raise ProviderError(self.get_name(), "Context must be list[Message].")

        messages_payload = [self._build_message_payload(m) for m in context]
        if not messages_payload:
            raise ProviderError(self.get_name(), "No valid messages.")

        # --- Tool schema ---
        tools_payload = None
        if tools:
            tools_payload = [{"type": "function", "function": t.model_dump()} for t in tools]

        kwargs = dict(kwargs)
        self._apply_effort(model_name, kwargs)

        if self.responses_api == "always":
            with http_scope(http_capture):
                return await self._responses_completion(
                    context, model_name, stream=stream, tools=tools, tool_choice=tool_choice, params=kwargs,
                    disable_sdk_retries=disable_sdk_retries, verify_stream_terminal=verify_stream_terminal,
                    context_recovery=context_recovery, guarded_attempt=guarded_attempt,
                )

        # --- Build API kwargs ---
        api_kwargs: dict[str, Any] = {}
        extra_body: dict[str, Any] = {}

        # Thinking mode (top-level body field via extra_body).
        thinking_obj = self._resolve_thinking(model_name, kwargs)
        if thinking_obj is not None:
            extra_body["thinking"] = thinking_obj

        # max_tokens is deprecated in favour of max_completion_tokens.
        if "max_tokens" in kwargs and "max_completion_tokens" not in kwargs:
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")

        # Strip fixed sampling params for the K3 / k2.x families.
        strip_sampling = _model_has_fixed_sampling(model_name)
        rejected = self._REJECTED_PARAMS.get(model_name, set())
        for key, val in kwargs.items():
            if strip_sampling and key in _FIXED_SAMPLING_KEYS:
                logger.debug(
                    "Skipping '%s' (fixed/ignored for model '%s').", key, model_name
                )
                continue
            if key in rejected:
                continue
            # Moonshot extensions the OpenAI SDK does not type go via extra_body.
            if key in ("prompt_cache_key", "safety_identifier", "prompt_cache_options", "reasoning_effort"):
                extra_body[key] = val
            else:
                api_kwargs[key] = val

        if tools_payload:
            api_kwargs["tools"] = tools_payload
        if tool_choice:
            api_kwargs["tool_choice"] = tool_choice

        # Request usage in the final stream chunk.
        if stream:
            api_kwargs.setdefault("stream_options", {"include_usage": True})

        if extra_body:
            api_kwargs["extra_body"] = extra_body

        # --- Logging ---
        if self.log_raw_payloads_enabled and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "RAW KIMI REQUEST: %s",
                json.dumps(
                    {
                        "model": model_name,
                        "messages": messages_payload,
                        "stream": stream,
                        **api_kwargs,
                    },
                    indent=2,
                    default=str,
                ),
            )

        # --- API call (a parameter the model fixes is dropped and retried) ---
        while True:
            try:
                with http_scope(http_capture):
                    if guarded_attempt is not None:
                        if "max_completion_tokens" in self._REJECTED_PARAMS.get(model_name, set()):
                            raise SpendError("Selected model rejects the required output cap")
                        if stream:
                            return guarded_attempt.stream(
                                self._client, messages_payload, api_kwargs, output_key="max_completion_tokens",
                                chunks=self._stream_chunks, extract_text=self.extract_delta_content,
                                map_error=self._map_error, context_recovery=context_recovery,
                                allow_usage_trailer=self.supports_usage_trailer_replay,
                            )
                        resp = await guarded_attempt.create(
                            self._client, messages_payload, api_kwargs,
                            output_key="max_completion_tokens", map_error=self._map_error,
                            context_recovery=context_recovery,
                        )
                    elif context_recovery:
                        resp = await context_recovery.send(self._client, messages_payload, api_kwargs, stream=stream)
                    else:
                        client = self._client.with_options(max_retries=0) if disable_sdk_retries else self._client
                        resp = await client.chat.completions.create(
                            model=model_name,
                            messages=messages_payload,
                            stream=stream,
                            **api_kwargs,
                        )  # type: ignore[arg-type]
                break
            except OpenAIAPIStatusError as e:
                pooled = guarded_attempt is not None and guarded_attempt.quote.configured_instance is not None
                if (pooled or context_recovery or e.status_code not in (400, 422)
                        or not self._learn_rejection(e, api_kwargs, model_name)):
                    raise self._map_error(e, model_name) from e
            except (SpendError, ContextRequestRejected, ContextRetryRefused):
                raise
            except OpenAIError as e:
                raise self._map_error(e, model_name) from e
            except Exception as e:
                logger.error("Unexpected Kimi error: %s", e, exc_info=True)
                raise ProviderError(self.get_name(), f"Unexpected error: {e}") from e

        if stream:
            return self._stream_chunks(resp, model_name)

        response_dict = resp.model_dump(exclude_none=True)  # type: ignore[union-attr]
        if self.log_raw_payloads_enabled and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "RAW KIMI RESPONSE: %s",
                json.dumps(response_dict, indent=2, default=str),
            )
        return response_dict

    async def _stream_chunks(self, resp: Any, model_name: str) -> AsyncGenerator[dict[str, Any], None]:
        """Chunk dicts; the finish chunk also carries the whole turn's
        reasoning as ``replay_reasoning_content`` (for assistant_replay_metadata)."""
        reasoning: list[str] = []
        try:
            _replay_tail: dict[str, Any] = {}
            async for chunk in resp:
                chunk_dict = chunk.model_dump(exclude_none=True)
                if self.log_raw_payloads_enabled and logger.isEnabledFor(logging.DEBUG):
                    logger.debug("RAW KIMI STREAM CHUNK: %s", json.dumps(chunk_dict, default=str))
                for choice in chunk_dict.get("choices") or []:
                    if choice.get("index", 0) != 0:
                        continue
                    delta = choice.setdefault("delta", {})
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    if choice.get("finish_reason") and reasoning:
                        delta["replay_reasoning_content"] = "".join(reasoning)
                carry_replay_to_tail(chunk_dict, _replay_tail)
                yield chunk_dict
        except OpenAIError as e:
            raise self._map_error(e, model_name) from e
        finally:
            if close := getattr(resp, "close", None):
                await close()

    def _apply_effort(self, model_name: str, kwargs: dict[str, Any]) -> None:
        """Map llmcore's ``effort`` onto this model family.

        K3: ``reasoning_effort`` within the listed levels (low/high/max);
        ``"none"`` is passed through (it turns reasoning off, measured).
        k2.6: ``"none"`` disables thinking, anything else enables it.
        k2.7-code: always thinks, so ``effort`` changes nothing.
        """
        effort = kwargs.pop("effort", None)
        if effort is None:
            return
        effort = str(effort).strip().lower()
        family = _model_family(model_name)
        if family == "k3":
            if "reasoning_effort" in kwargs:
                return
            if effort == "none":
                kwargs["reasoning_effort"] = "none"
                return
            levels = self._discovered_efforts.get(model_name) or list(_K3_EFFORTS)
            value = effort if effort in levels else nearest_effort(effort, levels)
            if value:
                kwargs["reasoning_effort"] = value
        elif family in ("k2.5", "k2.6") and "thinking" not in kwargs:
            kwargs["thinking"] = "disabled" if effort == "none" else "enabled"
        else:
            logger.debug("Kimi model '%s' has no effort control; effort=%r ignored.", model_name, effort)

    def _learn_rejection(self, error: Exception, api_kwargs: dict[str, Any], model_name: str) -> bool:
        """Drop a parameter whose value this model fixes; True to retry."""
        match = _RX_ONLY_ALLOWED.search(str(error))
        if not match:
            return False
        name = match.group(1).lower()
        extra = api_kwargs.get("extra_body") or {}
        if name in api_kwargs and name not in ("model", "messages"):
            api_kwargs.pop(name)
        elif name in extra:
            extra.pop(name)
        else:
            return False
        self._REJECTED_PARAMS.setdefault(model_name, set()).add(name)
        logger.warning(
            "Kimi model %s fixes '%s'; retrying without it (remembered).", model_name, name
        )
        return True

    def _map_error(self, e: Exception, model_name: str) -> ProviderError:
        """An SDK error as a ProviderError with Moonshot's specific cases."""
        if isinstance(e, OpenAIAPITimeoutError):
            return ProviderError(self.get_name(), f"Timeout: {e}", model_name=model_name)
        if isinstance(e, OpenAIAPIConnectionError):
            return ProviderError(self.get_name(), f"Connection error: {e}", model_name=model_name)
        if not isinstance(e, OpenAIAPIStatusError):
            return ProviderError(self.get_name(), f"API Error: {e}", model_name=model_name)
        status = e.status_code
        msg = str(e)
        low = msg.lower()
        if status == 400 and (
            "token limit" in low
            or "exceeded model token limit" in low
            or "token length too long" in low
            or "context length" in low
        ):
            return ContextLengthError(
                model_name=model_name,
                limit=self.get_max_context_length(model_name),
                actual=0,
                message=msg,
            )
        if status == 404 and ("not found" in low or "model" in low):
            return ProviderError(
                self.get_name(),
                f"Model '{model_name}' not found on Kimi (or no access). Current models: "
                f"kimi-k3.1-pro, kimi-k3, kimi-k2.7-code (+ -highspeed), kimi-k2.6. "
                f"The moonshot-v1 series is no longer listed. Original error: {msg}",
                model_name=model_name,
                status_code=status,
                retryable=False,
            )
        if status == 429 and ("quota" in low or "balance" in low or "suspended" in low):
            return ProviderError(
                self.get_name(),
                f"Kimi quota/balance issue. Check balance at "
                f"https://platform.kimi.ai/console. Error: {msg}",
                model_name=model_name,
                status_code=status,
                retryable=False,
                original_exception=e,
            )
        if status == 401:
            return ProviderError(
                self.get_name(),
                f"Kimi authentication failed. Verify the key matches the platform of "
                f"base_url ({self._base_url}): platform.kimi.ai, platform.moonshot.cn and "
                f"Kimi Code (api.kimi.com/coding, KIMI_API_KEY) keys are not "
                f"interchangeable. Error: {msg}",
                model_name=model_name,
                status_code=status,
                retryable=False,
            )
        return ProviderError(
            self.get_name(), f"API Error ({status}): {msg}", model_name=model_name,
            status_code=status, original_exception=e,
        )

    async def _responses_completion(
        self,
        context: list[Message],
        model_name: str,
        *,
        stream: bool,
        tools: list[Tool] | None,
        tool_choice: Any,
        params: dict[str, Any],
        disable_sdk_retries: bool = False,
        verify_stream_terminal: bool = False,
        context_recovery: ContextRecoveryDispatch | None = None,
        guarded_attempt: GuardedAttempt | None = None,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """Chat through Moonshot's ``/v1/responses`` (Chat Completions shape out)."""
        params = dict(params)
        for name in ("thinking", "thinking_keep", "stream_options", "prompt_cache_options", "prediction"):
            params.pop(name, None)
        if _model_has_fixed_sampling(model_name):
            for name in _FIXED_SAMPLING_KEYS:
                params.pop(name, None)
        input_indices = context_recovery.prepare_responses_input(params) if context_recovery is not None else None
        body = rsp.build_responses_request(
            model_name, context, stream=stream, tools=tools, tool_choice=tool_choice,
            input_indices=input_indices, **params
        )
        if self.log_raw_payloads_enabled and logger.isEnabledFor(logging.DEBUG):
            logger.debug("RAW KIMI RESPONSES REQUEST: %s", json.dumps(body, default=str))
        client = self._client.with_options(max_retries=0) if disable_sdk_retries else self._client
        return await rsp.sdk_create(
            client, body, stream=stream, provider=self.get_name(), map_error=self._map_error,
            verify_terminal=verify_stream_terminal, context_recovery=context_recovery,
            input_indices=tuple(input_indices or ()), guarded_attempt=guarded_attempt,
            extract_text=self.extract_delta_content,
        )

    def assistant_replay_metadata(self, response: dict[str, Any]) -> dict[str, Any]:
        """The reasoning to send back with the next assistant turn.

        K3 and k2.7 preserve thinking across turns from each assistant turn's
        ``reasoning_content``; without it a tool loop stops reasoning after the
        first call (measured 2026-11-16). On the Responses route, the reasoning
        items. For a stream, pass the chunk that carries the finish reason.
        """
        try:
            choice = (response.get("choices") or [{}])[0]
            source = choice.get("message") or choice.get("delta") or {}
        except (AttributeError, IndexError, TypeError):
            return {}
        if source.get("reasoning_items"):
            return {"reasoning_items": list(source["reasoning_items"])}
        text = source.get("replay_reasoning_content") or (
            choice.get("message") or {}
        ).get("reasoning_content")
        return {"reasoning_content": text} if text else {}

    # =========================================================================
    # Response extraction
    # =========================================================================

    def extract_response_content(self, response: dict[str, Any]) -> str:
        """Extract the final text content from a non-streaming response."""
        try:
            choices = response.get("choices", [])
            if not choices:
                return ""
            return choices[0].get("message", {}).get("content") or ""
        except (KeyError, IndexError, TypeError) as e:
            logger.warning("Failed to extract Kimi content: %s", e)
            return ""

    def extract_delta_content(self, chunk: dict[str, Any]) -> str:
        """Extract text delta from a streaming chunk."""
        try:
            choices = chunk.get("choices", [])
            if not choices:
                return ""
            return choices[0].get("delta", {}).get("content") or ""
        except (KeyError, IndexError, TypeError):
            return ""

    def extract_reasoning_content(self, response: dict[str, Any]) -> str | None:
        """Extract the ``reasoning_content`` from a non-streaming response.

        Present when thinking mode is enabled.  Returns ``None`` otherwise.
        """
        try:
            choices = response.get("choices", [])
            if not choices:
                return None
            return choices[0].get("message", {}).get("reasoning_content")
        except (KeyError, IndexError, TypeError):
            return None

    def extract_delta_reasoning_content(self, chunk: dict[str, Any]) -> str | None:
        """Extract the ``reasoning_content`` delta from a streaming chunk.

        Per Moonshot docs, ``reasoning_content`` deltas always precede the
        first ``content`` delta in a thinking-enabled stream.
        """
        try:
            choices = chunk.get("choices", [])
            if not choices:
                return None
            return choices[0].get("delta", {}).get("reasoning_content")
        except (KeyError, IndexError, TypeError):
            return None

    def extract_tool_calls(self, response: dict[str, Any]) -> list[ToolCall]:
        """Extract tool calls from a Kimi response."""
        out: list[ToolCall] = []
        try:
            choices = response.get("choices", [])
            if not choices:
                return out
            raw_calls = choices[0].get("message", {}).get("tool_calls")
            if not raw_calls:
                return out
            for tc in raw_calls:
                if tc.get("type", "function") != "function":
                    continue
                func = tc.get("function", {})
                args_str = func.get("arguments", "{}")
                try:
                    args_dict = json.loads(args_str)
                except (json.JSONDecodeError, TypeError):
                    args_dict = {"_raw": args_str}
                out.append(
                    ToolCall(
                        id=tc.get("id", ""),
                        name=func.get("name", ""),
                        arguments=args_dict,
                    )
                )
        except (KeyError, IndexError, TypeError) as e:
            logger.warning("Failed to extract Kimi tool calls: %s", e)
        return out

    def extract_usage_details(self, response: dict[str, Any]) -> dict[str, Any]:
        """Usage with Moonshot's cache breakdown.

        ``prompt_tokens_details.cached_tokens`` (cache reads) and
        ``cache_write_tokens`` (writes) are both included in
        ``prompt_tokens``; older responses put ``cached_tokens`` top-level.
        """
        usage = response.get("usage", {})
        if not usage:
            return {}
        details = usage.get("prompt_tokens_details") or {}
        result: dict[str, Any] = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            # Cache reads and writes are both part of prompt_tokens (docs).
            "cached_tokens": details.get("cached_tokens", usage.get("cached_tokens")),
            "cache_write_tokens": details.get("cache_write_tokens"),
        }
        cd = usage.get("completion_tokens_details", {})
        if cd:
            result["reasoning_tokens"] = cd.get("reasoning_tokens")
        return result

    def extract_finish_reason(self, response: dict[str, Any]) -> str | None:
        """Extract finish reason (``stop`` | ``length`` | ``tool_calls``)."""
        try:
            choices = response.get("choices", [])
            if not choices:
                return None
            return choices[0].get("finish_reason")
        except (KeyError, IndexError, TypeError):
            return None

    # =========================================================================
    # Token counting (real Moonshot estimate endpoint)
    # =========================================================================

    async def estimate_tokens(
        self, messages_payload: list[dict[str, Any]], model: str | None = None
    ) -> int | None:
        """Call ``POST /v1/tokenizers/estimate-token-count`` for an exact count.

        Args:
            messages_payload: Moonshot-format message dicts.
            model: Model id (defaults to the provider default).

        Returns:
            The estimated total token count, or ``None`` on failure (caller
            should fall back to a heuristic count).
        """
        if self._http is None:
            return None
        model_name = model or self.default_model
        try:
            resp = await self._http.post(
                "/v1/tokenizers/estimate-token-count",
                json={"model": model_name, "messages": messages_payload},
            )
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                logger.debug("Kimi estimate error: %s", data["error"])
                return None
            return int(data.get("data", {}).get("total_tokens"))
        except Exception as e:
            logger.debug("Kimi estimate-token-count failed: %s", e)
            return None

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Count tokens for a single text string.

        Prefers the Moonshot estimate endpoint (exact); falls back to tiktoken
        ``cl100k_base`` and finally a character heuristic.
        """
        if not text:
            return 0
        exact = await self.estimate_tokens(
            [{"role": "user", "content": text}], model=model
        )
        if exact is not None:
            return max(0, exact)
        if self._encoding:
            return await asyncio.to_thread(lambda: len(self._encoding.encode(text)))
        return max(1, int(len(text) * 0.3))

    async def count_message_tokens(
        self, messages: list[Message], model: str | None = None
    ) -> int:
        """Count total tokens for a list of messages.

        Uses the Moonshot estimate endpoint over the fully-built payload
        (accounting for role overhead and multimodal parts); falls back to a
        tiktoken/heuristic per-message sum.
        """
        payload = [self._build_message_payload(m) for m in messages]
        exact = await self.estimate_tokens(payload, model=model)
        if exact is not None:
            return max(0, exact)

        # Heuristic fallback (text content only; multimodal parts are
        # under-counted, which the estimate endpoint avoids).
        if self._encoding:
            n = 0
            for m in messages:
                n += 3
                rv = m.role.value if hasattr(m.role, "value") else str(m.role)
                try:
                    n += len(self._encoding.encode(rv))
                    n += len(self._encoding.encode(m.content or ""))
                except Exception:
                    n += max(1, int((len(rv) + len(m.content or "")) * 0.3))
            return n + 3

        total = sum(
            len(m.content or "")
            + len(m.role.value if hasattr(m.role, "value") else str(m.role))
            for m in messages
        )
        return max(1, int(total * 0.3) + len(messages) * 4)

    # =========================================================================
    # Auxiliary Moonshot REST helpers
    # =========================================================================

    async def check_balance(self) -> dict[str, Any]:
        """Return account balance via ``GET /v1/users/me/balance``.

        Returns:
            The ``data`` object: ``available_balance`` / ``voucher_balance`` /
            ``cash_balance`` (USD).

        Raises:
            ProviderError: If the HTTP client is unavailable or the call fails.
        """
        if self._http is None:
            raise ProviderError(self.get_name(), "httpx client unavailable for balance check.")
        try:
            resp = await self._http.get("/v1/users/me/balance")
            resp.raise_for_status()
            return resp.json().get("data", {})
        except Exception as e:
            raise ProviderError(self.get_name(), f"Balance check failed: {e}")

    async def upload_file(
        self, data: bytes, filename: str, purpose: str = "file-extract"
    ) -> str:
        """Upload a file to Moonshot storage and return its file id.

        For vision, reference the returned id as ``ms://<file_id>`` in an
        ``inline_images`` / ``inline_videos`` entry.

        Args:
            data: Raw file bytes.
            filename: Original file name (used for content-type inference).
            purpose: Upload purpose. ``"file-extract"`` for document QA;
                ``"video"`` / image purposes for vision uploads.

        Returns:
            The uploaded file id.

        Raises:
            ProviderError: On upload failure.
        """
        if self._http is None:
            raise ProviderError(self.get_name(), "httpx client unavailable for file upload.")
        try:
            resp = await self._http.post(
                "/v1/files",
                files={"file": (filename, data)},
                data={"purpose": purpose},
            )
            resp.raise_for_status()
            return resp.json().get("id", "")
        except Exception as e:
            raise ProviderError(self.get_name(), f"File upload failed: {e}")

    # =========================================================================
    # Resource cleanup
    # =========================================================================

    async def close(self) -> None:
        """Close the OpenAI SDK client and the raw httpx client."""
        errors: list[Exception] = []
        if self._client:
            try:
                await self._client.close()
            except Exception as e:
                errors.append(e)
                logger.error("Error closing Kimi OpenAI client: %s", e)
        if self._http is not None:
            try:
                await self._http.aclose()
            except Exception as e:
                errors.append(e)
                logger.error("Error closing Kimi httpx client: %s", e)
        self._client = None
        self._http = None
        if not errors:
            logger.info("KimiProvider closed.")
