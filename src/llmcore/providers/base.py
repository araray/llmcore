# src/llmcore/providers/base.py
"""
Abstract Base Class for Large Language Model (LLM) Providers.

This module defines the common interface that all specific LLM provider
implementations (e.g., OpenAI, Anthropic, Ollama) must adhere to within
the LLMCore library.

UPDATED: Added instrumentation points for observability metrics and tracing.
UPDATED: Added get_models_details() abstract method for dynamic model discovery.
UPDATED: Added tools and tool_choice parameters to chat_completion() for unified tool-calling.
"""

import abc
import time
from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import urlsplit

# Import models for type hinting
from ..models import Message, ModelDetails, Role, Tool

if TYPE_CHECKING:
    from ..model_cards.schema import ModelCard

ModelCardLookup = Callable[[str, str], "ModelCard | None"]

# Define a type alias for the context payload that can be passed to providers.
ContextPayload = list[Message]


# Exact SDK data residency hosts only. Never infer a trusted endpoint from a suffix.
_OPENAI_HOSTS = frozenset({
    "api.openai.com", "us.api.openai.com", "eu.api.openai.com", "ae.api.openai.com",
    "au.api.openai.com", "in.api.openai.com", "jp.api.openai.com",
})


def is_openai_api_endpoint(url: str | None) -> bool:
    """Recognize the default and regional HTTPS endpoints of the OpenAI SDK."""
    if not url:
        return True
    try:
        endpoint = urlsplit(url)
        return (
            endpoint.scheme == "https" and endpoint.hostname in _OPENAI_HOSTS
            and endpoint.port in {None, 443} and endpoint.username is None and endpoint.password is None
        )
    except (ValueError, TypeError):
        return False


def flatten_tool_messages_for_text_protocol(messages: list[Message]) -> list[Message]:
    """Downgrade tool-protocol messages for providers without native support.

    Fallback for providers whose wire format has no tool role (R-2): each
    ``role="tool"`` message is rendered as a plain user-role text message, and
    assistant messages keep their text content (structured ``tool_calls`` are
    not re-rendered — providers without native tool calling never see them).
    Messages that carry no tool-protocol data are passed through unchanged, so
    this is a no-op for existing callers.

    Args:
        messages: The prepared context payload.

    Returns:
        A new list with tool-role messages rewritten as user-role text.
    """
    flattened: list[Message] = []
    for msg in messages:
        if msg.role == Role.TOOL:
            call_id = msg.tool_call_id or "unknown"
            flattened.append(
                msg.model_copy(
                    update={
                        "role": Role.USER,
                        "content": f"[Tool result for call {call_id}]:\n{msg.content}",
                        "tool_call_id": None,
                    }
                )
            )
        else:
            flattened.append(msg)
    return flattened


def adapter_name(provider: "BaseProvider") -> str:
    """Return the adapter identity used in routing and saved receipts."""
    return getattr(type(provider), "model_card_provider", None) or provider.get_name()


def chat_model_card_namespaces(provider: "BaseProvider") -> tuple[str, ...]:
    """Search the configured instance before its shared model-card namespace."""
    name = provider.get_name()
    shared = getattr(type(provider), "shared_chat_model_card_namespace", None) or adapter_name(provider)
    return (name,) if name == shared else (name, shared)


def find_chat_model_card(provider: "BaseProvider", model: str, lookup: ModelCardLookup) -> "ModelCard | None":
    for namespace in chat_model_card_namespaces(provider):
        if (card := lookup(namespace, model)) is not None:
            return card
    return None


class BaseProvider(abc.ABC):
    """
    Abstract Base Class for LLM provider integrations.

    Ensures all providers offer a consistent set of core functionalities:
    - Initialization with configuration.
    - Dynamic discovery of model details and supported parameters.
    - Performing chat completions, with standardized support for streaming and tool calling.
    - Counting tokens accurately according to the provider's model.

    UPDATED: Added instrumentation methods for observability integration.
    UPDATED: Added get_models_details() abstract method for dynamic model capability discovery.
    UPDATED: Enhanced chat_completion() method signature with unified tool-calling support.
    """

    # Fixed card namespace for a native adapter whose get_name() can be a deployment alias.
    model_card_provider: ClassVar[str | None] = None
    # Technical card fallback for adapters that retain an instance-specific routing identity.
    shared_chat_model_card_namespace: ClassVar[str | None] = None
    _model_card_lookup: ModelCardLookup | None = None
    _chat_response_schema_default: ClassVar[bool] = False
    # Opt in when text streams expose a provider terminal choice, even on empty replies.
    supports_stream_completion_receipts: ClassVar[bool] = False
    # Default denomination of the adapter's documented usage.cost field.
    usage_cost_currency: ClassVar[str | None] = None
    log_raw_payloads_enabled: bool
    # Card namespace for token estimates when an instance has no card of its own.
    shared_token_tariff_namespace: str | None = None

    #: Set while ``get_max_context_length`` runs, by ``_assume_context_length``.
    _context_length_assumed: bool = False

    @abc.abstractmethod
    def __init__(self, config: dict[str, Any], log_raw_payloads: bool = False):
        """
        Initialize the provider with its specific configuration.

        Args:
            config: A dictionary containing provider-specific settings loaded
                    from the main LLMCore configuration (e.g., api_key,
                    base_url, default_model, timeout).
            log_raw_payloads: A boolean flag indicating whether raw request/response
                              payloads should be logged by this provider instance.
        """
        self.log_raw_payloads_enabled = log_raw_payloads
        # Instance name injected by ProviderManager to distinguish
        # OpenAI-compatible providers (deepseek, xai, mistral, etc.)
        self._provider_instance_name: str | None = config.get("_instance_name")

    def _chat_model_card(self, model: str) -> "ModelCard | None":
        if self._model_card_lookup is not None:
            return find_chat_model_card(self, model, self._model_card_lookup)
        from ..model_cards.registry import get_model_card_registry

        return find_chat_model_card(self, model, get_model_card_registry().get)

    def supports_chat_response_schema(self, model: str) -> bool:
        """Declare native JSON Schema decoding for the configured chat route."""
        if "response_format" not in self.get_supported_parameters(model):
            return False
        card = self._chat_model_card(model)
        if card is not None and "structured_output" in card.capabilities.model_fields_set:
            return card.capabilities.structured_output
        return self._chat_response_schema_default

    @abc.abstractmethod
    def get_name(self) -> str:
        """
        Return the unique identifier name for this provider.

        Examples: "openai", "anthropic", "ollama", "gemini".

        Returns:
            The provider's name as a string.
        """
        pass

    def chat_destination_revision(self) -> str | None:
        """Return the default native guarded chat destination identity, if supported."""
        return None

    def chat_destination_for_model(self, model: str) -> str | None:
        """Return the native destination revision for an exact configured model."""
        return self.chat_destination_revision()

    def buffered_chat_destination_for_model(self, model: str) -> str | None:
        """Return the destination that can certify an unsent buffered request."""
        preview = getattr(self, "buffered_chat_destination_revision", None)
        return preview() if callable(preview) else None

    def assistant_replay_metadata(self, response: dict[str, Any]) -> dict[str, Any]:
        """Metadata to attach to the next assistant ``Message`` built from ``response``.

        Several providers need more than the text and tool calls to continue a
        tool loop correctly. Anthropic needs its thinking blocks with their
        signatures, OpenAI's Responses API its encrypted reasoning items, and
        DeepSeek/Kimi their ``reasoning_content``. Put what this returns into
        that assistant message's ``metadata`` and the provider replays the turn
        faithfully on the next request. The default is ``{}``: nothing beyond
        text and tool calls is needed.
        """
        return {}

    async def warm_up(self) -> None:
        """Optionally prepare provider resources before the first real request.

        Providers may override this to perform cheap readiness work such as
        establishing a client session, loading a local model, or validating a
        default model. The base implementation is intentionally a no-op so the
        lifecycle is additive for all existing providers.
        """
        return None

    def supports_native_search(self, model: str | None = None) -> bool:
        """Whether this provider can attach a native web-search/grounding config.

        Providers with a first-class, server-side web search surface — OpenAI's
        ``web_search_options``, Google Gemini's Google Search grounding tool, or
        xAI Live Search (``search_parameters``) — override this to return
        ``True`` so the additive ``native_search=True`` chat option can route
        the request to that surface (plan §4/F9 dependency).

        The base implementation returns ``False`` so ``native_search`` is a safe
        no-op for every provider without such a surface: the option is dropped
        (logged at debug level by the caller) and never raises.

        Args:
            model: The model that would service the request. Providers may use
                it to refine support per model; the base signature accepts it so
                overrides can be model-aware without changing the contract.

        Returns:
            ``True`` if this provider can attach a native search config.
        """
        return False

    @abc.abstractmethod
    async def get_models_details(self) -> list[ModelDetails]:
        """
        Asynchronously discover and return detailed information about available models.

        This method should query the provider's API to get a list of models
        and their capabilities, such as context length and feature support.
        Implementations should consider caching the results to avoid excessive API calls.

        Returns:
            A list of `ModelDetails` objects, each describing an available model.
        """
        pass

    @abc.abstractmethod
    def get_supported_parameters(self, model: str | None = None) -> dict[str, Any]:
        """
        Return a schema describing the supported inference parameters for a model.

        This allows for pre-flight validation of parameters passed to chat_completion.
        The schema can be a simplified JSON Schema-like dictionary.

        Args:
            model: The specific model name. If None, returns parameters for the
                   provider's default model.

        Returns:
            A dictionary describing the supported parameters and their types/constraints.
            Example: {"temperature": {"type": "number"}, "top_p": {"type": "number"}}
        """
        pass

    @abc.abstractmethod
    def get_max_context_length(self, model: str | None = None) -> int:
        """
        Return the maximum context length (in tokens) for a specific model.

        This may use a combination of dynamically discovered data from `get_models_details`
        and internal fallback values.

        Args:
            model: The specific model name. If None, should return the limit
                   for the provider's default model.

        Returns:
            The maximum number of tokens allowed in the context window.
        """
        pass

    def _assume_context_length(self, tokens: int) -> int:
        """Return ``tokens`` as this provider's assumption for a model it does not know.

        ``get_max_context_length`` promises a number, because callers size a
        prompt with it. When no card, catalogue or vendor answer states the
        model's window, the provider returns a default. Passing that default
        through this method is what lets ``describe_max_context_length`` tell
        the caller the number is an assumption.

        Args:
            tokens: The default the provider falls back to.

        Returns:
            ``tokens``, unchanged.
        """
        self._context_length_assumed = True
        return tokens

    def describe_max_context_length(self, model: str | None = None) -> tuple[int, bool]:
        """Return ``get_max_context_length(model)`` and whether the provider knows the model.

        Args:
            model: The model name; the provider's default model when ``None``.

        Returns:
            ``(tokens, known)``. ``known`` is false when ``tokens`` is the
            provider's default for a model nothing describes, and true when it
            was read from a model card, the vendor's catalogue, the server or
            the provider's own table.
        """
        from ..context.budgeting import ContextWindowEvidence

        self._context_length_assumed = False
        try:
            determine = getattr(type(self), "get_context_window_evidence", None)
            if determine is not None:
                evidence = determine(self, model)
                if isinstance(evidence, ContextWindowEvidence):
                    return evidence.tokens, evidence.source not in {"default_fallback", "configured_fallback"}
            tokens = self.get_max_context_length(model)
            return tokens, not self._context_length_assumed
        finally:
            self._context_length_assumed = False

    @abc.abstractmethod
    async def chat_completion(
        self,
        context: ContextPayload,
        model: str | None = None,
        stream: bool = False,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """
        Perform a chat completion request to the provider's API.

        This is the core method for interacting with the LLM. It sends the
        prepared context and receives the model's response. It now includes
        standardized parameters for tool calling.

        Args:
            context: The context payload to send, as a list of `llmcore.models.Message` objects.
            model: The specific model identifier to use for this completion.
                   If None, the provider's configured default model should be used.
            stream: If True, the method should return an asynchronous generator
                    yielding raw response chunks (dictionaries) from the API.
            tools: An optional list of `llmcore.models.Tool` objects available for the LLM to call.
            tool_choice: An optional string to control how the model uses tools (e.g., "auto", "any").
            **kwargs: Additional provider-specific parameters (e.g., temperature, top_p).
                      These should be validated against `get_supported_parameters`.

        Returns:
            - If stream=False: A dictionary representing the complete API response.
            - If stream=True: An asynchronous generator yielding dictionaries of raw stream chunks.

        Raises:
            ProviderError: For any provider-specific errors (API, connection, etc.).
            ValueError: If an unsupported parameter is passed in `kwargs`.
        """
        pass

    @abc.abstractmethod
    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """
        Asynchronously count the number of tokens for a given text string.

        Args:
            text: The text string to count tokens for.
            model: The specific model context for token counting. If None,
                   uses the provider's default model.

        Returns:
            The number of tokens as an integer.
        """
        pass

    @abc.abstractmethod
    async def count_message_tokens(self, messages: list[Message], model: str | None = None) -> int:
        """
        Asynchronously count the total tokens for a list of messages.

        This should account for the provider's specific formatting overhead
        (e.g., roles, special tokens between messages).

        Args:
            messages: A list of `llmcore.models.Message` objects.
            model: The specific model context for token counting. If None,
                   uses the provider's default model.

        Returns:
            The total estimated token count for the messages.
        """
        pass

    @abc.abstractmethod
    def extract_response_content(self, response: dict[str, Any]) -> str:
        """
        Extract the text content from a non-streaming API response.

        Each provider has a different response structure. This method provides
        a unified interface for extracting the generated text content.

        Args:
            response: The raw response dictionary from chat_completion().

        Returns:
            The extracted text content as a string.

        Raises:
            KeyError: If the expected content field is not present.
        """
        pass

    @abc.abstractmethod
    def extract_delta_content(self, chunk: dict[str, Any]) -> str:
        """
        Extract the text delta from a streaming response chunk.

        Each provider has a different streaming chunk structure. This method
        provides a unified interface for extracting incremental text content.

        Args:
            chunk: A single chunk dictionary from a streaming response.

        Returns:
            The extracted text delta as a string, or empty string if none.
        """
        pass

    async def close(self) -> None:
        """
        Clean up any resources used by the provider, such as network sessions.
        This is an optional method; providers that do not need explicit cleanup
        can use this default pass-through implementation.
        """
        pass

    # ============================================================================
    # Optional: Multimodal Media APIs (TTS, STT, Image Generation)
    # ============================================================================
    #
    # These methods have default implementations that raise NotImplementedError.
    # Providers that support these capabilities should override them.
    # This keeps existing providers compatible without changes.

    async def generate_speech(
        self,
        text: str,
        *,
        voice: str = "alloy",
        model: str | None = None,
        response_format: str = "mp3",
        speed: float = 1.0,
        instructions: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Generate speech audio from text (Text-to-Speech).

        Args:
            text: The text to convert to speech.
            voice: Voice identifier (provider-specific).
            model: TTS model to use.  If None, uses provider default.
            response_format: Audio format (mp3, wav, opus, flac, aac, pcm).
            speed: Playback speed multiplier (0.25–4.0).
            instructions: Additional voice control instructions
                (supported by some models).
            **kwargs: Additional provider-specific parameters.

        Returns:
            A ``SpeechResult`` object (from ``models_multimodal``).

        Raises:
            NotImplementedError: If the provider does not support TTS.
            ProviderError: On API errors.
        """
        raise NotImplementedError(f"Provider '{self.get_name()}' does not support text-to-speech.")

    async def transcribe_audio(
        self,
        audio_data: bytes | str,
        *,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        response_format: str = "json",
        temperature: float | None = None,
        timestamp_granularities: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Transcribe audio to text (Speech-to-Text).

        Args:
            audio_data: Raw audio bytes or a file path string.
            model: STT model to use.  If None, uses provider default.
            language: Input language hint (ISO-639-1, e.g. ``"en"``).
            prompt: Optional text to guide transcription style.
            response_format: Output format (json, text, srt, verbose_json, vtt).
            temperature: Sampling temperature for transcription.
            timestamp_granularities: Timing detail level (``["word"]``,
                ``["segment"]``, or both).
            **kwargs: Additional provider-specific parameters.

        Returns:
            A ``TranscriptionResult`` object (from ``models_multimodal``).

        Raises:
            NotImplementedError: If the provider does not support STT.
            ProviderError: On API errors.
        """
        raise NotImplementedError(f"Provider '{self.get_name()}' does not support speech-to-text.")

    async def generate_image(
        self,
        prompt: str,
        *,
        model: str | None = None,
        n: int = 1,
        size: str | None = None,
        quality: str | None = None,
        response_format: str = "b64_json",
        style: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Generate images from a text prompt.

        Args:
            prompt: Text description of the desired image(s).
            model: Image generation model.  If None, uses provider default.
            n: Number of images to generate (1–10).
            size: Image dimensions (e.g. ``"1024x1024"``).
            quality: Quality level (standard, hd, low, medium, high, auto).
            response_format: ``"url"`` or ``"b64_json"``.
            style: Style hint (``"vivid"`` or ``"natural"``).
            **kwargs: Additional provider-specific parameters.

        Returns:
            An ``ImageGenerationResult`` object (from ``models_multimodal``).

        Raises:
            NotImplementedError: If the provider does not support image generation.
            ProviderError: On API errors.
        """
        raise NotImplementedError(
            f"Provider '{self.get_name()}' does not support image generation."
        )

    async def ocr(
        self,
        document: str | bytes | dict[str, Any],
        *,
        model: str | None = None,
        pages: list[int] | None = None,
        include_image_base64: bool | None = None,
        image_limit: int | None = None,
        image_min_size: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Process a document with OCR / document intelligence.

        Args:
            document: Can be a URL string, raw bytes, or a provider-specific
                dict describing the document source.
            model: OCR model to use.  If None, uses provider default.
            pages: List of page indices to process (0-based).
            include_image_base64: Include base64 image data in response.
            image_limit: Maximum number of images to extract.
            image_min_size: Minimum image dimension to extract.
            **kwargs: Additional provider-specific parameters
                (e.g. ``table_format``, ``document_annotation_format``).

        Returns:
            An ``OCRResult`` object (from ``models_multimodal``).

        Raises:
            NotImplementedError: If the provider does not support OCR.
            ProviderError: On API errors.
        """
        raise NotImplementedError(f"Provider '{self.get_name()}' does not support OCR.")

    async def create_embeddings(
        self,
        input_texts: str | list[str],
        *,
        model: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Create text embeddings.

        Args:
            input_texts: Single string or list of strings to embed.
            model: Embedding model.  If None, uses provider default.
            **kwargs: Additional provider-specific parameters.

        Returns:
            Raw API response dict with ``data``, ``model``, ``usage``.

        Raises:
            NotImplementedError: If the provider does not support embeddings.
            ProviderError: On API errors.
        """
        raise NotImplementedError(f"Provider '{self.get_name()}' does not support embeddings.")

    # ============================================================================
    # NEW: Observability Instrumentation Methods
    # ============================================================================

    def _create_llm_span(self, operation: str, model: str, **attributes):
        """
        Create a tracing span for an LLM operation.

        This method creates a distributed tracing span for LLM operations,
        allowing detailed tracing of API calls across the system.

        Args:
            operation: Name of the operation (e.g., "chat_completion", "token_count")
            model: Model name being used
            **attributes: Additional span attributes

        Returns:
            Span context manager or no-op context manager
        """
        try:
            from ..tracing import create_span, get_tracer

            tracer = get_tracer(f"llmcore.providers.{self.get_name()}")

            span_attributes = {
                "llm.provider": self.get_name(),
                "llm.model": model,
                "llm.operation": operation,
                **attributes,
            }

            return create_span(tracer, f"llm.{operation}", **span_attributes)

        except Exception as e:
            # Return no-op context manager if tracing fails
            import logging
            from contextlib import nullcontext

            logger = logging.getLogger(__name__)
            logger.debug(f"Failed to create LLM span: {e}")
            return nullcontext()

    async def _instrumented_chat_completion(
        self,
        context: ContextPayload,
        model: str | None = None,
        stream: bool = False,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """
        Instrumented wrapper for chat_completion that adds observability.

        This method provides a template for concrete providers to add
        observability instrumentation around their chat_completion calls.
        Providers should override this method and call their actual implementation
        within the instrumentation wrapper.

        Args:
            context: The context payload to send
            model: The specific model identifier to use
            stream: If True, return an async generator of chunks
            tools: Optional list of tools available for the LLM
            tool_choice: Optional tool choice strategy
            **kwargs: Additional provider-specific parameters

        Returns:
            API response or async generator of chunks
        """
        actual_model = model or self.default_model if hasattr(self, "default_model") else "unknown"
        start_time = time.time()
        error = None
        input_tokens = None
        output_tokens = None

        # Create tracing span
        span_attributes = {
            "llm.stream": stream,
            "llm.tools_available": len(tools) if tools else 0,
            "llm.tool_choice": tool_choice,
            "llm.context_messages": len(context),
        }

        with self._create_llm_span("chat_completion", actual_model, **span_attributes) as span:
            try:
                # Call the actual implementation
                result = await self.chat_completion(
                    context=context,
                    model=model,
                    stream=stream,
                    tools=tools,
                    tool_choice=tool_choice,
                    **kwargs,
                )

                # Extract token counts from response if available
                if not stream and isinstance(result, dict):
                    usage = result.get("usage", {})
                    input_tokens = usage.get("prompt_tokens")
                    output_tokens = usage.get("completion_tokens")

                return result

            except Exception as e:
                error = type(e).__name__
                if span:
                    from ..tracing import record_span_exception

                    record_span_exception(span, e)
                raise
            finally:
                duration = time.time() - start_time

                # Add span attributes
                if span:
                    from ..tracing import add_span_attributes

                    add_span_attributes(
                        span,
                        {
                            "llm.duration_seconds": duration,
                            "llm.input_tokens": input_tokens,
                            "llm.output_tokens": output_tokens,
                            "llm.success": error is None,
                        },
                    )


def carry_replay_to_tail(chunk: dict[str, Any], state: dict[str, Any]) -> None:
    """Keep stream replay data on the last chunk a caller sees.

    Stream wrappers put the turn's reasoning (``replay_*`` keys) on the delta
    of the chunk with the finish reason. With usage reporting on, OpenAI-
    compatible servers send one more chunk after it, usage only and no
    choices, so ``assistant_replay_metadata(chunks[-1])`` found nothing
    (Friendli GLM-5.3, live 2026-11-16). Call this on every chunk before
    yielding it: it remembers the replay keys and copies them into a trailing
    choice-less chunk (no content, no second finish reason).
    """
    choices = chunk.get("choices") or []
    for choice in choices:
        delta = choice.get("delta") or {}
        found = {k: v for k, v in delta.items() if k.startswith("replay_")}
        if found:
            state.clear()
            state.update(found)
            return
    if not choices and state:
        chunk["choices"] = [{"index": 0, "delta": dict(state), "finish_reason": None}]
