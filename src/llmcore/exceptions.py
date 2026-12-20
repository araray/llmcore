# src/llmcore/exceptions.py
"""
Custom exceptions for the LLMCore library.

This module defines a hierarchy of custom exception classes to provide
more specific error information and allow for targeted error handling
by applications using LLMCore.

Exception Hierarchy:
    LLMCoreError (base)
    ├── ConfigError - Configuration loading or validation errors
    ├── ProviderError - LLM provider API errors
    ├── StorageError - Storage operation errors
    │   ├── SessionStorageError - Session storage specific
    │   ├── VectorStorageError - Vector storage specific
    │   └── SessionNotFoundError - Session lookup failure
    ├── ContextError - Context management errors
    │   └── ContextLengthError - Context exceeds model limits
    ├── EmbeddingError - Embedding generation errors
    └── SandboxError - Sandbox execution errors (introduced in v0.26.0)
        ├── SandboxInitializationError - Failed to create/start sandbox
        ├── SandboxExecutionError - Command/code execution failed
        ├── SandboxTimeoutError - Operation exceeded time limit
        ├── SandboxAccessDenied - Security policy violation
        ├── SandboxResourceError - Resource limits exceeded
        ├── SandboxConnectionError - Failed to connect (VM/remote Docker)
        └── SandboxCleanupError - Failed to cleanup resources
"""

import math
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from .context.budgeting import ContextWindowEvidence

# =============================================================================
# BASE EXCEPTION
# =============================================================================


class LLMCoreError(Exception):
    """Base class for all LLMCore specific errors."""

    def __init__(self, message: str = "An unspecified error occurred in LLMCore."):
        super().__init__(message)


class RequestScheduleError(LLMCoreError):
    """Admission or release failed in the caller's request schedule."""

    retryable = False

    def __init__(self, message: str = "Request scheduling failed.", *, during_release: bool = False):
        super().__init__(message)
        self.during_release = during_release


# =============================================================================
# CONFIGURATION EXCEPTIONS
# =============================================================================


class ConfigError(LLMCoreError):
    """Configuration loading or validation failure with optional schema paths.

    ``fields`` contains canonical configuration key paths suitable for display.
    It carries no setting values or user-provided identifiers.
    """

    def __init__(self, message: str = "Configuration error.", *, fields: tuple[str, ...] = ()):
        super().__init__(message)
        self.fields = fields


class InitializationError(ConfigError):
    """A component failed to start. Hosts can report the stage and field names."""

    def __init__(self, stage: str, cause: Exception):
        super().__init__(
            f"Initialization failed: {cause}", fields=cause.fields if isinstance(cause, ConfigError) else (),
        )
        self.stage = stage


class ProviderDependencyError(ConfigError, ImportError):
    """An adapter requires a missing library. Also catchable by either legacy base."""

    def __init__(self, package: str, extra: str, *, instance: str | None = None):
        self.package = package
        self.extra = extra
        self.instance = instance
        subject = f"Provider '{instance}'" if instance is not None else "The provider"
        super().__init__(f"{subject} requires the '{package}' package. Install the llmcore '{extra}' extra.")


# =============================================================================
# PROVIDER EXCEPTIONS
# =============================================================================


class ProviderError(LLMCoreError):
    """Raised for errors originating from an LLM provider.

    The constructor keeps the original ``ProviderError(provider, message)``
    call style while adding structured metadata used by orchestration and
    retry logic.  Providers can opt in incrementally by passing keyword
    metadata; callers still get best-effort inference from common SDK
    exception attributes and provider error strings.
    """

    _RETRYABLE_STATUSES: ClassVar[set[int]] = {408, 409, 425, 429, 500, 502, 503, 504}
    _NON_RETRYABLE_STATUSES: ClassVar[set[int]] = {400, 401, 403, 404, 422}

    def __init__(
        self,
        provider_name: str = "Unknown",
        message: str = "Provider error.",
        *,
        model_name: str | None = None,
        status_code: int | None = None,
        retryable: bool | None = None,
        retry_after_seconds: float | None = None,
        rate_limit_scope: str | None = None,
        original_exception: Exception | None = None,
        headers: Any | None = None,
    ):
        self.provider_name = provider_name
        self.provider = provider_name
        self.model_name = model_name
        self.model = model_name
        self.message = message
        self.original_exception = original_exception

        self.status_code = status_code
        if self.status_code is None:
            self.status_code = self._extract_status_code(original_exception, message)

        self.headers = self._extract_headers(headers, original_exception)
        self.retry_after_seconds = retry_after_seconds
        if self.retry_after_seconds is None:
            self.retry_after_seconds = self._parse_retry_after(self.headers)

        self.retryable = self._infer_retryable(message, retryable)
        self.rate_limit_scope = rate_limit_scope if rate_limit_scope in ("route", "account") else None

        details: list[str] = []
        if self.model_name:
            details.append(f"model='{self.model_name}'")
        if self.status_code is not None:
            details.append(f"HTTP {self.status_code}")
        if self.retryable:
            if self.retry_after_seconds is not None:
                details.append(f"retryable after {self.retry_after_seconds:g}s")
            else:
                details.append("retryable")
        detail = f" ({', '.join(details)})" if details else ""

        super().__init__(f"Error with provider '{provider_name}': {message}{detail}")

    @classmethod
    def _extract_headers(cls, headers: Any | None, exc: Exception | None) -> Any | None:
        if headers is not None:
            return headers
        if exc is None:
            return None
        response = getattr(exc, "response", None)
        for candidate in (getattr(exc, "headers", None), getattr(response, "headers", None)):
            if candidate is not None:
                return candidate
        return None

    @classmethod
    def _extract_status_code(cls, exc: Exception | None, message: str) -> int | None:
        for candidate in (
            getattr(exc, "status_code", None),
            getattr(getattr(exc, "response", None), "status_code", None),
        ):
            if candidate is None:
                continue
            try:
                return int(candidate)
            except (TypeError, ValueError):
                continue

        match = re.search(r"(?:HTTP|Status|status|API Error)\s*[:(]?\s*(\d{3})", message)
        if match:
            return int(match.group(1))
        match = re.search(r"\((\d{3})\)", message)
        if match:
            return int(match.group(1))
        return None

    @classmethod
    def _get_header(cls, headers: Any | None, name: str) -> str | None:
        if headers is None:
            return None

        getter = getattr(headers, "get", None)
        if callable(getter):
            for key in (name, name.lower(), name.upper()):
                value = getter(key)
                if value is not None:
                    return str(value)

        if isinstance(headers, dict):
            target = name.lower()
            for key, value in headers.items():
                if str(key).lower() == target:
                    return str(value)
        return None

    @classmethod
    def _parse_retry_after(cls, headers: Any | None) -> float | None:
        value = cls._get_header(headers, "Retry-After")
        if value is None:
            return None

        value = value.strip()
        try:
            seconds = float(value)
            return max(0.0, seconds) if math.isfinite(seconds) else None
        except ValueError:
            pass

        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None

    def _infer_retryable(self, message: str, explicit: bool | None) -> bool:
        if explicit is not None:
            return explicit
        if self.status_code in self._RETRYABLE_STATUSES:
            return True
        if self.status_code in self._NON_RETRYABLE_STATUSES:
            return False

        lowered = message.lower()
        non_retryable_markers = (
            "authentication",
            "invalid api key",
            "missing api key",
            "permission denied",
            "unsupported context",
            "no valid messages",
            "model not found",
            "not found",
            "does not exist",
            "invalid model",
            "context length",
            "token limit",
        )
        if any(marker in lowered for marker in non_retryable_markers):
            return False

        retryable_markers = (
            "rate limit",
            "rate limited",
            "timeout",
            "connection error",
            "temporarily unavailable",
            "overloaded",
            "server error",
            "service unavailable",
        )
        return any(marker in lowered for marker in retryable_markers)

    def to_dict(self) -> dict[str, Any]:
        """Return structured metadata for logs, telemetry, and API surfaces."""
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "message": self.message,
            "status_code": self.status_code,
            "retryable": self.retryable,
            "retry_after_seconds": self.retry_after_seconds,
            **({"rate_limit_scope": self.rate_limit_scope} if self.rate_limit_scope else {}),
            "original_exception_type": (
                type(self.original_exception).__name__ if self.original_exception else None
            ),
        }


class ProviderRequestNotSent(ProviderError):
    """One native adapter invocation failed before sending its model request."""


class StreamCompletionUnconfirmed(LLMCoreError):
    """A streamed chat ended without proof of one complete text response."""


class SearchProviderError(LLMCoreError):
    """Raised for errors originating from a web/data **search** provider.

    This is the search-side analogue of :class:`ProviderError`.  It is used by
    :mod:`llmcore.search` providers (e.g. Bright Data) for transport faults,
    authentication failures, or unexpected API responses.

    Attributes:
        provider_name: Name of the search provider instance that raised the error.
        status_code: HTTP status code associated with the failure, if any.
    """

    def __init__(
        self,
        provider_name: str = "Unknown",
        message: str = "Search provider error.",
        status_code: int | None = None,
    ):
        self.provider_name = provider_name
        self.status_code = status_code
        detail = f" (HTTP {status_code})" if status_code is not None else ""
        super().__init__(f"Error with search provider '{provider_name}': {message}{detail}")


# =============================================================================
# AGENT EXCEPTIONS
# =============================================================================


class ToolExecutionError(LLMCoreError):
    """Raised by an agent tool that could not do what it was asked.

    ``ToolManager.execute_tool`` catches it and returns a ``ToolResult`` with
    ``is_error=True`` and ``error_type`` set to :attr:`kind`, so the agent loop
    sees a failure and not text that only reads like one.

    Attributes:
        tool_name: Name of the tool that failed, when known.
        kind: ``"invalid_arguments"`` when the input could not be used,
            ``"execution_failed"`` when the work itself failed.
    """

    def __init__(
        self,
        message: str = "Tool execution failed.",
        *,
        tool_name: str | None = None,
        kind: str = "execution_failed",
    ):
        self.tool_name = tool_name
        self.kind = kind
        super().__init__(message)


class AgentModeNotAvailableError(LLMCoreError, NotImplementedError):
    """Raised when an agent mode that this release does not implement is requested.

    It is also a ``NotImplementedError``, which is what earlier releases raised
    from ``EnhancedAgentManager.run``.

    Attributes:
        mode: The requested mode's value, for example ``"multi"``.
        available: The modes that can be run.
    """

    def __init__(self, mode: str, available: list[str] | None = None):
        self.mode = mode
        self.available = list(available or [])
        choices = f" Use one of: {', '.join(self.available)}." if self.available else ""
        super().__init__(f"Agent mode '{mode}' is not implemented in this release.{choices}")


# =============================================================================
# MEDIA SUBSYSTEM EXCEPTIONS
# =============================================================================


class MediaError(LLMCoreError):
    """Base class for errors raised by the media subsystem.

    The media-side analogue of :class:`ProviderError`.  Used by
    :mod:`llmcore.media` for transport faults, unsupported operations, and
    job-lifecycle failures.

    Attributes:
        provider_name: Media provider instance involved, when known.
        capability: The media capability being attempted, when known.
    """

    def __init__(
        self,
        message: str = "Media error.",
        *,
        provider_name: str | None = None,
        capability: str | None = None,
    ):
        self.provider_name = provider_name
        self.capability = capability
        bits = []
        if provider_name:
            bits.append(f"provider='{provider_name}'")
        if capability:
            bits.append(f"capability='{capability}'")
        detail = f" ({', '.join(bits)})" if bits else ""
        super().__init__(f"{message}{detail}")


class MediaCapabilityError(MediaError):
    """Raised when no configured provider can satisfy a media capability.

    Carries the providers that *could* satisfy it if enabled, so the message can
    tell the caller what to configure rather than just what failed.

    Attributes:
        candidates: Providers known to support the capability but not currently
            usable (unconfigured, missing dependency, or excluded by a filter).
    """

    def __init__(
        self,
        message: str = "No provider satisfies this media capability.",
        *,
        capability: str | None = None,
        candidates: list[str] | None = None,
    ):
        self.candidates = candidates or []
        if self.candidates:
            message = f"{message} Providers that could satisfy it: {', '.join(self.candidates)}."
        super().__init__(message, capability=capability)


class MediaJobError(MediaError):
    """Raised when a long-running media job fails or is unrecoverable.

    Attributes:
        job_id: The llmcore-local job id.
        status: Terminal status the job reached.
    """

    def __init__(
        self,
        message: str = "Media job failed.",
        *,
        job_id: str | None = None,
        status: str | None = None,
        provider_name: str | None = None,
        capability: str | None = None,
    ):
        self.job_id = job_id
        self.status = status
        bits = []
        if job_id:
            bits.append(f"job={job_id}")
        if status:
            bits.append(f"status={status}")
        prefix = f"[{', '.join(bits)}] " if bits else ""
        super().__init__(
            f"{prefix}{message}", provider_name=provider_name, capability=capability
        )


class MediaJobTimeoutError(MediaJobError):
    """Raised when a media job does not reach a terminal state in time.

    The job itself is *not* cancelled — the handle remains valid and can be
    waited on again, so an expensive video generation is never thrown away just
    because a client-side deadline elapsed.
    """

    def __init__(
        self,
        message: str = "Media job did not finish before the timeout.",
        *,
        job_id: str | None = None,
        status: str | None = None,
        timeout_seconds: float | None = None,
        provider_name: str | None = None,
    ):
        self.timeout_seconds = timeout_seconds
        if timeout_seconds is not None:
            message = f"{message} Waited {timeout_seconds:g}s; the job is still live."
        super().__init__(message, job_id=job_id, status=status, provider_name=provider_name)


# =============================================================================
# MODERATION EXCEPTIONS (plan SF-1 / DDS-06)
# =============================================================================


class RoutingError(LLMCoreError):
    """Base class for errors raised by the routing subsystem.

    Attributes:
        pool: The pool being routed through, when known.
        lane: The lane that was chosen, when known.
    """

    def __init__(
        self,
        message: str = "Routing error.",
        *,
        pool: str | None = None,
        lane: str | None = None,
    ):
        self.pool = pool
        self.lane = lane
        bits = []
        if lane:
            bits.append(f"lane='{lane}'")
        if pool:
            bits.append(f"pool='{pool}'")
        detail = f" ({', '.join(bits)})" if bits else ""
        super().__init__(f"{message}{detail}")


class NoTargetAvailableError(RoutingError):
    """Raised when every target in a pool was unusable or had been tried.

    Carries the per-candidate reasons, because "routing failed" is useless on
    its own: the actionable information is *why* each member was skipped --
    one in a 429 cooldown, one with a bad key, one whose context window was
    too small for the prompt.

    Attributes:
        candidates: ``(target spec, reason)`` for every member considered.
        last_error: The final provider error, when the pool was exhausted by
            failures rather than by cooldowns.
    """

    def __init__(
        self,
        message: str = "No routing target was available.",
        *,
        pool: str | None = None,
        lane: str | None = None,
        candidates: list[tuple[str, str]] | None = None,
        last_error: BaseException | None = None,
    ):
        self.candidates = candidates or []
        self.last_error = last_error
        if self.candidates:
            lines = "; ".join(f"{spec}: {reason}" for spec, reason in self.candidates)
            message = f"{message} Candidates considered -- {lines}."
        super().__init__(message, pool=pool, lane=lane)


class PromptBlockedError(RoutingError):
    """Raised when a transform refused to let a prompt be sent.

    Distinct from a provider's content refusal: this one never left the
    machine. The findings are carried hashed, never as the matched values --
    a privacy feature whose exception message contained the identifiers it
    found would be the leak it exists to prevent.

    Attributes:
        findings: ``(kind, where, hashed)`` for each detection.
        transform: Which transform refused.
    """

    def __init__(
        self,
        message: str = "The prompt was blocked before it was sent.",
        *,
        transform: str | None = None,
        findings: list[tuple[str, str, str]] | None = None,
    ):
        self.transform = transform
        self.findings = findings or []
        if transform:
            message = f"{message} Blocked by the '{transform}' transform."
        if self.findings:
            kinds = ", ".join(sorted({kind for kind, _, _ in self.findings}))
            message = f"{message} Detected: {kinds}."
        super().__init__(message)


class ModerationError(LLMCoreError):
    """Raised when a moderation gateway cannot produce a verdict.

    Covers transport faults, timeouts, authentication failures, and
    malformed responses from the moderation backend. When moderation is
    *enabled*, callers must treat this fail-safe: the policy converts it
    into a BLOCK decision rather than silently allowing the content.

    Attributes:
        provider_name: Name of the moderation gateway that raised the error.
    """

    def __init__(self, provider_name: str = "Unknown", message: str = "Moderation error."):
        self.provider_name = provider_name
        super().__init__(f"Error with moderation gateway '{provider_name}': {message}")


class ModerationBlockedError(LLMCoreError):
    """Raised when content was blocked by a moderation decision.

    Carries the :class:`llmcore.moderation.ModerationDecision` that caused
    the block so callers can render categories/reason. llmcore itself does
    not raise this on any hot path; it is the shared typed error consumers
    (e.g. wairu's ToolDispatcher) raise when a BLOCK decision stops a turn.

    Attributes:
        decision: The blocking decision (``allowed=False``), when available.
    """

    def __init__(self, message: str = "Content blocked by moderation.", decision: Any = None):
        self.decision = decision
        super().__init__(message)


# =============================================================================
# STORAGE EXCEPTIONS
# =============================================================================


class StorageError(LLMCoreError):
    """Base class for errors related to storage operations."""

    def __init__(self, message: str = "Storage error."):
        super().__init__(message)


class SessionStorageError(StorageError):
    """Raised for errors specific to session storage operations."""

    def __init__(self, message: str = "Session storage error."):
        super().__init__(message)


class SessionInputChanged(SessionStorageError):
    """The saved chat input changed before any model request was sent."""

    request_not_sent = True

    def __init__(self):
        super().__init__("The saved session no longer matches the expected input.")


class VectorStorageError(StorageError):
    """Raised for errors specific to vector storage operations."""

    def __init__(self, message: str = "Vector storage error."):
        super().__init__(message)


class SessionNotFoundError(StorageError):
    """
    Raised when a specified session ID is not found in storage.
    Inherits from StorageError as it's a storage-related lookup failure.
    """

    def __init__(self, session_id: str, message: str = "Session not found."):
        self.session_id = session_id
        super().__init__(f"{message} Session ID: '{session_id}'")


class StorageUnavailableError(StorageError):
    """
    Raised when storage backend is unavailable (e.g., circuit breaker is open).

    This indicates a transient failure condition where the backend may recover.
    Applications can catch this to implement fallback behavior.
    """

    def __init__(
        self,
        backend_name: str = "unknown",
        message: str = "Storage backend is unavailable.",
        retry_after_seconds: int | None = None,
    ):
        self.backend_name = backend_name
        self.retry_after_seconds = retry_after_seconds
        detail = f" Retry after {retry_after_seconds}s." if retry_after_seconds else ""
        super().__init__(f"{message} Backend: '{backend_name}'.{detail}")


class StorageHealthError(StorageError):
    """
    Raised when storage health check fails.

    Contains diagnostic information to help identify the issue.
    """

    def __init__(
        self,
        backend_name: str = "unknown",
        check_type: str = "connectivity",
        message: str = "Storage health check failed.",
        latency_ms: float | None = None,
    ):
        self.backend_name = backend_name
        self.check_type = check_type
        self.latency_ms = latency_ms

        detail = f" (check={check_type}"
        if latency_ms is not None:
            detail += f", latency={latency_ms:.0f}ms"
        detail += ")"

        super().__init__(f"{message} Backend: '{backend_name}'{detail}")


class SchemaError(StorageError):
    """
    Raised when schema management operations fail.

    This includes schema version mismatches, migration failures,
    and DDL execution errors.
    """

    def __init__(
        self,
        message: str = "Schema operation failed.",
        current_version: int | None = None,
        target_version: int | None = None,
    ):
        self.current_version = current_version
        self.target_version = target_version

        detail = ""
        if current_version is not None or target_version is not None:
            detail = f" (current=v{current_version}, target=v{target_version})"

        super().__init__(f"{message}{detail}")


# =============================================================================
# CONTEXT EXCEPTIONS
# =============================================================================


class ContextError(LLMCoreError):
    """Base class for errors related to context management."""

    def __init__(self, message: str = "Context management error."):
        super().__init__(message)


class ContextLengthError(ContextError):
    """Raised when the context length exceeds the model's maximum limit, even after truncation attempts."""

    context_window_evidence: "ContextWindowEvidence | None" = None

    def __init__(
        self,
        model_name: str = "Unknown",
        limit: int = 0,
        actual: int = 0,
        message: str = "Context length exceeded.",
    ):
        self.model_name = model_name
        self.limit = limit
        self.actual = actual
        super().__init__(
            f"{message} Model: '{model_name}', Limit: {limit} tokens, Actual: {actual} tokens."
        )


class RequiredContextOverflow(ContextLengthError):
    """A resolved route could not fit mandatory context during preparation."""

    def __init__(
        self, model_name: str, window: int, required_input: int, available_input: int, reserves: int,
        *, source: str = "history_handoff",
    ):
        self.required_input = required_input
        self.available_input = available_input
        self.source = source
        # The facade proves this at the preparation boundary.
        self.request_not_sent = False
        subjects = {"tool_feedback": "tool feedback", "request_guidance": "request guidance",
                    "inline_images": "inline images", "chat_request": "chat request"}
        message = f"Required {subjects.get(source, 'history handoff')} exceeds the prepared input budget."
        super().__init__(model_name, window, required_input + reserves, message)


class RequiredFeedbackOverflow(RequiredContextOverflow):
    """A resolved route could not fit the current tool exchange before dispatch."""

    def __init__(self, model_name: str, window: int, required_input: int, available_input: int, reserves: int):
        super().__init__(model_name, window, required_input, available_input, reserves, source="tool_feedback")


# =============================================================================
# EMBEDDING EXCEPTIONS
# =============================================================================


class EmbeddingError(LLMCoreError):
    """Raised for errors related to embedding generation."""

    def __init__(self, model_name: str = "Unknown", message: str = "Embedding generation error."):
        self.model_name = model_name
        super().__init__(f"Error with embedding model '{model_name}': {message}")


# =============================================================================
# SANDBOX EXCEPTIONS (introduced in v0.26.0)
# =============================================================================
# These exceptions are re-exported from llmcore.agents.sandbox.exceptions
# for convenience. The canonical definitions are in the sandbox module.


class SandboxError(LLMCoreError):
    """
    Base exception for all sandbox-related errors.

    All sandbox exceptions inherit from this class, enabling
    catch-all handling when specific error types don't matter.

    Attributes:
        message: Human-readable error description
        details: Optional dictionary with additional context
        sandbox_id: ID of the affected sandbox (if known)
    """

    def __init__(
        self,
        message: str = "Sandbox error.",
        details: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
    ):
        self.message = message
        self.details = details or {}
        self.sandbox_id = sandbox_id

        # Build formatted message
        formatted = message
        if sandbox_id:
            formatted = f"[Sandbox {sandbox_id[:8]}] {formatted}"
        if details:
            detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
            formatted = f"{formatted} ({detail_str})"

        super().__init__(formatted)

    def to_dict(self) -> dict[str, Any]:
        """Serialize exception to dictionary for logging/API responses."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
            "sandbox_id": self.sandbox_id,
        }


class SandboxInitializationError(SandboxError):
    """
    Raised when sandbox creation or initialization fails.

    This can occur due to:
    - Docker daemon not running
    - Image not found or pull failed
    - SSH connection failed
    - Resource allocation failed
    - Configuration errors
    """

    def __init__(
        self,
        message: str = "Failed to initialize sandbox.",
        details: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
        provider: str | None = None,
    ):
        self.provider = provider
        if provider and "provider" not in (details or {}):
            details = details or {}
            details["provider"] = provider
        super().__init__(message, details, sandbox_id)


class SandboxExecutionError(SandboxError):
    """
    Raised when command or code execution fails within the sandbox.

    This indicates the command ran but returned a non-zero exit code
    or produced an error output.
    """

    def __init__(
        self,
        message: str = "Execution failed in sandbox.",
        details: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
        exit_code: int | None = None,
        stderr: str | None = None,
    ):
        self.exit_code = exit_code
        self.stderr = stderr
        details = details or {}
        if exit_code is not None:
            details["exit_code"] = exit_code
        if stderr:
            details["stderr"] = stderr[:200]  # Truncate for readability
        super().__init__(message, details, sandbox_id)


class SandboxTimeoutError(SandboxError):
    """
    Raised when a sandbox operation exceeds its time limit.

    Timeouts are enforced to prevent runaway processes and
    ensure resource availability.
    """

    def __init__(
        self,
        message: str = "Sandbox operation timed out.",
        details: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
        timeout_seconds: int | None = None,
        operation: str | None = None,
    ):
        self.timeout_seconds = timeout_seconds
        self.operation = operation
        details = details or {}
        if timeout_seconds is not None:
            details["timeout_seconds"] = timeout_seconds
        if operation:
            details["operation"] = operation
        super().__init__(message, details, sandbox_id)


class SandboxAccessDenied(SandboxError):
    """
    Raised when an operation is denied due to security policy.

    This occurs when:
    - A tool is not in the allowed list for RESTRICTED access
    - An image/host is not whitelisted
    - A network operation is attempted with network disabled
    - A privileged operation is attempted without FULL access
    """

    def __init__(
        self,
        message: str = "Access denied by sandbox security policy.",
        details: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
        required_level: str | None = None,
        current_level: str | None = None,
        denied_operation: str | None = None,
    ):
        self.required_level = required_level
        self.current_level = current_level
        self.denied_operation = denied_operation
        details = details or {}
        if required_level:
            details["required_level"] = required_level
        if current_level:
            details["current_level"] = current_level
        if denied_operation:
            details["denied_operation"] = denied_operation
        super().__init__(message, details, sandbox_id)


class SandboxResourceError(SandboxError):
    """
    Raised when sandbox resource limits are exceeded.

    This includes:
    - Memory limit exceeded
    - CPU quota exceeded
    - Disk space exhausted
    - Too many concurrent sandboxes
    """

    def __init__(
        self,
        message: str = "Sandbox resource limit exceeded.",
        details: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
        resource_type: str | None = None,
        limit: str | None = None,
        actual: str | None = None,
    ):
        self.resource_type = resource_type
        self.limit = limit
        self.actual = actual
        details = details or {}
        if resource_type:
            details["resource_type"] = resource_type
        if limit:
            details["limit"] = limit
        if actual:
            details["actual"] = actual
        super().__init__(message, details, sandbox_id)


class SandboxConnectionError(SandboxError):
    """
    Raised when connection to sandbox backend fails.

    This can occur with:
    - Remote Docker daemons
    - SSH connections to VMs
    - Network issues
    """

    def __init__(
        self,
        message: str = "Failed to connect to sandbox backend.",
        details: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ):
        self.host = host
        self.port = port
        details = details or {}
        if host:
            details["host"] = host
        if port:
            details["port"] = port
        super().__init__(message, details, sandbox_id)


class SandboxCleanupError(SandboxError):
    """
    Raised when sandbox cleanup fails.

    This is typically non-fatal but indicates orphaned resources
    that may need manual cleanup.
    """

    def __init__(
        self,
        message: str = "Failed to cleanup sandbox resources.",
        details: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
        partial_cleanup: bool = False,
    ):
        self.partial_cleanup = partial_cleanup
        details = details or {}
        details["partial_cleanup"] = partial_cleanup
        super().__init__(message, details, sandbox_id)


# =============================================================================
# FUTURE EXCEPTIONS (placeholders)
# =============================================================================
# These can be uncommented and implemented as needed:
#
# class AuthenticationError(ProviderError):
#     """Raised for authentication failures with an LLM provider."""
#     def __init__(self, provider_name: str, message: str = "Authentication failed."):
#         super().__init__(provider_name, message)
#
# class RateLimitError(ProviderError):
#     """Raised when an LLM provider's rate limit is exceeded."""
#     def __init__(self, provider_name: str, message: str = "Rate limit exceeded."):
#         super().__init__(provider_name, message)
