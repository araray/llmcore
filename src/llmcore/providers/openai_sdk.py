"""Bind OpenAI SDK environment defaults to the configured provider route."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from functools import cache
from typing import Any

from ..exceptions import ConfigError, ProviderError
from .base import is_openai_api_endpoint

OPENAI_API_BASE_URL = "https://api.openai.com/v1"


def resolve_openai_sdk_url(configured: str | None) -> str | None:
    """Allow the SDK's ambient URL only for the official API origin."""
    if configured:
        return configured
    ambient = os.environ.get("OPENAI_BASE_URL")
    if not is_openai_api_endpoint(ambient):
        raise ConfigError(
            "Set the provider's explicit base_url to use an OPENAI_BASE_URL override."
        )
    return ambient or None


def _compatible_headers(configured: Mapping[str, Any] | None, api_key: str | None) -> dict:
    from openai import Omit

    provided = dict(configured or {})
    by_name = {name.lower(): value for name, value in provided.items()}
    if api_key:
        by_name.setdefault("authorization", f"Bearer {api_key}")
    # The SDK merges by spelling when it reads OPENAI_CUSTOM_HEADERS. Override
    # every spelling it adds before the SDK normalizes the request headers.
    overrides = {}
    for line in os.environ.get("OPENAI_CUSTOM_HEADERS", "").splitlines():
        name, colon, _ = line.partition(":")
        if colon:
            name = name.strip()
            overrides[name] = by_name.get(name.lower(), Omit())
    overrides.update(provided)
    return overrides


@cache
def route_bound_openai(client_class: Any) -> Any:
    """Scope SDK defaults again whenever with_options constructs a client copy."""
    from openai import AsyncOpenAI

    if not isinstance(client_class, type) or not issubclass(client_class, AsyncOpenAI):
        return client_class

    class RouteBoundOpenAI(client_class):
        def __init__(
            self,
            *,
            base_url: str | None = None,
            default_headers: Mapping[str, Any] | None = None,
            **options: Any,
        ) -> None:
            # SDK provider objects (Bedrock and Vertex) own routing and
            # authentication. Injecting a base_url conflicts with them.
            if options.get("provider") is not None:
                super().__init__(base_url=base_url, default_headers=default_headers, **options)
                self.webhook_secret = None
                return
            endpoint = base_url or resolve_openai_sdk_url(None)
            compatible = not is_openai_api_endpoint(str(endpoint) if endpoint else None)
            if compatible:
                default_headers = _compatible_headers(default_headers, options.get("api_key"))
                # Empty strings keep the SDK from borrowing another account's
                # organization and project while retaining explicit settings.
                for field in ("organization", "project"):
                    if options.get(field) is None:
                        options[field] = ""
            super().__init__(base_url=endpoint, default_headers=default_headers, **options)
            # The SDK also reads these secrets on every copy. Compatible
            # endpoints must never acquire OpenAI control-plane credentials.
            if compatible:
                self.admin_api_key = None
                self.webhook_secret = None

    return RouteBoundOpenAI


def openai_status_error(
    provider: str,
    message: str,
    status: int,
    *,
    model: str | None = None,
    headers: Any = None,
    exception: Exception | None = None,
    code: str | None = None,
) -> ProviderError:
    """Preserve the SDK's retry signals when llmcore owns the retry loop."""
    if headers is None:
        headers = getattr(getattr(exception, "response", None), "headers", None)
    directive = ProviderError._get_header(headers, "x-should-retry")
    delay = ProviderError._parse_retry_after(headers)
    milliseconds = ProviderError._get_header(headers, "retry-after-ms")
    if milliseconds:
        try:
            hint = float(milliseconds)
            if math.isfinite(hint) and hint >= 0:
                delay = hint / 1000
        except ValueError:
            pass
    retry = status in (408, 409, 429) or status >= 500
    if directive in ("true", "false"):
        retry = directive == "true"
    # Respect the SDK's two-minute ceiling. An exhausted account needs
    # intervention even if the service used the ordinary throttle status.
    if code == "insufficient_quota" or (delay is not None and delay > 120):
        retry = False
    return ProviderError(
        provider,
        message,
        model_name=model,
        status_code=status,
        headers=headers,
        retryable=retry,
        retry_after_seconds=delay,
        original_exception=exception,
    )
