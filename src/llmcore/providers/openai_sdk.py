"""Bind OpenAI SDK environment defaults to the configured provider route."""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import cache
from typing import Any

from ..exceptions import ConfigError
from .base import is_openai_api_endpoint

OPENAI_API_BASE_URL = "https://api.openai.com/v1"


def resolve_openai_sdk_url(configured: str | None) -> str | None:
    """Allow the SDK's ambient URL only for the official API origin."""
    if configured:
        return configured
    ambient = os.environ.get("OPENAI_BASE_URL")
    if not is_openai_api_endpoint(ambient):
        raise ConfigError("Set the provider's explicit base_url to use an OPENAI_BASE_URL override.")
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
            endpoint = base_url or OPENAI_API_BASE_URL
            if not is_openai_api_endpoint(str(endpoint)):
                default_headers = _compatible_headers(default_headers, options.get("api_key"))
                # Empty strings keep the SDK from borrowing another account's
                # organization and project while retaining explicit settings.
                for field in ("organization", "project"):
                    if options.get(field) is None:
                        options[field] = ""
            super().__init__(base_url=endpoint, default_headers=default_headers, **options)

    return RouteBoundOpenAI
