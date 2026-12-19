"""Native OpenAI operations beyond the normalized chat and media interfaces."""

from __future__ import annotations

import gzip
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from copy import deepcopy
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, quote

import httpx

from ..exceptions import ConfigError, ProviderDependencyError, ProviderError
from .openai_sdk import openai_status_error

if TYPE_CHECKING:
    from .openai_provider import OpenAIProvider

_JSON = "application/json"
_FORM = "multipart/form-data"


@cache
def _document() -> dict:
    path = files("llmcore.providers").joinpath("openai_contract", "openapi.json.gz")
    return json.loads(gzip.decompress(path.read_bytes()))


@cache
def _sdk_index() -> dict:
    path = files("llmcore.providers").joinpath("openai_contract", "sdk.json")
    return json.loads(path.read_bytes())


@cache
def _operations() -> dict[str, tuple[str, str, dict]]:
    return {
        op["operationId"]: (method.upper(), path, op)
        for path, methods in _document()["paths"].items()
        for method, op in methods.items()
    }


def _resolve(obj: dict) -> dict:
    if "$ref" in obj:
        _, _, group, name = obj["$ref"].split("/")
        return _document()["components"][group][name]
    return obj


def _validate(schema: dict, value: Any, label: str) -> None:
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise ProviderDependencyError("jsonschema", "openai") from exc

    root = {"components": _document()["components"], **schema}
    error = next(Draft202012Validator(root).iter_errors(value), None)
    if error is not None:
        # The validator's default error includes the submitted value, which
        # can contain private prompts, webhook data and uploaded file bytes.
        raise ValueError(f"{label} violates {error.validator} at {error.json_path}")


def _operation(operation_id: str) -> tuple[str, str, dict]:
    try:
        return _operations()[operation_id]
    except KeyError:
        raise ValueError(f"Unknown OpenAI operation {operation_id!r}") from None


def _scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _query_items(name: str, value: Any) -> list[tuple[str, str]]:
    if isinstance(value, Mapping):
        return [(f"{name}[{key}]", _scalar(item)) for key, item in value.items()]
    if isinstance(value, (tuple, list)):
        return [(name, _scalar(item)) for item in value]
    return [(name, _scalar(value))]


def _parameters(path: str, op: dict, path_params, query, headers, validate):
    route, _, fixed_query = path.partition("?")
    supplied = {
        "path": dict(path_params or {}),
        "query": dict(query or {}),
        "header": {k.lower(): v for k, v in (headers or {}).items()},
    }
    params = parse_qsl(fixed_query)
    outgoing = dict(_sdk_index()["headers"].get(op["operationId"], {}))
    for ref in op.get("parameters", []):
        param = _resolve(ref)
        location, name = param["in"], param["name"]
        key = name.lower() if location == "header" else name
        if key not in supplied[location]:
            if param.get("required"):
                raise ValueError(f"Missing {location} parameter {name!r}")
            continue
        value = supplied[location].pop(key)
        if validate:
            _validate(param["schema"], value, name)
        if location == "path":
            if not isinstance(value, str) or not value or value in (".", ".."):
                raise ValueError(f"Invalid path segment {name!r}")
            route = route.replace("{" + name + "}", quote(value, safe=""))
        elif location == "header":
            outgoing[name] = (
                ",".join(map(_scalar, value))
                if isinstance(value, (list, tuple))
                else _scalar(value)
            )
        else:
            params.extend(_query_items(name, value))
    for location, unused in supplied.items():
        if unused:
            raise ValueError(f"Unknown {location} parameter {next(iter(unused))!r}")
    return route, params, outgoing


def _multipart(content: dict, body: Mapping, uploads, validate: bool) -> list:
    # Preserve field order and duplicate names. Using (None, ...) for text
    # also forces multipart on endpoints where every file is optional.
    parts = []
    for key, value in body.items():
        encoding = content.get("encoding", {}).get(key, {}).get("contentType")
        if encoding:
            data = json.dumps(value) if encoding == _JSON else _scalar(value)
            parts.append((key, (None, data, encoding)))
            continue
        for field, item in _query_items(key, value):
            suffix = "[]" if isinstance(value, list) and not field.endswith("[]") else ""
            parts.append((field + suffix, (None, item)))
    values = dict(body)
    if uploads:
        for key, upload in uploads.items() if isinstance(uploads, Mapping) else uploads:
            name = key.removesuffix("[]")
            if name in body:
                raise ValueError(f"Duplicate text and file field {name!r}")
            if key.endswith("[]"):
                values.setdefault(name, []).append("binary")
            else:
                values[name] = "binary"
            parts.append((key, upload))
    if not parts:
        raise ValueError("A multipart request needs at least one part")
    if validate:
        # Binary parts are strings with format=binary in OpenAPI. Validate
        # their presence and multiplicity without consuming file streams.
        _validate(content["schema"], values, "Multipart body")
    return parts


def _payload(op: dict, body, uploads, content_type: str | None, validate: bool) -> dict:
    request = op.get("requestBody", {})
    if body is None and uploads is None and content_type is None:
        if request.get("required"):
            raise ValueError("This operation requires a request body")
        return {}
    content = request.get("content", {})
    media = content_type or (_FORM if uploads is not None or _JSON not in content else _JSON)
    if media not in content or (uploads is not None and media != _FORM):
        raise ValueError("Unsupported OpenAI request content type")
    definition = content[media]
    if media == _FORM:
        fields = {} if body is None else body
        if not isinstance(fields, Mapping):
            raise ValueError("Multipart text fields must be a mapping")
        return {"files": _multipart(definition, fields, uploads, validate)}
    if validate:
        _validate(definition["schema"], body, "Request body")
    if media == _JSON:
        return {"json": body}
    return {"content": body, "headers": {"Content-Type": media}}


class OpenAIAPI:
    """OpenAPI 3.1 operations bound to a native provider's HTTP client.

    Operation IDs select fixed routes. Request and response values retain the
    OpenAI wire format. The SDK remains available separately as provider.sdk.
    """

    def __init__(self, provider: OpenAIProvider):
        self._provider = provider

    @property
    def operations(self) -> tuple[str, ...]:
        """List all supported operation IDs in specification order."""
        return tuple(_operations())

    def document(self) -> dict:
        """Return an independent copy of the complete specification, including webhooks."""
        return deepcopy(_document())

    def sdk_index(self) -> dict:
        """Return SDK resource methods, helpers and REST-only operations."""
        return deepcopy(_sdk_index())

    def describe(self, operation_id: str) -> dict:
        """Look up the method, path, SDK methods and full OpenAPI operation."""
        method, path, op = _operation(operation_id)
        return {
            "method": method,
            "path": path,
            "sdk_methods": tuple(_sdk_index()["methods"].get(operation_id, ())),
            "parameter_differences": deepcopy(
                _sdk_index()["parameter_differences"].get(operation_id, {})
            ),
            **deepcopy(op),
        }

    def validate_schema(self, name: str, payload: Any) -> None:
        """Check a decoded object, including stream events, by component schema name."""
        schema = _document()["components"]["schemas"].get(name)
        if schema is None:
            raise ValueError(f"Unknown OpenAI schema {name!r}")
        _validate(schema, payload, name)

    def validate_webhook(self, name: str, payload: Any) -> None:
        """Check a decoded payload after verifying its signature with sdk.webhooks."""
        webhook = _document()["webhooks"].get(name)
        if webhook is None:
            raise ValueError(f"Unknown webhook {name!r}")
        _validate(webhook["post"]["requestBody"]["content"][_JSON]["schema"], payload, name)

    def validate_response(self, operation_id: str, response: httpx.Response) -> None:
        """Check an HTTP status and its JSON response against the bundled contract."""
        _, _, op = _operation(operation_id)
        responses = op["responses"]
        entry = responses.get(str(response.status_code), responses.get("default"))
        if entry is None:
            raise ValueError(f"Unexpected HTTP status {response.status_code}")
        content = _resolve(entry).get("content", {})
        if not content and not response.content:
            return
        media = response.headers.get("content-type", "").partition(";")[0].strip().lower()
        definition = content.get(media, content.get("*/*"))
        if definition is None:
            raise ValueError(f"Unexpected response content type {media!r}")
        if media == _JSON:
            _validate(definition["schema"], response.json(), "Response body")

    @asynccontextmanager
    async def stream(
        self,
        operation_id: str,
        *,
        path: Mapping[str, str] | None = None,
        query: Mapping[str, Any] | None = None,
        headers: Mapping[str, Any] | None = None,
        body: Any = None,
        files: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        content_type: str | None = None,
        validate: bool = True,
        raise_for_status: bool = True,
    ) -> AsyncIterator[httpx.Response]:
        """Open a raw response stream. Close it even if iteration stops early."""
        provider = self._provider
        sdk = provider.sdk
        method, template, op = _operation(operation_id)
        route, params, outgoing = _parameters(template, op, path, query, headers, validate)
        options = _payload(op, body, files, content_type, validate)
        outgoing.update(options.pop("headers", {}))
        security = op.get("security", _document()["security"])
        if security == [{"AdminApiKeyAuth": []}]:
            if not sdk.admin_api_key:
                raise ConfigError("This OpenAI operation requires OPENAI_ADMIN_KEY")
            outgoing["Authorization"] = f"Bearer {sdk.admin_api_key}"
        elif security != [{"ApiKeyAuth": []}]:
            raise ConfigError("Unsupported OpenAI authentication scheme")
        client = provider._get_http()
        try:
            async with client.stream(
                method, route, params=params, headers=outgoing, follow_redirects=False, **options
            ) as response:
                if raise_for_status and not response.is_success:
                    status = response.status_code
                    await response.aread()
                    try:
                        code = response.json()["error"]["code"]
                    except (ValueError, KeyError, TypeError):
                        code = None
                    raise openai_status_error(
                        provider.get_name(),
                        f"OpenAI operation {operation_id} failed",
                        status,
                        headers=response.headers,
                        code=code,
                    )
                yield response
        except httpx.TransportError as exc:
            raise ProviderError(
                provider.get_name(),
                f"OpenAI operation {operation_id} failed",
                retryable=True,
                original_exception=exc,
            ) from exc

    async def request(self, operation_id: str, **options: Any) -> httpx.Response:
        """Buffer an operation. Accepts the same arguments as stream()."""
        async with self.stream(operation_id, **options) as response:
            await response.aread()
            return response
