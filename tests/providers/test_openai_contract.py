"""Offline checks against the upstream contract and real async SDK."""

from __future__ import annotations

import inspect
import json
from operator import attrgetter
from types import SimpleNamespace

import httpx
import httpx2
import openai
import pytest
import respx

from llmcore import LLMCore
from llmcore.exceptions import ConfigError, ProviderError
from llmcore.models import Message, Role
from llmcore.providers import openai_responses
from llmcore.providers.openai_provider import OpenAIProvider

BASE = "https://api.openai.com/v1"
CONTEXT = [Message(role=Role.USER, content="hi")]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for name in (
        "API_KEY",
        "ADMIN_KEY",
        "WEBHOOK_SECRET",
        "ORG_ID",
        "PROJECT_ID",
        "BASE_URL",
        "CUSTOM_HEADERS",
    ):
        monkeypatch.delenv("OPENAI_" + name, raising=False)


@pytest.fixture
async def provider(monkeypatch):
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "offline-admin")
    instance = OpenAIProvider({"api_key": "offline", "max_retries": 0})
    try:
        yield instance
    finally:
        await instance.close()


async def test_native_client_and_lifetime(provider, monkeypatch):
    facade = SimpleNamespace(get_provider=lambda name: provider)
    assert LLMCore.get_openai_provider(facade) is provider
    assert isinstance(provider.sdk, openai.AsyncOpenAI)
    assert provider.sdk.with_options(max_retries=1).max_retries == 1
    monkeypatch.setenv("OPENAI_WEBHOOK_SECRET", "offline")
    other = OpenAIProvider({"api_key": "offline", "base_url": "https://example.invalid/v1"})
    try:
        facade.get_provider = lambda _: other
        with pytest.raises(ConfigError):
            LLMCore.get_openai_provider(facade)
        with pytest.raises(ConfigError):
            _ = other.openapi
        for sdk in [other.sdk, other.sdk.with_options(timeout=1)]:
            assert sdk.admin_api_key is None and sdk.webhook_secret is None
    finally:
        await other.close()
    api = provider.openapi
    sdk = provider.sdk
    await provider.close()
    assert sdk.is_closed()
    with pytest.raises(ProviderError):
        await api.request("listModels")


@respx.mock
async def test_official_regional_routes_match_the_sdk(provider, monkeypatch):
    from typing import get_args

    from llmcore.providers.base import is_openai_api_endpoint

    monkeypatch.setenv("OPENAI_WEBHOOK_SECRET", "offline")
    for region in get_args(openai.DataResidency):
        client = provider.sdk.with_options(data_residency=region)
        assert is_openai_api_endpoint(str(client.base_url))
        assert client.admin_api_key and client.webhook_secret
    for url in (
        "https://other.api.openai.com/v1",
        "http://eu.api.openai.com/v1",
        "https://eu.api.openai.com.example/v1",
        "https://eu.api.openai.com:8443/v1",
    ):
        assert not is_openai_api_endpoint(url)
    endpoint = "https://eu.api.openai.com/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    regional = OpenAIProvider({})
    try:
        assert regional.sdk.base_url.host == "eu.api.openai.com"
        route = respx.get(endpoint + "/models").mock(return_value=httpx.Response(200))
        await regional.openapi.request("listModels")
        assert route.call_count == 1
    finally:
        await regional.close()


async def test_sdk_provider_switches_own_their_endpoint_and_credentials(provider, monkeypatch):
    from openai.providers import bedrock, vertex

    monkeypatch.setenv("OPENAI_WEBHOOK_SECRET", "offline")
    for route, host in [
        (bedrock(region="us-east-1", api_key="offline"), "bedrock-mantle.us-east-1.api.aws"),
        (
            vertex(base_url="https://example.invalid", token_provider=lambda: "offline"),
            "example.invalid",
        ),
    ]:
        client = provider.sdk.with_options(provider=route)
        assert client.base_url.host == host
        assert client.admin_api_key is None and client.webhook_secret is None
        assert client.with_options(timeout=2).base_url.host == host
    assert provider.sdk.base_url.host == "api.openai.com"
    assert provider.sdk.admin_api_key


async def test_native_sdk_structured_parsing_and_pagination(provider, monkeypatch):
    from pydantic import BaseModel

    class Parsed(BaseModel):
        answer: int

    def handle(request):
        if request.url.path == "/v1/responses":
            assert json.loads(request.content)["text"]["format"]["type"] == "json_schema"
            return httpx2.Response(
                200,
                headers={"x-request-id": "example"},
                json={
                    "id": "response",
                    "status": "completed",
                    "object": "response",
                    "output": [
                        {
                            "id": "message",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {"type": "output_text", "text": '{"answer":42}', "annotations": []}
                            ],
                        }
                    ],
                },
            )
        assert request.url.path == "/v1/files"
        first = "after" not in request.url.params
        if not first:
            assert request.url.params["after"] == "first"
        identifier = "first" if first else "second"
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": identifier, "object": "file"}],
                "has_more": first,
                "first_id": identifier,
                "last_id": identifier,
            },
        )

    monkeypatch.setattr(
        provider.sdk._client, "_transport_for_url", lambda url: httpx2.MockTransport(handle)
    )
    response = await provider.sdk.responses.parse(model="gpt-4o", input="hi", text_format=Parsed)
    assert response.output_parsed == Parsed(answer=42)
    assert response._request_id == "example"
    assert [item.id async for item in provider.sdk.files.list(limit=1)] == ["first", "second"]


async def test_every_method_and_helper_is_available(provider):
    api = provider.openapi
    index = api.sdk_index()
    assert set(index["methods"]).isdisjoint(index["spec_only"])
    assert set(index["methods"]) | set(index["spec_only"]) == set(api.operations)
    assert len(api.operations) == 437
    for names in index["methods"].values():
        for name in names:
            assert callable(attrgetter(name)(provider.sdk)), name
            resource, _, method = name.rpartition(".")
            for wrapper in ("with_streaming_response", "with_raw_response"):
                assert callable(attrgetter(f"{resource}.{wrapper}.{method}")(provider.sdk)), name
    for name in index["helpers"]:
        assert callable(attrgetter(name)(provider.sdk)), name
    assert api.describe("createResponse")["sdk_methods"] == ("responses.create",)
    assert api.describe("GetOrganizationProfile")["sdk_methods"] == ()
    document = api.document()
    assert len(document["webhooks"]) == 34
    assert len(document["components"]["schemas"]) == 2675
    document["paths"].clear()
    assert api.describe("createChatCompletion")["method"] == "POST"


async def test_index_records_upstream_differences(provider):
    api = provider.openapi
    index = api.sdk_index()
    assert index["request_fields"] == 1631
    assert len(index["parameter_differences"]) == 9
    assert api.describe("createImageEdit")["parameter_differences"]["spec_only"] == [
        "encrypted_edit_state",
        "images",
        "previous_request_id",
        "store",
    ]
    assert api.describe("listAgentSessions")["parameter_differences"]["sdk_only"] == ["fleet_id"]
    assert api.describe("beta_createResponse")["parameter_differences"] == {}
    examples = index["examples"]
    assert examples["valid"] == 441
    assert len(examples["malformed_json"]) == 4
    assert len(examples["schema_mismatch"]) == 15
    with pytest.raises(ValueError, match="Unknown OpenAI schema"):
        api.validate_schema("unknown", {})


async def test_all_webhooks_verify_decode_and_validate(provider):
    import base64
    import hmac
    import secrets
    import time

    api = provider.openapi
    document = api.document()
    secret = secrets.token_urlsafe()
    for name, hook in document["webhooks"].items():
        ref = hook["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
        component = ref.split("/")[-1]
        example = document["components"]["schemas"][component]["x-oaiMeta"]["example"]
        body = (example if isinstance(example, str) else json.dumps(example)).encode()
        timestamp = str(int(time.time()))
        signature = hmac.digest(secret.encode(), f"example.{timestamp}.".encode() + body, "sha256")
        headers = {
            "webhook-id": "example",
            "webhook-timestamp": timestamp,
            "webhook-signature": "v1," + base64.b64encode(signature).decode(),
        }
        event = provider.sdk.webhooks.unwrap(body, headers, secret=secret)
        decoded = json.loads(body)
        assert event.type == decoded["type"], name
        api.validate_webhook(name, decoded)
        api.validate_schema(component, decoded)
        with pytest.raises(openai.InvalidWebhookSignatureError):
            provider.sdk.webhooks.unwrap(body + b" ", headers, secret=secret)


def _sample(doc, schema):
    """Minimal synthetic values for the forms used by the bundled request schemas."""
    if "$ref" in schema:
        schema = doc["components"]["schemas"][schema["$ref"].split("/")[-1]]
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    choices = schema.get("oneOf") or schema.get("anyOf")
    if choices:
        first = choices[0]
        if set(first) != {"required"}:
            return _sample(doc, first)
        schema = {**schema, **first}
    kind = schema.get("type", "object" if "properties" in schema else "string")
    if isinstance(kind, list):
        kind = kind[0]
    if kind == "array":
        return [_sample(doc, schema["items"]) for _ in range(max(1, schema.get("minItems", 0)))]
    if kind == "object" or "allOf" in schema:
        if schema.get("minProperties"):
            return {"metadata": {"key": "item"}}
        # Some response schemas declare a property in one branch of allOf
        # and make it required in another.
        properties = {}
        required = []
        for branch in (schema, *schema.get("allOf", [])):
            if "$ref" in branch:
                branch = doc["components"]["schemas"][branch["$ref"].split("/")[-1]]
            properties.update(branch.get("properties", {}))
            required.extend(branch.get("required", []))
            required.extend(branch.get("else", {}).get("required", []))
        return {key: _sample(doc, properties.get(key, {})) for key in required}
    if kind == "boolean":
        return False
    if kind in ("number", "integer"):
        return max(1, schema.get("minimum", 0))
    if kind == "null":
        return None
    for prefix, example in [
        ("^live_", "live_item"),
        ("^alertrule_", "alertrule_" + "0" * 32),
        ("^https://", "https://example.invalid"),
        ("^arn:aws:", "arn:aws:iam::" + "0" * 12 + ":role/item"),
    ]:
        if schema.get("pattern", "").startswith(prefix):
            return example
    return "item".ljust(schema.get("minLength", 0), "x")[: schema.get("maxLength")]


@respx.mock
async def test_every_openapi_route_and_content_type(provider):
    """Validate and dispatch synthetic requests for every operation and encoding."""
    api = provider.openapi
    doc = api.document()
    defaults = api.sdk_index()["headers"]
    route = respx.route().mock(return_value=httpx.Response(200, content=b"ok"))
    for path, methods in doc["paths"].items():
        for verb, op in methods.items():
            args = {"path": {}, "query": {}, "header": {}}
            for param in op.get("parameters", ()):
                if "$ref" in param:
                    param = doc["components"]["parameters"][param["$ref"].split("/")[-1]]
                args[param["in"]][param["name"]] = _sample(doc, param["schema"])
            path_args = args["path"]
            contents = op.get("requestBody", {}).get("content", {})
            for media in contents or [None]:
                body = _sample(doc, contents[media]["schema"]) if media else None
                uploads = []
                if media == "multipart/form-data":
                    if op["operationId"] == "CreateContainerFile":
                        body["file"] = "item"
                    for field in (
                        "file",
                        "files",
                        "image",
                        "audio_sample",
                        "recording",
                        "video",
                        "data",
                    ):
                        if field in body:
                            suffix = "[]" if isinstance(body.pop(field), list) else ""
                            uploads.append((field + suffix, ("sample.bin", b"sample")))
                result = await api.request(
                    op["operationId"],
                    path=path_args,
                    query=args["query"],
                    headers=args["header"],
                    content_type=media,
                    body=body,
                    files=uploads or None,
                )
                sent = route.calls.last.request
                assert sent.method == verb.upper()
                expected = path.format(**path_args)
                assert sent.url.path == "/v1" + expected.partition("?")[0]
                assert sent.url.params.get("beta") == ("true" if "?beta=true" in path else None)
                admin = op.get("security") == [{"AdminApiKeyAuth": []}]
                assert sent.headers["authorization"] == (
                    "Bearer offline-admin" if admin else "Bearer offline"
                )
                for key, value in defaults.get(op["operationId"], {}).items():
                    assert sent.headers[key] == value
                if media:
                    assert sent.headers["content-type"].split(";")[0] == media
                assert result.content == b"ok" and result.is_closed
    assert route.call_count == 447


@respx.mock
async def test_contract_validation_and_authentication(provider, monkeypatch):
    api = provider.openapi
    monkeypatch.delenv("OPENAI_ADMIN_KEY")
    regular = OpenAIProvider({"api_key": "offline"})
    try:
        with pytest.raises(ConfigError, match="ADMIN"):
            await regular.openapi.request("GetOrganizationProfile")
    finally:
        await regular.close()
    for operation, params in (
        ("unknown", {}),
        ("listModels", {"query": {"unknown": True}}),
        ("listModels", {"headers": {"Authorization": "other"}}),
        ("retrieveModel", {}),
        ("retrieveModel", {"path": {"model": ".."}}),
        ("createImageEdit", {"body": {"prompt": "test"}}),
        ("createResponse", {"body": {"max_output_tokens": -1}}),
        ("createFile", {"body": {"purpose": "batch"}}),
        ("createImageEdit", {"content_type": "application/xml"}),
    ):
        with pytest.raises(ValueError):
            await api.request(operation, **params)
    assert not respx.calls
    models = httpx.Response(200, json={"object": "list", "data": []})
    api.validate_response("listModels", models)
    with pytest.raises(ValueError):
        api.validate_response("listModels", httpx.Response(200, json={"data": 1}))
    api.validate_webhook(
        "response_completed",
        {"id": "event", "type": "response.completed", "created_at": 1, "data": {"id": "response"}},
    )
    with pytest.raises(ValueError):
        api.validate_webhook("response_completed", {})
    with pytest.raises(ValueError):
        api.validate_webhook("unknown", {})


@respx.mock
async def test_contract_requests_and_streaming(provider):
    api = provider.openapi
    route = respx.route().mock(return_value=httpx.Response(200, content=b"data: {}\n\n"))
    async with api.stream(
        "beta_createResponse",
        headers={"OpenAI-Beta": ["responses_multi_agent=v1"]},
        body={"input": "hi", "model": "gpt-4o", "stream": True},
    ) as response:
        assert response.request.headers["openai-beta"] == "responses_multi_agent=v1"
        assert await anext(response.aiter_lines()) == "data: {}"
    assert response.is_closed
    await api.request("retrieveModel", path={"model": "with/slash ?#%"})
    assert route.calls.last.request.url.raw_path.endswith(b"/with%2Fslash%20%3F%23%25")
    await api.request("listAgentSessions", query={"metadata": {"kind": "red"}})
    assert route.calls.last.request.url.params["metadata[kind]"] == "red"
    await api.request(
        "createFile", body={"purpose": "batch"}, files={"file": ("file.jsonl", b"{}")}
    )
    assert b'filename="file.jsonl"' in route.calls.last.request.content
    await api.request(
        "create-realtime-call",
        content_type="multipart/form-data",
        body={"sdp": "v=0", "session": {"type": "realtime"}},
    )
    assert b"Content-Type: application/sdp" in route.calls.last.request.content
    assert b"Content-Type: application/json" in route.calls.last.request.content


@respx.mock
async def test_error_metadata_and_opt_in_raw_errors(provider):
    route = respx.get(BASE + "/models").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "2"})
    )
    with pytest.raises(ProviderError) as error:
        await provider.openapi.request("listModels")
    assert error.value.status_code == 429 and error.value.retryable
    assert error.value.retry_after_seconds == 2
    assert (await provider.openapi.request("listModels", raise_for_status=False)).status_code == 429
    assert route.call_count == 2


def fields(document, schema):
    if "$ref" in schema:
        return fields(document, document["components"]["schemas"][schema["$ref"].split("/")[-1]])
    return set(schema.get("properties", {})).union(
        *(fields(document, s) for s in schema.get("allOf", []))
    )


async def test_chat_parameters_match_both_sources(provider):
    spec = provider.openapi.document()
    for name, method, owned in [
        ("createResponse", provider.sdk.responses.create, {"input"}),
        ("createChatCompletion", provider.sdk.chat.completions.create, {"messages"}),
    ]:
        schema = provider.openapi.describe(name)["requestBody"]["content"]["application/json"][
            "schema"
        ]
        params = fields(spec, schema)
        assert params <= set(inspect.signature(method).parameters)
        if name == "createResponse":
            assert params == openai_responses.SDK_RESPONSES_KWARGS
        assert (
            params - owned - {"tools", "tool_choice", "model", "stream"}
            <= provider.get_supported_parameters().keys()
        )


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
async def test_native_options_on_both_transports(provider, transport, monkeypatch):
    calls = []

    def handle(request):
        calls.append((request.url.path, json.loads(request.content)))
        cls = httpx2.Response if transport == "sdk" else httpx.Response
        if request.url.path.endswith("/responses"):
            return cls(200, json={"status": "completed", "model": "gpt-4o", "output": []})
        return cls(200, json={"choices": [{"message": {"content": "ok"}, "index": 0}]})

    provider._transport = transport
    if transport == "sdk":
        monkeypatch.setattr(
            provider.sdk._client, "_transport_for_url", lambda url: httpx2.MockTransport(handle)
        )
    else:
        monkeypatch.setattr(
            provider._get_http(), "_transport_for_url", lambda url: httpx.MockTransport(handle)
        )
    options = {
        "prompt_cache_options": {"ttl": "30m"},
        "moderation": {"model": "auto"},
        "safety_identifier": "test",
    }
    await provider.chat_completion(CONTEXT, "gpt-4o", **options)
    assert calls[-1][0] == "/v1/chat/completions"
    assert all(calls[-1][1][key] == value for key, value in options.items())
    options.update(
        context_management=[{"type": "compaction", "compact_threshold": 10000}],
        top_logprobs=2,
        conversation="conversation",
    )
    await provider.chat_completion(CONTEXT, "gpt-4o", **options)
    assert calls[-1][0] == "/v1/responses"
    assert all(calls[-1][1][key] == value for key, value in options.items())
    for bad in (
        {"conversation": "c", "previous_response_id": "r"},
        {"background": True},
        {"responses": True, "logprobs": True},
        {"stream_options": {}},
        {"responses": False, "context_management": []},
    ):
        with pytest.raises(ValueError):
            await provider.chat_completion(CONTEXT, "gpt-4o", **bad)
    assert len(calls) == 2


def _required_arguments(name, method):
    """Supply placeholders to exercise SDK serialization, including overloaded methods."""
    args = {
        key: "item"
        for key, param in inspect.signature(method).parameters.items()
        if param.default is inspect.Parameter.empty
    }
    overload = {
        "admin.organization.external_keys.create": (
            "external_id",
            "kms_arn",
            "name",
            "role_arn",
            "type",
        ),
        "beta.agents.automations.create": ("expression", "name", "target", "timezone", "type"),
        "beta.agents.environments.files.create": ("file_id", "path", "type"),
        "audio.voices.create": ("name", "prompt", "type"),
    }
    args.update(dict.fromkeys(overload.get(name, ()), "item"))
    for key in ("file", "recording", "image", "data", "video"):
        if key in args:
            args[key] = ("file.bin", b"contents")
    return args


def _successes(doc, spec):
    for status, reply in spec["responses"].items():
        if not status.startswith("2"):
            continue
        if "$ref" in reply:
            reply = doc["components"]["responses"][reply["$ref"].split("/")[-1]]
        for media, content in (reply.get("content") or {None: {}}).items():
            if media == "application/json":
                yield int(status), {"json": _sample(doc, content["schema"])}
            elif media:
                yield int(status), {"content": b"example", "headers": {"content-type": media}}
            else:
                yield int(status), {"content": b""}


async def test_every_success_response_schema(provider):
    api = provider.openapi
    doc = api.document()
    count = 0
    for operation in api.operations:
        for status, options in _successes(doc, api.describe(operation)):
            api.validate_response(operation, httpx.Response(status, **options))
            count += 1
    assert count == 467


def _common_result(operation, body):
    # The SDK makes a few fields mandatory or narrower than the upstream
    # response schema. Select values in the intersection for strict decoding.
    if operation in ("Compactconversation", "beta_Compactconversation"):
        body["output"] = []
    elif operation in ("CreateContainerFile", "RetrieveContainerFile"):
        body["object"] = "container.file"
    elif operation == "ListContainerFiles":
        body["data"][0]["object"] = "container.file"
    elif operation in ("createUpload", "completeUpload", "cancelUpload"):
        body["object"] = "upload"
    elif operation == "create-realtime-session":
        body["client_secret"] = {"expires_at": 1, "value": "example"}
    elif operation == "getChatCompletionMessages":
        body["data"][0].update(role="assistant", content_parts=[{"type": "text", "text": "item"}])
    elif operation == "runGrader":
        body["metadata"]["token_usage"] = None


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
async def test_every_sdk_operation_hits_its_declared_route_and_auth_scheme(provider, monkeypatch):
    """Stop at the HTTP boundary so no real upload, mutation or paid request can run."""
    import re

    sent = []

    def respond(request):
        sent.append(request)
        if len(sent) == 2:
            return httpx2.Response(400, json={"error": {"message": "mock transport"}})
        return httpx2.Response(status, **options)

    transport = httpx2.MockTransport(respond)
    monkeypatch.setattr(provider.sdk, "_strict_response_validation", True)
    doc = provider.openapi.document()
    monkeypatch.setattr(provider.sdk._client, "_transport_for_url", lambda url: transport)
    api = provider.openapi
    index = api.sdk_index()
    for operation, names in index["methods"].items():
        spec = api.describe(operation)
        expected = re.sub(r"{[^{}]+}", "item", spec["path"])
        admin = spec.get("security") == [{"AdminApiKeyAuth": []}]
        status, options = next(_successes(doc, spec))
        if "json" in options:
            _common_result(operation, options["json"])
        api.validate_response(operation, httpx.Response(status, **options))
        for name in names:
            method = attrgetter(name)(provider.sdk)
            sent.clear()
            await method(**_required_arguments(name, method))
            assert len(sent) == 1, name
            with pytest.raises(openai.BadRequestError):
                await method(**_required_arguments(name, method))
            assert len(sent) == 2, name
            request = sent[0]
            assert request.method == spec["method"], name
            defaults = index["header_overrides"].get(name, index["headers"].get(operation, {}))
            for key, value in defaults.items():
                assert request.headers[key] == value, name
            assert request.headers.get("accept") == defaults.get("Accept", "application/json"), name
            assert request.url.path == "/v1" + expected.partition("?")[0], name
            assert request.url.params.get("beta") == ("true" if "?" in expected else None), name
            assert request.headers["authorization"] == (
                "Bearer offline-admin" if admin else "Bearer offline"
            ), name


@respx.mock
async def test_json_image_edits_retain_native_state_and_request_id(provider):
    from llmcore.media.models import MediaRef

    route = respx.post(BASE + "/images/edits").mock(
        return_value=httpx.Response(
            200,
            headers={"x-request-id": "example"},
            json={
                "model": "gpt-image-2.6-flare",
                "created": 3,
                "usage": {"total_tokens": 10},
                "output_format": "webp",
                "data": [{"b64_json": "eA==", "encrypted_edit_state": "opaque"}],
            },
        )
    )
    images = [{"image_url": "https://example.invalid/image.png"}, {"file_id": "example"}]
    first = await provider.edit_image_media(
        "edit", images=images, store=True, mask={"file_id": "mask"}
    )
    assert json.loads(route.calls.last.request.content)["images"] == images
    assert first.raw["request_id"] == "example" and first.raw["encrypted_edit_states"] == ["opaque"]
    assert first.raw["usage"]["total_tokens"] == 10 and first.model == "gpt-image-2.6-flare"
    assert first.artifact.mime_type == "image/webp" and first.artifact.data == b"x"
    await provider.edit_image_media("continue", previous_request_id=first.raw["request_id"])
    assert json.loads(route.calls.last.request.content) == {
        "previous_request_id": "example",
        "n": 1,
        "prompt": "continue",
        "store": False,
    }
    await provider.edit_image_media(
        "refine", image=MediaRef.from_bytes(b"x"), encrypted_edit_state="opaque"
    )
    assert json.loads(route.calls.last.request.content)["images"] == [
        {"image_url": "data:image/png;base64,eA=="}
    ]
    with pytest.raises(ValueError):
        await provider.edit_image_media(
            "invalid", images=[{"file_id": "example", "image_url": "both"}]
        )
    assert route.call_count == 3


async def test_multipart_image_edit_preserves_all_references(provider, monkeypatch):
    from llmcore.media.models import MediaRef

    sent = []

    def handle(request):
        sent.append(request.content)
        return httpx2.Response(
            200,
            json={"created": 1, "data": [{"b64_json": "eA=="}]},
            headers={"x-request-id": "example"},
        )

    monkeypatch.setattr(
        provider.sdk._client, "_transport_for_url", lambda url: httpx2.MockTransport(handle)
    )
    result = await provider.generate_image_media(
        "combine",
        reference_images=[
            MediaRef.from_bytes(b"first"),
            MediaRef.from_bytes(b"second"),
        ],
    )
    assert sent[0].count(b'name="image[]"') == 2
    assert sent[0].index(b"first") < sent[0].index(b"second")
    assert result.raw["request_id"] == "example"


async def test_speech_sse_returns_audio_not_framing(provider, monkeypatch):
    def handle(request):
        assert json.loads(request.content)["stream_format"] == "sse"
        return httpx2.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=(
                b'event: speech.audio.delta\r\ndata: {"type":"speech.audio.delta",\r\ndata: "audio":"YWJj"}\r\n\r\n'
                b'data: {"type":"speech.audio.done","usage":{}}\n\n'
            ),
        )

    monkeypatch.setattr(
        provider.sdk._client, "_transport_for_url", lambda url: httpx2.MockTransport(handle)
    )
    chunks = [chunk async for chunk in provider.stream_speech_media("hi", stream_format="sse")]
    assert chunks == [b"abc"]
    result = await provider.generate_speech(
        "hi", model="gpt-4o-mini-tts", stream_format="sse", voice={"id": "test"}
    )
    assert result.audio_data == b"abc" and result.voice == "test"


async def test_embeddings_decode_explicit_base64_in_input_order(monkeypatch):
    import base64
    import struct

    from llmcore.embedding.openai import OpenAIEmbedding
    from llmcore.exceptions import EmbeddingError

    def handle(request):
        args = json.loads(request.content)
        assert args["encoding_format"] == "base64"
        items = [
            {
                "index": i,
                "object": "embedding",
                "embedding": base64.b64encode(struct.pack("<2f", i, 0.25)).decode(),
            }
            for i in reversed(range(len(args["input"])))
        ]
        return httpx2.Response(200, json={"data": items})

    embedding = OpenAIEmbedding(
        {"api_key": "offline", "encoding_format": "base64", "dimensions": 2}
    )
    await embedding.initialize()
    try:
        monkeypatch.setattr(
            embedding._client._client,
            "_transport_for_url",
            lambda url: httpx2.MockTransport(handle),
        )
        assert await embedding.generate_embedding("one") == [0.0, 0.25]
        assert await embedding.generate_embeddings(["one", "two"]) == [[0.0, 0.25], [1.0, 0.25]]
        with pytest.raises(EmbeddingError):
            embedding._vectors([SimpleNamespace(index=0, embedding="bad!")], 1)
    finally:
        await embedding.close()


async def test_moderation_scopes_ambient_settings(monkeypatch):
    from llmcore.moderation.openai_gateway import OpenAIModerationGateway

    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/v1")
    with pytest.raises(ConfigError):
        OpenAIModerationGateway()
    with pytest.raises(ConfigError):
        OpenAIModerationGateway({"base_url": "https://gateway.invalid/v1"})
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "offline-admin")
    gateway = OpenAIModerationGateway(
        {"base_url": "https://gateway.invalid/v1", "api_key": "explicit"}
    )
    try:
        assert gateway._client.admin_api_key is None
        assert gateway._client.api_key == "explicit"
    finally:
        await gateway.close()


@respx.mock
async def test_responses_stream_options_and_full_terminal_metadata(provider):
    provider._transport = "httpx"
    final = {
        "id": "example",
        "model": "gpt-6-luna",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "ok",
                        "annotations": [{"type": "url_citation"}],
                    },
                ],
            },
            {"type": "web_search_call", "status": "completed"},
        ],
    }
    route = respx.post(BASE + "/responses").mock(
        return_value=httpx.Response(
            200,
            text=(
                'data: {"type":"response.output_text.delta",\ndata: "delta":"ok"}\n\n'
                "data: " + json.dumps({"type": "response.completed", "response": final}) + "\n\n"
            ),
        )
    )
    stream = await provider.chat_completion(
        CONTEXT, stream=True, stream_options={"include_obfuscation": False}
    )
    chunks = [chunk async for chunk in stream]
    assert json.loads(route.calls.last.request.content)["stream_options"] == {
        "include_obfuscation": False
    }
    assert chunks[0]["choices"][0]["delta"]["content"] == "ok"
    assert chunks[-1]["native_response"] == final
    assert chunks[-1]["choices"][0]["delta"]["annotations"] == [{"type": "url_citation"}]


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
@pytest.mark.parametrize(
    ("status", "headers", "should_retry", "delay"),
    [
        (409, {}, True, None),
        (429, {"retry-after-ms": "1600", "retry-after": "3"}, True, 1.6),
        (429, {"retry-after-ms": "bad", "retry-after": "7"}, True, 7),
        (429, {"retry-after": "130"}, False, 130),
        (500, {"x-should-retry": "false"}, False, None),
        (400, {"x-should-retry": "true"}, True, None),
    ],
)
async def test_openai_retry_directives(
    provider, transport, status, headers, should_retry, delay, monkeypatch
):
    module = httpx2 if transport == "sdk" else httpx
    provider._transport = transport
    client = provider.sdk._client if transport == "sdk" else provider._get_http()

    def handle(request):
        return module.Response(status, headers=headers, json={"error": {"message": "mock"}})

    monkeypatch.setattr(client, "_transport_for_url", lambda url: module.MockTransport(handle))
    for model in ("gpt-4o", "gpt-6-luna"):
        with pytest.raises(ProviderError) as error:
            await provider.chat_completion(CONTEXT, model)
        assert error.value.status_code == status
        assert error.value.retryable is should_retry
        assert error.value.retry_after_seconds == delay


@respx.mock
async def test_facade_provider_and_media_share_lifetime(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    config = {
        "llmcore": {"default_provider": "openai"},
        "providers": {"openai": {"default_model": "gpt-4o"}},
        "storage": {
            "vector": {"type": ""},
            "session": {"type": "json", "path": str(tmp_path / "sessions")},
        },
    }
    async with await LLMCore.create(
        config_overrides=config, load_dotenv_file=False, startup_providers=["openai"]
    ) as llm:
        provider = llm.get_openai_provider()
        assert provider is llm.get_provider("openai")
        route = respx.post(BASE + "/images/edits").mock(
            return_value=httpx.Response(
                200,
                json={
                    "created": 1,
                    "model": "gpt-image-2.6-flare",
                    "data": [{"b64_json": "eA=="}],
                },
            )
        )
        result = await llm.media.images.edit(
            "continue", provider="openai", previous_request_id="example"
        )
        assert result.artifact.data == b"x"
        assert json.loads(route.calls.last.request.content)["previous_request_id"] == "example"
        sdk = provider.sdk
        direct = provider._get_http()
    assert sdk.is_closed() and direct.is_closed
