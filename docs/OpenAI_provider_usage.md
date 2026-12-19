# OpenAI provider

Install `namandu-llmcore[openai]` and set `OPENAI_API_KEY` in the environment.
The extra includes the asynchronous OpenAI SDK with Realtime support and
JSON Schema validation. Use [provider configuration](CONFIG_REFERENCE.md)
to select the model, transport, timeouts and retry policy.

## Choose an interface

| Call | Result | Use it for |
|---|---|---|
| `await llm.chat(...)` | Text or an async text iterator | Sessions, routing, usage, tool feedback and guarded requests |
| `llm.media` | Media artifacts, jobs or streams | Calls that share an interface with other providers |
| `llm.get_openai_provider().sdk` | The configured `openai.AsyncOpenAI` client | Typed native methods, pagination, parsing, polling, uploads, streaming helpers, WebSockets and webhook verification |
| `llm.get_openai_provider().openapi` | Access by OpenAPI operation ID | Exact wire bodies, schemas and operations missing from the typed SDK |

Both native interfaces send requests directly. **They bypass chat routing,
session storage, spending guards and llmcore's retry loop.** Use them only
when the caller owns those responsibilities. The SDK uses its configured
retries. Each OpenAPI request makes one HTTP attempt. Closing the owning
`LLMCore` closes both clients. Do not close the borrowed SDK client separately.
Pass the configuration section name to `get_openai_provider` for another
native instance. Use `get_provider` for compatible servers.

For a regional endpoint, set `providers.openai.base_url` to the SDK's
HTTPS root, for example `https://eu.api.openai.com/v1`. This sets the
destination for both interfaces. SDK 3.74.1 recognizes the global host
and the `us`, `eu`, `ae`, `au`, `in` and `jp` regional hosts. Calling
`provider.sdk.with_options(data_residency="eu")` only changes the SDK copy.

## Inspect the contract offline

This example ran with a placeholder credential and no provider requests.
The output is from the bundled [OpenAI specification](https://github.com/openai/openai-openapi/blob/a87fd4c77133a1d3142804403c8c277d9bfe85e4/openapi.json)
and [Python SDK 3.74.1](https://github.com/openai/openai-python/tree/v3.74.1).
The index version names the SDK used to generate the mapping.

```python
import asyncio
from llmcore import LLMCore

async def main():
    config = {"llmcore": {"default_provider": "openai"}, "providers": {"openai": {}}}
    async with await LLMCore.create(
        config_overrides=config, startup_providers=["openai"], load_dotenv_file=False
    ) as llm:
        provider = llm.get_openai_provider()
        api = provider.openapi
        index = api.sdk_index()
        print(index["version"], len(index["methods"]), len(index["spec_only"]))
        for name in ("createResponse", "createImageEdit", "GetOrganizationProfile"):
            op = api.describe(name)
            print(op["method"], op["path"], op["sdk_methods"])
        print(len(api.operations), len(api.document()["webhooks"]))
        print(callable(provider.sdk.responses.parse))

asyncio.run(main())
```

```text
3.74.1 429 8
POST /responses ('responses.create',)
POST /images/edits ('images.edit',)
GET /organization ()
437 34
True
```

The index maps operation IDs to SDK resource methods. Some routes have aliases.
`index["spec_only"]` lists operations without a typed SDK method.
`index["helpers"]` lists methods such as `responses.parse` and
`webhooks.unwrap` that do more than send one HTTP request.
`api.document()` returns a detached copy of the upstream document, including
2,675 component schemas and 34 webhook definitions.

The generator compared 1,631 top-level request fields across the 429
operations with SDK methods, taking SDK aliases into account. Nine operations
have differences. Check `api.describe(name)["parameter_differences"]` for
one operation or `index["parameter_differences"]` for the full list.
Use REST for fields found only in the spec and the typed client for SDK
extensions. Endpoint availability and accepted values depend on the service.

| Area | Spec only | SDK only |
|---|---|---|
| Image edits | `images`, `store`, `previous_request_id`, `encrypted_edit_state` | |
| Input token counts, including beta | `access_programs` | |
| Costs | `api_source`, `model_families` | |
| Completions usage | `api_source` | |
| Realtime sessions | `prompt`, `truncation` | `input_audio_noise_reduction`, `model` |
| Realtime transcription sessions | | `client_secret`, `modalities` |
| Agent session creation | | `output_type`, `tool_handlers` |
| Agent session listing | | `fleet_id` |

For a decoded object or stream event, `api.validate_schema(name, payload)`
checks the named component schema. Of 460 upstream component examples, 441
pass this check, including all webhook examples. Four contain malformed
JSON and 15 fail their own schemas. `index["examples"]` lists the affected
components. The bundled contract preserves the upstream definitions.

## Send a native request

Use the [SDK resource reference](https://github.com/openai/openai-python/blob/v3.74.1/api.md)
with `provider.sdk` as the client. This preserves SDK types, request IDs,
exceptions, stream events and pagination. For example, use
`provider.sdk.responses.create` for a background job and
`provider.sdk.responses.retrieve` for its status. The chat interface expects
a completed reply. Native WebSocket helpers include `realtime.connect`,
`responses.connect` and `live.connect`.

For direct REST access, await `api.request(operation_id, **options)` to
receive a buffered `httpx.Response`. Use `async with api.stream(...)` to
read bytes or lines and release the connection on early exit. To request
server-sent events, also set the operation's `stream` body field where
supported. For HTTP errors, the default is a `ProviderError` with status
and retry metadata. Pass `raise_for_status=False` to inspect the raw error.

| Option | Meaning |
|---|---|
| `path`, `query`, `headers` | Mappings keyed by the parameter names in `api.describe(operation_id)`. Path segments are escaped. Pass arrays as lists. |
| `body` | Native JSON, multipart text fields or a session description for WebRTC |
| `files` | HTTPX file mapping or ordered list of field and file pairs. Repeat `image[]` for multiple image uploads. |
| `content_type` | Select a declared encoding explicitly, including `application/sdp`. Files select multipart by default. |
| `validate` | Defaults to true. Checks parameter and request schemas locally. Set false for newer wire values. Route, parameter names, required parameters and authentication still apply. |

For example, `await api.request("listModels")` returns the models response.
Use `api.validate_response("listModels", response)` to check status,
content type and JSON body. Binary content and event streams retain their
native encoding. Multipart validation checks the shape and presence of
file parts without reading their contents. Schema checks cannot establish
model availability, permissions, prices or account-specific limits.

The SDK reads `OPENAI_ADMIN_KEY` for administrative operations. The REST
interface requires that credential on every operation marked
`AdminApiKeyAuth`. Use a separate administrative environment. Keep the
regular API key available for llmcore provider initialization.
For incoming webhooks, verify the original bytes and headers using
`provider.sdk.webhooks.unwrap` with `OPENAI_WEBHOOK_SECRET` configured.
Use `api.validate_webhook` on the decoded payload for additional schema
checks. Schema validation alone cannot authenticate the sender.

## Chat and media details

- `responses=True` selects Responses. `responses=False` selects Chat
  Completions. Shared fields include `safety_identifier`, `moderation`,
  `prompt_cache_options` and `top_logprobs`. Use `stream_options` only with
  streaming. `include_usage` selects Chat Completions, while
  `include_obfuscation` is available on both routes.
- The normalized Responses reply includes `native_response` with the
  original output items. The terminal chunk also carries this snapshot.
  Use the SDK to process every individual native event.
- For [image edits](https://developers.openai.com/api/reference/resources/images/methods/edit/),
  pass a `MediaRef` as `image` or a list of OpenAI URL or file-ID references
  as `images` to `llm.media.images.edit`. Pin `provider="openai"` for native
  parameters. `reference_images` on generation preserves all input images.
- For an eligible stored edit, request `store=True` on a JSON edit, retain
  `result.raw["request_id"]`, then pass it as `previous_request_id` with
  another prompt. Omit the model to use the stored edit's model. The
  normalized JSON edit defaults to `store=False`. If the API sends edit
  states, `result.raw["encrypted_edit_states"]` follows image order.
- For speech synthesis with `stream_format="sse"`, llmcore returns decoded
  audio bytes. Use the native interface for the event envelopes. The
  embedding subsystem returns float vectors even for base64 transport.

## Refresh the packaged contract

From a checkout, run `python -m tools.openai_contract --spec SPEC --sdk SDK`,
where SPEC and SDK are the two upstream repository directories. Add
`--check` to compare without writing. The tool reads the unmodified
`openapi.json`, its license and the SDK's async resource definitions.
Run `python -m pytest tests/providers/test_openai_contract.py -q` with the
corresponding SDK installed. Mock transports exercise all 447 operation
and request encoding combinations with synthetic schema-validated inputs.
The tests also check all 467 success status and response encoding
combinations, including JSON schema validation. For each mapped SDK resource
method the tests exercise strict decoding of a compatible success response
and handling of an HTTP 400. Mock calls cannot establish that OpenAI will
accept a particular request.

The SDK's optional strict decoder rejects some responses that the spec
permits. Differences include compaction output items, container file and
upload object types, Realtime session secrets, stored chat messages and
grader token usage. For example, the spec permits an object for
`runGrader` metadata's `token_usage`. SDK 3.74.1 types this field as an
optional integer. Use the raw REST response to retain the wire representation.

The optional `tests/integration/providers/test_openai_contract_live.py`
compares the two clients on read-only model catalog calls with a configured
API key.
