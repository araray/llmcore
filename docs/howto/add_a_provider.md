# How to add a provider

A provider is finished when a user can install it, configure it, call it, price
it, and read about it. That is more than one class: nine places in the
repository know the list of providers, and a provider missing from any of them
works in a demo and fails somewhere else. This page lists them in the order to
do them, with the command that proves each step.

The example name used throughout is `acme`.

## Before you start: which kind is it?

| The vendor offers | Do this |
|---|---|
| An OpenAI-compatible `/chat/completions` and nothing unusual | No new class. Add an entry to `_OPENAI_COMPATIBLE_DEFAULTS` in `src/llmcore/providers/manager.py` and, if it differs from OpenAI in parameters or media, a `_VendorProfile` in `_VENDOR_PROFILES` in `src/llmcore/providers/openai_provider.py`. `xai`, `groq` and `together` are done this way. Then continue from step 2. |
| An OpenAI-compatible API plus its own endpoints or rules | Subclass `OpenAIProvider`. `deepinfra`, `openrouter`, `poe`, `vllm` and `gpuai` are done this way. |
| Its own wire format | Subclass `BaseProvider`. `anthropic`, `gemini`, `mistral`, `ollama` and `commandcode` are done this way. |
| Media only (images, audio, video) | Subclass `BaseProvider`, declare media capabilities, and make `chat_completion()` raise. `fal`, `elevenlabs` and `replicate` are done this way. |

Read the vendor's current API reference first and call the API once by hand.
Model names, limits and error bodies in older write-ups are often wrong.

## 1. Write the provider class

Create `src/llmcore/providers/acme_provider.py`. A `BaseProvider` subclass must
implement these nine methods (all abstract in
`src/llmcore/providers/base.py`):

| Method | What it must do |
|---|---|
| `get_name()` | Return the instance name from config (`config["_instance_name"]`), falling back to `"acme"` |
| `get_models_details()` | Return a `ModelDetails` for each model, from the vendor's catalog where one exists |
| `get_supported_parameters(model)` | Return the keyword arguments `chat()` may pass through. Anything else is rejected with `ValueError` before a request is sent |
| `get_max_context_length(model)` | Return the context window, from the model card first. For a model nothing describes, return your default through `self._assume_context_length(default)`, so that callers can tell it from a stated limit |
| `chat_completion(context, model, stream, tools, tool_choice, **kwargs)` | Send the request. Return the response as a dictionary, or an async generator of chunk dictionaries when `stream=True` |
| `count_tokens(text, model)` | Count with the vendor's tokenizer or endpoint if there is one; estimate otherwise |
| `count_message_tokens(messages, model)` | The same for a list of `Message` |
| `extract_response_content(response)` | Pull the reply text out of a response dictionary |
| `extract_delta_content(chunk)` | Pull the text out of one streaming chunk |

Also implement, where the vendor supports them: `extract_tool_calls(response)`
returning `list[ToolCall]`, `extract_usage_details(response)`, and `close()`.

Rules the existing providers follow:

- **Errors.** Raise `ProviderError(provider_name, message, model_name=...,
  status_code=..., retryable=..., retry_after_seconds=..., headers=...)`. Set
  `retryable` from what the vendor's error means, not only from the status
  code. Routing and retries act on these fields.
- **Credentials.** Read `api_key` from config, then the variable named by
  `api_key_env_var`, then the vendor's usual variable. Never log the key.
- **Media.** Set `_MEDIA_CAPABILITIES` to exactly what the class can serve. A
  subclass of `OpenAIProvider` must set it explicitly, to `frozenset()` if it
  serves none; inheriting OpenAI's set would route image and speech requests to
  a vendor that cannot answer them.

## 2. Register it

In `src/llmcore/providers/manager.py`:

- Add `"acme": AcmeProvider` to `PROVIDER_MAP`, with any alternative spellings
  as extra keys.
- Add each alternative spelling to `_PROVIDER_INSTANCE_ALIASES`, mapped to
  `"acme"`.
- Add the vendor's key variables to the table inside
  `ProviderManager._discover_credential`. This is what lets
  `target="acme:model"` work with no config section.

Mirror the aliases in the alias table in `src/llmcore/routing/cards.py`, and
add `ACME = "acme"` to the `Provider` enum in
`src/llmcore/model_cards/schema.py`.

Check:

```bash
python -c "from llmcore.providers.manager import PROVIDER_MAP; print(PROVIDER_MAP['acme'])"
```

## 3. Configure it

- Add a `[providers.acme]` section to
  `src/llmcore/config/default_config.toml`. Give `default_model` a value and
  leave `api_key` commented out. Comment every key: what it does, its valid
  values and its default.
- Add the same keys to `tools/llmcore.confy-schema.json`.
- Add a section with a row per key to `docs/CONFIG_REFERENCE.md`.

## 4. Package it

In `pyproject.toml`, add an `acme` extra with what the provider imports, and add
`"namandu-llmcore[acme]"` to the `all` extra. If the provider has a vendor SDK as a
second transport, add it to `SDK_EXTRAS` in
`tests/providers/test_transport_duality.py`; that test fails when the extra
does not install the SDK.

## 5. Give it model cards

Without cards, llmcore does not know the provider's context windows or prices.

1. Write `tools/cardctl/adapters/acme_adapter.py`: a `BaseAdapter` subclass with
   `provider_name`, `api_key_env_var`, `base_url`, and `fetch_models()`
   returning one `NormalizedModel` per model. Fill in only what the vendor's API
   states. A capability that is not stated stays `False`.
2. Register it in `_ADAPTER_REGISTRY` in `tools/cardctl/adapters/__init__.py`,
   once per spelling.
3. Write `tools/cardctl/enrichments/acme.toml` for what the catalog API does not
   return, usually prices. Take prices from the vendor's own pricing page and
   record the date in the file's header.
4. Generate and check:

```bash
python -m tools.cardctl generate acme --dry-run   # what would be written
python -m tools.cardctl generate acme
python -m tools.cardctl validate acme
python -m tools.cardctl doctor                    # must end: Every registered provider has a card adapter.
```

Details are in [Refresh model cards](refresh_model_cards.md).

## 6. Test it

| File | Covers | Runs in CI |
|---|---|---|
| `tests/providers/test_acme_provider.py` | Request building, response parsing, streaming, tools, every error mapping, with HTTP mocked by `respx` | Yes |
| `tests/tools/test_acme_adapter.py` | The card adapter against a recorded catalog | Yes |
| `tests/integration/test_acme_live.py` | The real API. Mark the module `pytest.mark.integration` and skip it when the key is absent | No |

Run the live tests yourself before opening a pull request. A provider that has
only been tested against mocks has only been tested against your reading of the
vendor's documentation.

```bash
python -m pytest tests/providers/test_acme_provider.py tests/tools/test_acme_adapter.py -q
ACME_API_KEY=... python -m pytest tests/integration/test_acme_live.py -q
```

## 7. Document it

- Write `docs/Acme_provider_usage.md`. Use an existing provider guide as the
  shape: what it is, setup, each feature with a working example, errors, limits.
- Link it from `docs/README.md` and `llms.txt`. A test fails if either is
  missing.
- Add a row to the providers table in the top-level `README.md` and update the
  provider count there.
- Add an entry to `CHANGELOG.md`.
- Regenerate the reference pages, which picks up the new registry entries:

```bash
python -m tools.docgen
```

## 8. Final check

```bash
python -m pytest tests/docs tests/providers/test_acme_provider.py tests/tools -q
ruff check src/ tests/ --select E9,F63,F7,C901
python -m tools.cardctl doctor
python -m tools.docgen --check
```

## What goes wrong most often

- **Registered but no adapter.** The provider works and has no cards, so
  llmcore has no prices and no measured context window for its models.
  `cardctl doctor` catches it.
- **Capabilities copied from a similar provider.** Declare what was verified
  against this vendor, nothing more.
- **A model list written by hand.** It is stale within weeks. Read the catalog
  at run time and let cards carry the details.
- **Tests that pass only with a key in the environment.** Unit tests must clear
  the vendor's variables (`monkeypatch.delenv`) so they behave the same
  everywhere.
