# LLMCore Configuration Reference

Self-hosted LLM provider abstraction layer with agentic capabilities, RAG, embeddings, observability, and sandbox execution

**Schema version**: 1.0.0  
**App version**: 0.53.0
**Output format**: toml

---

## 🔐 HTTP transport and TLS (applies to every provider)

`openai` 3.x and `anthropic` 1.x build their HTTP layer on
[`httpx2`](https://httpx2.pydantic.dev/) (Pydantic's maintained fork of `httpx`)
and **no longer install `httpx` or `certifi` transitively**. Two consequences
for deployments:

1. **TLS trust store.** httpx2 verifies certificates against the **operating
   system** trust store rather than the `certifi` bundle. This can break
   certificate verification in minimal container images without system CA
   certificates, behind TLS-inspecting corporate proxies, or where a customised
   `certifi` bundle was relied on. Fix by installing CA certificates into the OS
   trust store, or point the SDKs at an explicit bundle:

   ```bash
   export SSL_CERT_FILE=/path/to/ca-bundle.pem   # a single bundle
   export SSL_CERT_DIR=/path/to/ca-directory     # or a directory of CAs
   ```

2. **`httpx` is an explicit dependency now.** llmcore's own REST transports
   (mistral, kimi, poe, openrouter, vllm, deepinfra, zai, friendli, typesafe and
   all search providers) still use `httpx`, and every extra that needs it
   declares it. If you install llmcore without extras and call those providers,
   install `httpx` yourself.

llmcore never hands `httpx` objects to the vendor SDK clients (only numeric
timeouts), so there is no per-provider transport configuration to migrate.

---

## ⚙️ Core Settings

The `[llmcore]` table: which provider, search provider and embedding model are used when a call names none, library log level, start-up warm-up and the chat retry policy.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `llmcore.default_provider` | string |  | `ollama` | Name of the `[providers.<name>]` instance used when a call names no provider. Start-up normally raises `ConfigError` if the instance is missing or fails to initialise. Hosts that supply explicit routes can pass `require_default_provider=False` to `LLMCore.create()`. |
| `llmcore.default_search_provider` | string |  | `brightdata` | Name of the `[search_providers.<name>]` instance used by `web_search()`, `scrape_url()`, `discover()` and `dataset_search()` when none is named. An instance that is missing or failed to load only logs a warning. When this is empty and exactly one search provider loaded, that one becomes the default. |
| `llmcore.default_embedding_model` | string |  | `all-MiniLM-L6-v2` | Embedding model for RAG. A bare name is a local Sentence Transformers model (downloaded on first use); `provider:model` selects a service and its `[embedding.<provider>]` table, for example `openai:text-embedding-3-small`. |
| `llmcore.log_level` | enum |  | `INFO` | Level set on the `llmcore` logger: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. |
| `llmcore.log_raw_payloads` | boolean |  | `false` | Log the raw request and response bodies exchanged with providers, at `DEBUG` level. Payloads contain prompts and may contain credentials; use for debugging only. |
| `llmcore.provider_warm_up_enabled` | boolean |  | `false` | Call every configured provider's async `warm_up()` hook in `ProviderManager.initialize()`. Off by default because a warm-up may contact a local or remote model service. |
| `llmcore.provider_warm_up_strict` | boolean |  | `false` | Abort initialisation when a provider warm-up fails. When `false` the failure is logged and the provider is used lazily as usual. |
| `llmcore.embedding_warm_up_enabled` | boolean |  | `false` | Resolve and warm embedding models in `EmbeddingManager.initialize()` instead of on first use. |
| `llmcore.embedding_warm_up_models` | list[string] |  | `[]` | Embedding identifiers to warm, as a list or one comma-separated string. Empty warms `llmcore.default_embedding_model`. |
| `llmcore.embedding_warm_up_strict` | boolean |  | `false` | Abort initialisation when an embedding warm-up fails. When `false` the failure is logged. |
| `llmcore.provider_retry_enabled` | boolean |  | `true` | Retry a chat completion that fails with a retryable `ProviderError` (429, 5xx, timeout, connection). `false` forces a single attempt. Applies to `llm.chat()`, `llm.chat_with_usage()` and the agent system's model calls. The vendor SDK makes one attempt per request while it runs. The router controls retries for pool and lane calls (`routing.retry_same_attempts`). A pinned direct call with an explicit HTTP read timeout sends once. |
| `llmcore.provider_retry_max_attempts` | integer |  | `3` | Total attempts including the first request. Minimum 1; `1` disables retries. |
| `llmcore.provider_retry_base_delay_seconds` | float |  | `0.5` | Base of the exponential backoff, in seconds, used when the provider sends no `Retry-After`. |
| `llmcore.provider_retry_max_delay_seconds` | float |  | `30.0` | Upper bound for any retry delay in seconds, including a provider's `Retry-After` value. |
| `llmcore.admin_api_key` | secret |  | `""` | **Not applied.** No code reads this key, so setting it protects nothing. The bridge is protected at the transport level, by mTLS (`--tls-client-ca`) or `--auth authflow`; see `llmcore-bridge serve --help`. |

### Environment variables

Environment variables override values from config files. A key that is set in the default config or in a loaded config file can be overridden as `LLMCORE_<SECTION>__<KEY>`, with two underscores between levels: `LLMCORE_LLMCORE__DEFAULT_PROVIDER` sets `llmcore.default_provider`, and `LLMCORE_PROVIDERS__OPENAI__DEFAULT_MODEL` sets `providers.openai.default_model`. `LLMCORE_DEFAULT_PROVIDER` does not set `llmcore.default_provider`.

A variable whose name matches no setting is not an error. Its value is stored under a key nothing reads, a warning names the variable (never its value) when the instance is created, and `llm.get_ignored_environment_variables()` returns the names. `LLMCORE_LOG_LEVEL` does not set `llmcore.log_level`; the variable for it is `LLMCORE_LLMCORE__LOG_LEVEL`.

A key that no file sets is not picked up in that form. That includes every key the default config only shows commented out, such as `providers.openai.api_key`: `LLMCORE_PROVIDERS__OPENAI__API_KEY` does not set it unless a config file already sets `api_key`. Set such a key in a config file or through `config_overrides`, or use the vendor variable named in its row, for example `OPENAI_API_KEY`.

## 📋 Unified Logging

Logging for all components: llmcore, llmchat, semantiscan, and confy. Single source of truth.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `logging.console_enabled` | boolean |  | `False` | Console logging - set to false to suppress most console output. When false, only |
| `logging.console_level` | enum |  | `WARNING` |  *(when `logging.console_enabled == true`)* |
| `logging.console_format` | string |  | `%(levelname)s - %(message)s` |  *(when `logging.console_enabled == true`)* |
| `logging.file_enabled` | boolean |  | `True` | File logging - always recommended to keep enabled |
| `logging.file_level` | enum |  | `DEBUG` |  *(when `logging.file_enabled == true`)* |
| `logging.file_directory` | path |  | `~/.local/share/llmcore/logs` |  *(when `logging.file_enabled == true`)* |
| `logging.file_mode` | enum |  | `per_run` | File mode: "per_run" (new file each invocation) or "single" (persistent + rotati *(when `logging.file_enabled == true`)* |
| `logging.file_name_pattern` | string |  | `{app}_{timestamp:%Y%m%d_%H%M%S}.log` |  *(when `logging.file_enabled == true`)* |
| `logging.file_single_name` | string |  | `{app}.log` | Single-file mode settings (ignored when file_mode = "per_run"): *(when `logging.file_enabled == true && logging.file_mode == 'single'`)* |
| `logging.file_format` | string |  | `%(asctime)s [%(levelname)-8s] %(name)-30s - %(message)s (%(filename)s:%(lineno)d)` |  *(when `logging.file_enabled == true`)* |
| `logging.rotation_max_bytes` | integer |  | `10485760` |  *(when `logging.file_enabled == true && logging.file_mode == 'single'`)* |
| `logging.rotation_backup_count` | integer |  | `5` |  *(when `logging.file_enabled == true && logging.file_mode == 'single'`)* |
| `logging.display_min_level` | enum |  | `INFO` | Minimum level for display=True records on console (even when console_enabled=fal |
| `logging.components.llmchat` | enum |  | `INFO` |  |
| `logging.components.llmcore` | enum |  | `INFO` |  |
| `logging.components.semantiscan` | enum |  | `INFO` |  |
| `logging.components.confy` | enum |  | `WARNING` |  |
| `logging.components.urllib3` | enum |  | `WARNING` | Suppress noisy third-party libraries |
| `logging.components.httpx` | enum |  | `WARNING` |  |
| `logging.components.httpcore` | enum |  | `WARNING` |  |
| `logging.components.asyncio` | enum |  | `WARNING` |  |
| `logging.components.aiosqlite` | enum |  | `WARNING` |  |
| `logging.components.chromadb` | enum |  | `WARNING` |  |
| `logging.components.posthog` | enum |  | `ERROR` |  |

### `logging.console_enabled`

Console logging - set to false to suppress most console output. When false, only messages logged with display=True (via log_display()) will appear on the console.  Set to true for verbose/debug sessions.

### `logging.console_level`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.file_level`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.file_mode`

File mode: "per_run" (new file each invocation) or "single" (persistent + rotation)

**Options:**

- `per_run`: Per-run (new file each invocation)
- `single`: Single (persistent + rotation)

### `logging.display_min_level`

Minimum level for display=True records on console (even when console_enabled=false)

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.llmchat`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.llmcore`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.semantiscan`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.confy`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.urllib3`

Suppress noisy third-party libraries

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.httpx`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.httpcore`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.asyncio`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.aiosqlite`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.chromadb`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `logging.components.posthog`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

## 🤖 Provider: OpenAI

OpenAI models, and any OpenAI-compatible API reached through `base_url`. The same provider class serves `[providers.xai]`, `[providers.groq]` and `[providers.together]`, and is the base class of the vLLM, DeepInfra, gpu.ai, OpenRouter and Poe providers, so the keys `transport`, `default_headers`, `max_retries`, `responses_api` and `param_policy` work in those tables too.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.openai.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `OPENAI_API_KEY`. |
| `providers.openai.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the API key. Not listed in the default config. |
| `providers.openai.base_url` | url |  | *(unset)* | API root for OpenAI, a proxy or an OpenAI-compatible service. Unset uses `https://api.openai.com/v1` or an `OPENAI_BASE_URL` on a global or regional OpenAI HTTPS origin. Set the provider field explicitly for any other origin. |
| `providers.openai.default_model` | string |  | `gpt-6-luna` | Model used when a call names none. |
| `providers.openai.timeout` | integer |  | `120` | Request timeout in seconds. When the key is absent the provider uses 60. |
| `providers.openai.max_retries` | integer |  | `2` | Retries performed by the SDK client. Not listed in the default config. |
| `providers.openai.organization` | string |  | *(unset)* | OpenAI organization id passed to the SDK client. Not listed in the default config. |
| `providers.openai.project` | string |  | *(unset)* | OpenAI project id passed to the SDK client. Not listed in the default config. |
| `providers.openai.transport` | enum |  | `sdk` | How requests are sent: `sdk` (the `openai` package) or `httpx` (direct REST). An unknown value, or `httpx` without the `httpx` package, falls back to `sdk` with a warning. |
| `providers.openai.default_headers` | table |  | *(unset)* | Extra HTTP headers sent on every request, on both transports. |
| `providers.openai.responses_api` | enum |  | *(unset)* | Which API serves a chat call: `auto`, `always` or `never`. Unset means `auto` for global and regional OpenAI endpoints, and `never` for any other base URL. |
| `providers.openai.responses_normalize_tool_schemas` | bool |  | *(endpoint default)* | Native OpenAI Responses sends ordinary llmcore functions with `strict: false` so optional parameters stay optional. Set `true` to use the server's normalization. Compatible endpoints omit `strict` by default. Explicit native tools and response formats keep their own setting. |
| `providers.openai.guarded_responses_input_count` | bool |  | `false` | Count the prepared input through the official OpenAI SDK Responses destination before quoting a buffered or streamed guarded request. The full model-window quote applies when a usable count is unavailable. |
| `providers.openai.param_policy` | enum |  | *(unset)* | `adapt`: a parameter the model rejects is renamed, dropped or moved to the nearest supported value, the call is retried once and the rule is remembered for that model. `strict`: the call fails. Unset means `adapt` for global and regional OpenAI endpoints and `strict` for any other base URL. |

The SDK applies `OPENAI_CUSTOM_HEADERS`, `OPENAI_ORG_ID` and
`OPENAI_PROJECT_ID` to official OpenAI origins. Set the headers
and credentials for a proxy or compatible provider in its own section.
The same origin rules apply to embedding and moderation clients. Compatible
endpoints do not inherit `OPENAI_ADMIN_KEY` or `OPENAI_WEBHOOK_SECRET`.
See the [OpenAI guide](OpenAI_provider_usage.md) for native SDK and REST access.

### `providers.openai.responses_api`

`auto` sends the o-series and GPT-5 and later models to `/responses` and the rest to `/chat/completions`. A Chat-only parameter (`n`, `logprobs`, `seed`, `stop`) keeps a call on Chat Completions; a Responses-only parameter (`reasoning`, `text`, `include`) moves it to `/responses`. Override per call with `llm.chat(..., responses=True)` or `responses=False`. An unknown value is treated as `auto` with a warning.

## 🧠 Provider: Anthropic

Claude models through the Anthropic Messages API.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.anthropic.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `ANTHROPIC_API_KEY`. |
| `providers.anthropic.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the API key. Not listed in the default config. |
| `providers.anthropic.base_url` | url |  | *(unset)* | API root. Unset uses the SDK default. Not listed in the default config. |
| `providers.anthropic.default_model` | string |  | `claude-sonnet-5-5` | Model used when a call names none. Use the exact API id in dash format. |
| `providers.anthropic.timeout` | integer |  | `120` | Request timeout in seconds. |
| `providers.anthropic.backend` | enum |  | `sdk` | Transport: `sdk` (the `anthropic` package) or `httpx` (direct REST). An unknown or unavailable value falls back to `sdk` with a warning. |
| `providers.anthropic.capability_lookup` | boolean |  | `true` | Read each model's thinking and effort capabilities from the Models API, so `effort=` is sent in the form the model accepts. |
| `providers.anthropic.native_search_tool` | table |  | *(unset)* | Server tool added when a call passes `native_search=True`. Unset uses `{ type = "web_search_20250305", name = "web_search" }`. |
| `providers.anthropic.max_tokens` | integer |  | *(unset)* | **Not applied.** The provider does not read this key. Pass `max_tokens=` per call; a call without it uses 4096. |

`thinking_display`, `effort`, `native_search`, `extra_tools` and `output_config` are call arguments, not configuration keys.

## 🦙 Provider: Ollama

Models served by a local or remote Ollama server. Guide: [Local_servers_usage.md](Local_servers_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.ollama.host` | url |  | *(unset)* | URL of the Ollama server. Unset uses `OLLAMA_HOST` if that variable is set, otherwise `http://localhost:11434`. A value here takes precedence over `OLLAMA_HOST`. |
| `providers.ollama.default_model` | string |  | `qwen3.5:4b` | Model used when a call names none. Pull it first with `ollama pull <model>`. |
| `providers.ollama.timeout` | integer |  | `240` | Request timeout in seconds. When the key is absent the client's own default applies. |
| `providers.ollama.num_ctx` | integer |  | *(unset)* | Context window, in tokens, requested for every call. Unset leaves the server default, which truncates longer prompts without an error. |
| `providers.ollama.backend` | enum |  | `sdk` | Transport: `sdk` (the `ollama` package) or `httpx` (direct REST). An unknown value, or `httpx` without the `httpx` package, falls back to `sdk`. |
| `providers.ollama.keep_alive` | string |  | *(unset)* | Default `keep_alive` sent with requests, for example `5m`. Unset leaves the server default. |
| `providers.ollama.models_cache_ttl` | float |  | `60.0` | Seconds that `get_models_details()` results are cached. |
| `providers.ollama.api_key` | secret |  | *(unset)* | Bearer token for ollama.com cloud or an authenticating proxy. Resolution order: this key, then the variable named by `api_key_env_var`. |
| `providers.ollama.api_key_env_var` | string |  | `OLLAMA_API_KEY` | Environment variable that holds the API key. Not listed in the default config. |
| `providers.ollama.tokenizer` | string |  | `tiktoken_cl100k_base` | Token counter: `tiktoken_<encoding>` or `char_div_4` (characters divided by four). An encoding that fails to load, or any other value, falls back to `char_div_4`. |

## 💎 Provider: Google Gemini

Gemini models through the Gemini Developer API or Vertex AI. The provider is also a media provider for `llm.media` (image, video, speech, transcription, music, embeddings). The table name `google` is an alias.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.gemini.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `GOOGLE_API_KEY`. `GEMINI_API_KEY` is read only when routing builds the provider on demand. Not needed with `vertex_ai = true`. |
| `providers.gemini.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the API key. Not listed in the default config. |
| `providers.gemini.default_model` | string |  | `gemini-3.5-flash-lite` | Chat model used when a call names none. |
| `providers.gemini.api_version` | string |  | `v1beta` | API version for the Developer API. `v1` lacks TTS, explicit caching, the Live API and the `-latest` aliases. Ignored with `vertex_ai = true`. |
| `providers.gemini.timeout` | integer |  | `120` | **Not applied.** The provider does not read this key: the SDK transport uses the `google-genai` default and the `httpx` transport uses a fixed 120 seconds. |
| `providers.gemini.fallback_context_length` | integer |  | `1048576` | Context length used when neither a model card nor the API reports one. |
| `providers.gemini.backend` | enum |  | `sdk` | Transport: `sdk` (the `google-genai` package) or `httpx` (direct REST to the Developer API). An unknown value, or `httpx` with `vertex_ai = true`, uses `sdk`. Not listed in the default config. |
| `providers.gemini.default_image_model` | string |  | *(unset)* | Image model. Unset uses `gemini-nano-banana-2.1` on the Developer API and `gemini-3.1-flash-image` on Vertex AI. |
| `providers.gemini.default_video_model` | string |  | `veo-3.1-generate-001` | Video model. Video generation works on Vertex AI only. |
| `providers.gemini.default_tts_model` | string |  | `gemini-3.8-flash-tts` | Speech synthesis model. |
| `providers.gemini.default_asr_model` | string |  | `gemini-3.5-transcribe` | Transcription model. Not listed in the default config. |
| `providers.gemini.default_music_model` | string |  | `lyria-3.5` | Music generation model. Not listed in the default config. |
| `providers.gemini.default_decision_model` | string |  | `gemini-decision-1` | Model for typed-decision calls. Not listed in the default config. |
| `providers.gemini.default_embedding_model` | string |  | `gemini-embedding-2` | Embedding model for the media embedding path. |
| `providers.gemini.vertex_ai` | boolean |  | `false` | Use Vertex AI instead of the Developer API. Authenticates with Google Application Default Credentials; no API key is needed. Also enables Imagen edit and upscale. |
| `providers.gemini.project` | string |  | *(unset)* | Google Cloud project for Vertex AI. Unset leaves the choice to `google-genai`. |
| `providers.gemini.location` | string |  | *(unset)* | Vertex AI location, for example `us-central1` or `global`. Unset leaves the choice to `google-genai`. Model availability differs per location. |
| `providers.gemini.safety_settings` | table |  | *(unset)* | Safety thresholds as a table of harm category to threshold, passed to `google-genai`, for example `HARM_CATEGORY_HARASSMENT = "BLOCK_NONE"`. |

## 🔀 Provider: OpenRouter

OpenRouter gateway. Model ids use the `vendor/model` form. Built on the OpenAI provider class, so `transport` and `responses_api` from [Provider: OpenAI](#-provider-openai) work here; `responses_api = "always"` uses OpenRouter's stateless `/responses`.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.openrouter.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "openrouter"` to use this provider under another table name. |
| `providers.openrouter.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `OPENROUTER_API_KEY`. |
| `providers.openrouter.api_key_env_var` | string |  | `OPENROUTER_API_KEY` | Environment variable that holds the API key. |
| `providers.openrouter.default_model` | string |  | `openai/gpt-5.4-mini` | Model used when a call names none. |
| `providers.openrouter.base_url` | url |  | `https://openrouter.ai/api/v1` | API root. Regional endpoints: `https://eu.openrouter.ai/api/v1`, `https://us.openrouter.ai/api/v1`. |
| `providers.openrouter.timeout` | integer |  | `240` | Request timeout in seconds. When the key is absent the provider uses 120. |
| `providers.openrouter.app_url` | string |  | *(unset)* | Sent as the `HTTP-Referer` header to identify the application. |
| `providers.openrouter.app_title` | string |  | *(unset)* | Sent as the `X-OpenRouter-Title` and `X-Title` headers. |
| `providers.openrouter.app_categories` | string |  | *(unset)* | Sent as the `X-OpenRouter-Categories` header. |
| `providers.openrouter.provider_preferences` | table |  | *(unset)* | Routing preferences merged into every request's `provider` object, for example `{ zdr = true, data_collection = "deny" }`. A per-call `provider={...}` wins key by key. |
| `providers.openrouter.backend` | enum |  | `openai` | `openai` (the `openai` package with a base URL override) or `sdk` (the `openrouter` package). `sdk` falls back to `openai` when the package is not installed. |

## 🅿️ Provider: Poe

Poe gateway. Model ids are bot names, matched case-insensitively. Built on the OpenAI provider class; `responses_api = "always"` uses Poe's `/v1/responses` for bots that offer it.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.poe.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "poe"` to use this provider under another table name. |
| `providers.poe.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `POE_API_KEY`. |
| `providers.poe.api_key_env_var` | string |  | `POE_API_KEY` | Environment variable that holds the API key. |
| `providers.poe.default_model` | string |  | `gpt-5.4-mini` | Bot used when a call names none. |
| `providers.poe.base_url` | url |  | `https://api.poe.com/v1` | API root. |
| `providers.poe.timeout` | integer |  | `120` | Request timeout in seconds. Video and image bots may need 300 or more. |
| `providers.poe.backend` | enum |  | `openai` | `openai` (the `openai` package with a base URL override) or `native` (the `fastapi_poe` client, which sends custom bot parameters on the protocol message). `native` falls back to `openai` when the package is missing or a request fails. |
| `providers.poe.system_message_bots` | list[string] |  | `["mistral-medium"]` | Bots that reject a request containing a system message. For these the system text is folded into the first user turn. Not listed in the default config. |

## 🚀 Provider: vLLM

Self-hosted vLLM server (or llama.cpp server) behind an OpenAI-compatible API. Built on the OpenAI provider class. Several servers can be configured side by side: give each its own table and set `type = "vllm"`. The provider fails to load until `base_url` is set. Guide: [Local_servers_usage.md](Local_servers_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.vllm.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "vllm"` to use this provider under another table name. |
| `providers.vllm.base_url` | url | yes | *(unset)* | Server root including `/v1`, for example `http://localhost:8000/v1`. There is no default; without it the provider raises `ConfigError` and is not loaded. |
| `providers.vllm.api_key` | secret |  | *(unset)* | Key for a server started with `--api-key`. Resolution order: this key, then `api_key_env_var`; with neither, the literal string `EMPTY` is sent. |
| `providers.vllm.api_key_env_var` | string |  | *(unset)* | Explicit API key variable. Named instances can discover their instance variable when this field is unset. An empty string disables discovery and leaves the host resolver available. The vLLM adapter uses `EMPTY` when no credential is supplied. |
| `providers.vllm.default_model` | string |  | *(unset)* | Model name: the Hugging Face repo id or the name given to `vllm serve`. Unset starts as `meta-llama/Llama-3.1-8B-Instruct` and is replaced by the first model the server lists once `get_models_details()` has run. |
| `providers.vllm.default_embedding_model` | string |  | *(unset)* | Model for embeddings. Unset uses the served model. |
| `providers.vllm.timeout` | integer |  | `240` | Request timeout in seconds. |
| `providers.vllm.fallback_context_length` | integer |  | *(unset)* | Context length used before `/v1/models` has been read, or when the server does not report `max_model_len`. Unset falls back to 4096 with a warning. |
| `providers.vllm.chat_tokenizer` | enum |  | `vllm` | Token counting endpoint: `vllm` or `llama_cpp` (native counts from a llama.cpp server). Any other value raises `ConfigError`. |
| `providers.vllm.rendered_chat_tokenizer_timeout_ms` | integer |  | `5000` | Total milliseconds for a serving tokenizer measurement. Both llama.cpp HTTP operations share this limit. |
| `providers.vllm.supports_thinking_token_budget` | boolean |  | `true` | Whether the server accepts `thinking_token_budget`. Set `false` when it has no reasoning parser. A non-boolean value raises `ConfigError`. |

## 🌊 Provider: Mistral AI

Native Mistral provider: chat, FIM, embeddings, speech synthesis, transcription, OCR, classification and moderation.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.mistral.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "mistral"` to use this provider under another table name. |
| `providers.mistral.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `MISTRAL_API_KEY`. |
| `providers.mistral.api_key_env_var` | string |  | `MISTRAL_API_KEY` | Environment variable that holds the API key. |
| `providers.mistral.default_model` | string |  | `mistral-small-latest` | Chat model used when a call names none. |
| `providers.mistral.tts_model` | string |  | `voxtral-mini-tts-3` | Model for speech synthesis. |
| `providers.mistral.base_url` | url |  | `https://api.mistral.ai/v1` | API root. |
| `providers.mistral.timeout` | integer |  | `120` | Request timeout in seconds. |
| `providers.mistral.max_retries` | integer |  | `2` | Retries for transient failures. Not listed in the default config. |
| `providers.mistral.backend` | enum |  | *(unset)* | Transport: `httpx` (direct REST) or `sdk` (the `mistralai` package, used for chat, models and embeddings only). Unset or `auto` prefers `httpx`. |
| `providers.mistral.responses_api` | enum |  | `never` | `never` (Chat Completions) or `always` (the stateless `/v1/responses`). Any other value raises `ConfigError`. |

## ⌘ Provider: Command Code

Command Code's Provider API: one key for 110+ models over four routes. Claude
goes to `/messages`, GPT to `/responses` (by default), every other chat model to
`/chat/completions`, and `typesafe/jev` to `/systemone`. Each model's route is read from the live
`/models` catalog. Aliases: `command_code`, `command-code`. GOAT plans and
higher include API usage; the Go plan and plan-less accounts pay from credits.
Guide: [CommandCode_provider_usage.md](CommandCode_provider_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.commandcode.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "commandcode"` to use this provider under another table name. Aliases: `command_code`, `command-code`. |
| `providers.commandcode.api_key` | secret |  |  | Key from Studio. Prefer `CMD_API_KEY` (or `COMMAND_CODE_API_KEY` / `COMMANDCODE_API_KEY`) |
| `providers.commandcode.api_key_env_var` | string |  | `CMD_API_KEY` | Variable holding the key; the three names above are tried when unset |
| `providers.commandcode.base_url` | url |  | `https://api.commandcode.ai/provider` | Gateway root (`CMD_BASE_URL` when unset); the `.../provider/v1` form is accepted |
| `providers.commandcode.default_model` | string |  | `claude-sonnet-5-5` | Model id or short name (`kimi-k3` → `moonshotai/Kimi-K3`) |
| `providers.commandcode.transport` | enum |  | `httpx` | `httpx` (direct) or `sdk` (official OpenAI / Anthropic SDKs) |
| `providers.commandcode.zdr` | boolean |  | *(unset)* | Send `x-cmd-zdr: 1` on every request. When unset, `CMD_ZDR=1` decides; an explicit `false` overrides it. Per call: `zdr=True` |
| `providers.commandcode.responses_api` | enum |  | `openai` | Models on both routes: `openai` (GPT → `/responses`), `all`, or `never`; per call `responses=` |
| `providers.commandcode.messages_api` | enum |  | `exclusive` | Which models use `/messages`: `exclusive` (only models served nowhere else, i.e. Claude) or `all` (every model that lists it); per call `route=` |
| `providers.commandcode.catalog_ttl` | integer |  | `3600` | Seconds the live `/models` catalog is trusted |
| `providers.commandcode.timeout` | integer |  | `120` | Request timeout in seconds |
| `providers.commandcode.max_retries` | integer |  | `2` | Retries on the SDK transport and for System One |

### `providers.commandcode.zdr`

Zero data retention. With it on, only upstreams that retain nothing may serve
a request, and a model without one fails with `422 cmd_zdr_no_providers`
instead of quietly using one that does. Enforcing it can change which upstream
serves a request, so it can cost more.

### `providers.commandcode.catalog_ttl`

If the catalog cannot be read, routing falls back to the bundled `commandcode`
model cards, then to family names (`claude-*` → `/messages`). If the gateway
says a model is served on a different route, the catalog is re-read early and
the call is retried once.

## 🎯 Provider: TypeSafe.ai (System One)

TypeSafe.ai System One typed-judgment provider (Jev models). **Not a chat API**: `POST /v1/systemone` evaluates a state (string / JSON object / array) against typed questions — `noul` (yes/no probability), `choice` (pick one option; per-option probabilities + confidence), `score` (rubric level; per-level probabilities + confidence), `box` (where something is in an image; Jev 1.14+) — and returns structured, calibrated answers. PNG/JPEG images go in `system_one(..., assets=...)`. Use `provider.system_one(...)` or the chat bridge `llm.chat(..., provider_name="typesafe", questions={...})`. Streaming and tool calling are not supported. Alias: `jev`. Install with `pip install namandu-llmcore[typesafe]` (httpx, plus `typesafe-sdk` for `backend = "sdk"`). See [TypeSafe provider usage](TypeSafe_provider_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.typesafe.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "typesafe"` to use this provider under another table name. Aliases: `jev`. |
| `providers.typesafe.api_key` | secret |  | — | TypeSafe.ai API key. Strongly recommended to set via the `TYPESAFE_API_KEY` environment variable. |
| `providers.typesafe.api_key_env_var` | string |  | `TYPESAFE_API_KEY` | Environment variable holding the API key. type = "typesafe" (auto-detected from section name). |
| `providers.typesafe.base_url` | url |  | — | API root. Leave empty for `https://api.typesafe.ai` (`TYPESAFE_BASE_URL` is honoured when unset). |
| `providers.typesafe.default_model` | enum |  | `jev-latest` | Default model id or alias (`TYPESAFE_DEFAULT_MODEL` is honoured when unset). |
| `providers.typesafe.timeout` | integer |  | `30` | Seconds per HTTP operation. |
| `providers.typesafe.max_retries` | integer |  | `2` | In-provider retries for 408 / 429 / 5xx / 529, timeouts and connection errors. |
| `providers.typesafe.retry_backoff_initial` | float |  | `0.5` | First retry delay in seconds (doubles up to `retry_backoff_max`, with jitter). |
| `providers.typesafe.retry_backoff_max` | float |  | `5.0` | Maximum backoff delay in seconds. |
| `providers.typesafe.fallback_context_length` | integer |  | `65536` | Token budget reported when no model card matches (262144 with `long_context`). |
| `providers.typesafe.long_context` | boolean |  | `false` | Send `TypeSafe-Danger-Zone-Long-Context: true`: the request budget rises from 64k to 262k tokens. |

### `providers.typesafe.api_key`

TypeSafe.ai API key from https://console.typesafe.ai/settings/keys. Prefer `TYPESAFE_API_KEY` over a value in the file.

### `providers.typesafe.default_model`

Aliases move with releases (`jev-latest` / `jev-preview` → `jev-1.14.0` since 2026-10-14) and `/v1/systemone` responses echo the versioned id that answered. Pin the versioned id if you tuned confidence thresholds against it.

**Options:**

- `jev-latest`: stable alias (default)
- `jev-preview`: newest build alias (currently the same model)
- `jev-1.13.0`: Jev 1.13 (pinned version)

**Dynamic discovery** (`typesafe_decision_cards`): loads `model_type == "decision"` cards (and their aliases) from `model_cards/default_cards/typesafe/`.

### `providers.typesafe.timeout`

The official SDK defaults to 10 s; 30 s leaves room for large states near the 64k-token budget (32k for the state plus the single longest question).

### `providers.typesafe.max_retries`

Retries honour `Retry-After` (seconds or HTTP-date) and `retry-after-ms`; `0` disables retries. `429` (rate limit) and `529` (overloaded) are the statuses you will actually see.

## ⚡ Provider: FriendliAI

FriendliAI provider covering all three inference surfaces through one section: **Friendli Model APIs** (serverless, pay-per-token catalog), **Friendli Dedicated Endpoints** (your own GPU deployments; the `model` field is the endpoint ID), and **Friendli Container** (self-hosted Friendli Engine; `base_url` required). The chat endpoint is OpenAI-compatible plus Friendli extensions: `reasoning_effort` / `reasoning_budget` / `parse_reasoning` / `include_reasoning`, `chat_template_kwargs` (`enable_thinking`, `clear_thinking`), Friendli Engine sampling (`top_k`, `min_p`, `min_tokens`, `repetition_penalty`, `eos_token`, XTC), regex-constrained structured output, and an exact `/tokenize` endpoint. Transport is selectable via `backend`. Aliases: `friendliai`, `friendli_ai`. Install with `pip install namandu-llmcore[friendli]`. See [FriendliAI provider usage](Friendli_provider_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.friendli.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "friendli"` to use this provider under another table name. Aliases: `friendliai`, `friendli_ai`. |
| `providers.friendli.api_key` | secret |  | — | Friendli Personal API key (starts with `flp_`). Strongly recommended to set via `FRIENDLI_TOKEN` or `FRIENDLIAI_API_KEY`. Optional for `endpoint_type = "container"` without auth. |
| `providers.friendli.api_key_env_var` | string |  | `FRIENDLI_TOKEN` | Environment variable holding the API key. When unset the provider checks `FRIENDLI_TOKEN`, `FRIENDLIAI_API_KEY`, then `FRIENDLI_API_KEY`. |
| `providers.friendli.team_id` | secret |  | — | Team to run requests as, sent as the `X-Friendli-Team` header and used by the Suite billing reads. Falls back to `FRIENDLI_TEAM_ID` then `FRIENDLIAI_TEAM_ID`. |
| `providers.friendli.team_id_env_var` | string |  | `FRIENDLI_TEAM_ID` | Environment variable holding the Friendli team ID. |
| `providers.friendli.endpoint_type` | enum |  | `serverless` | Which Friendli surface to talk to: `serverless`, `dedicated`, or `container`. |
| `providers.friendli.backend` | enum |  | — | Transport: `openai` (default), `httpx`, or `sdk`. Empty auto-detects openai → httpx → sdk. |
| `providers.friendli.base_url` | url |  | — | Inference root. Empty uses the default for `endpoint_type`; **required** for `container`. |
| `providers.friendli.suite_base_url` | url |  | — | Friendli Suite API root for `get_team_cost()` / `get_team_usage()`. Empty uses `https://api.friendli.ai/v1`. |
| `providers.friendli.default_model` | string |  | `zai-org/GLM-5.3` | Catalog model ID (Model APIs) or endpoint ID (Dedicated Endpoints). |
| `providers.friendli.timeout` | integer |  | `300` | Seconds per HTTP operation. |
| `providers.friendli.reasoning_effort` | enum |  | — | Default effort tier: `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultracode`. Empty leaves the model default. |
| `providers.friendli.reasoning_budget` | integer |  | — | Default hard cap (tokens) on the chain of thought. |
| `providers.friendli.parse_reasoning` | boolean |  | `True` | Split reasoning out of `content` into `reasoning_content`. |
| `providers.friendli.include_reasoning` | boolean |  | — | With parsing on, include the parsed reasoning in the response. |
| `providers.friendli.enable_thinking` | boolean |  | — | Default `chat_template_kwargs.enable_thinking` for controllable reasoning models. |
| `providers.friendli.native_token_count` | boolean |  | `False` | Count tokens via the model's own tokenizer (`POST /tokenize`) instead of locally. |
| `providers.friendli.fallback_context_length` | integer |  | `131072` | Context window used when neither the live catalog nor a model card knows the model. |

### `providers.friendli.endpoint_type`

Selects the default `base_url` and determines what the `model` field means.

**Options:**

- `serverless`: Friendli Model APIs — the hosted catalog; `model` is a catalog ID (default)
- `dedicated`: Dedicated Endpoints — `model` is the **endpoint ID** (or `ENDPOINT_ID:ADAPTER_ROUTE` for Multi-LoRA)
- `container`: Friendli Container — self-hosted; `base_url` is required, the API key is optional

Embeddings (`create_embeddings`) and image generation (`generate_image`) are served by `dedicated` / `container` only. Audio transcription works on all three.

### `providers.friendli.backend`

**Options:**

- `openai`: the `openai` SDK pointed at the Friendli base URL (default)
- `httpx`: direct REST calls
- `sdk`: the official `friendli` SDK

The vendor SDK is ranked last on purpose: its generated response models ignore unknown fields, so `reasoning_content` and `reasoning` are silently dropped, and it has no `extra_body` escape hatch. The provider warns at startup when `backend = "sdk"` is combined with `parse_reasoning`.

### `providers.friendli.default_model`

Current Model APIs catalog: `zai-org/GLM-5.3`, `zai-org/GLM-5.3-Flash`, `zai-org/GLM-5.2`, `zai-org/GLM-5.1`, `google/gemma-4-31B-it`, `deepseek-ai/DeepSeek-V3.2`, `MiniMaxAI/MiniMax-M2.5`. The live list (with context, pricing and reasoning options) is at <https://friendli.ai/docs/guides/model-apis/pricing> and is mirrored into model cards by `python -m tools.cardctl generate friendli`.

### `providers.friendli.reasoning_effort`

The tiers a model accepts are advertised per-model in its `/models` entry (`reasoning_options`) and on its model card (`provider_extension.reasoning_effort_levels`); unsupported tiers are rejected by the API. Override per request with `chat_completion(reasoning_effort=...)`.

### `providers.friendli.native_token_count`

Exact, but one API request per count — and llmcore counts tokens on every turn for context budgeting. Model APIs rate limits are tier-based (tier 0 allows only a couple of requests per minute), so this stays off by default and a failed native count falls back locally. `provider.tokenize()` / `detokenize()` are available regardless.

## 🛰️ Provider: xAI

xAI, served by the OpenAI provider class with a vendor base URL. The provider is created only when the `[providers.xai]` table exists. `native_search=True` uses xAI's server-side search tools, which exist only on its Responses API; set `responses_api = "always"` to use them. The other keys of [Provider: OpenAI](#-provider-openai) apply here as well.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.xai.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `XAI_API_KEY`. |
| `providers.xai.base_url` | url |  | `https://api.x.ai/v1` | API root. When absent the provider manager injects `https://api.x.ai/v1`. |
| `providers.xai.default_model` | string |  | `grok-4.7` | Model used when a call names none. |
| `providers.xai.timeout` | integer |  | `120` | Request timeout in seconds. |
| `providers.xai.transport` | enum |  | `sdk` | `sdk` (the `openai` package) or `httpx` (direct REST). |
| `providers.xai.responses_api` | enum |  | `never` | `never` (Chat Completions), `always` (the vendor's `/responses`) or `auto`. |

## 🏎️ Provider: Groq

Groq, served by the OpenAI provider class with a vendor base URL. The provider is created only when the `[providers.groq]` table exists. Groq also serves Whisper transcription. The other keys of [Provider: OpenAI](#-provider-openai) apply here as well.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.groq.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `GROQ_API_KEY`. |
| `providers.groq.base_url` | url |  | `https://api.groq.com/openai/v1` | API root. When absent the provider manager injects `https://api.groq.com/openai/v1`. |
| `providers.groq.default_model` | string |  | `openai/gpt-oss-120b` | Model used when a call names none. |
| `providers.groq.timeout` | integer |  | `120` | Request timeout in seconds. |
| `providers.groq.transport` | enum |  | `sdk` | `sdk` (the `openai` package) or `httpx` (direct REST). |
| `providers.groq.responses_api` | enum |  | `never` | `never` (Chat Completions), `always` (the vendor's `/responses`) or `auto`. |

## 🤝 Provider: Together AI

Together AI, served by the OpenAI provider class with a vendor base URL. The provider is created only when the `[providers.together]` table exists. Use the `api.together.ai` host: `api.together.xyz` serves chat but not `/responses`. The other keys of [Provider: OpenAI](#-provider-openai) apply here as well.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.together.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `TOGETHER_API_KEY`. |
| `providers.together.base_url` | url |  | `https://api.together.ai/v1` | API root. When absent the provider manager injects `https://api.together.ai/v1`. |
| `providers.together.default_model` | string |  | `openai/gpt-oss-120b` | Model used when a call names none. |
| `providers.together.timeout` | integer |  | `120` | Request timeout in seconds. |
| `providers.together.transport` | enum |  | `sdk` | `sdk` (the `openai` package) or `httpx` (direct REST). |
| `providers.together.responses_api` | enum |  | `never` | `never` (Chat Completions), `always` (the vendor's `/responses`) or `auto`. |

## 🐋 Provider: DeepSeek

Native DeepSeek provider: Chat Completions with thinking mode, reasoning content and the beta endpoint, or DeepSeek's `/responses`.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.deepseek.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `DEEPSEEK_API_KEY`. |
| `providers.deepseek.api_key_env_var` | string |  | `DEEPSEEK_API_KEY` | Environment variable that holds the API key. Not listed in the default config. |
| `providers.deepseek.default_model` | string |  | `deepseek-flash` | Model used when a call names none. |
| `providers.deepseek.timeout` | integer |  | `300` | Request timeout in seconds. |
| `providers.deepseek.responses_api` | enum |  | `never` | `never` (Chat Completions) or `always` (DeepSeek's `/responses`). Any other value raises `ConfigError`. |
| `providers.deepseek.thinking` | enum |  | `enabled` | Default thinking mode: `enabled` or `disabled`. An invalid value is replaced by `enabled` with a warning. |
| `providers.deepseek.reasoning_effort` | enum |  | `high` | Default reasoning effort. DeepSeek accepts `low`, `high` and `max`; `minimal` is sent as `low`, `medium` and `xhigh` as `high`, `ultra` as `max`. An unknown value becomes `high`. |
| `providers.deepseek.base_url` | url |  | `https://api.deepseek.com` | API root of the stable endpoint. |
| `providers.deepseek.beta_base_url` | url |  | `https://api.deepseek.com/beta` | API root of the beta endpoint, used for chat prefix completion and strict tool schemas. |
| `providers.deepseek.tools_base_url` | url |  | `https://api.deepseek.com/v1/tools` | Root of DeepSeek's built-in tool endpoints. Not listed in the default config. |

## ✨ Provider: Z.ai (GLM)

Native provider for the Z.ai Open Platform (Zhipu AI): the GLM chat models, `embedding-3`, and the CogView, CogVideoX, GLM-TTS, GLM-ASR and GLM-OCR media models. Install with `pip install namandu-llmcore[zai]`.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.zai.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "zai"` to use this provider under another table name. Aliases: `glm`, `zhipu`, `zhipuai`, `bigmodel`. |
| `providers.zai.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `ZAI_API_KEY`, then `ZHIPUAI_API_KEY`. |
| `providers.zai.api_key_env_var` | string |  | `ZAI_API_KEY` | Environment variable that holds the API key. |
| `providers.zai.backend` | enum |  | *(unset)* | Transport: `sdk` (the `zai-sdk` package), `openai` (the `openai` package in compatibility mode) or `httpx` (direct REST). Unset or `auto` picks the first one installed, in that order. |
| `providers.zai.region` | enum |  | `overseas` | Endpoint used when `base_url` is unset: `overseas` is `https://api.z.ai/api/paas/v4`, `china` is `https://open.bigmodel.cn/api/paas/v4`. Keys are not interchangeable between the two. |
| `providers.zai.base_url` | url |  | *(unset)* | API root. Overrides the endpoint chosen by `region`. |
| `providers.zai.default_model` | string |  | `glm-5.3` | Chat model used when a call names none. |
| `providers.zai.default_embedding_model` | string |  | `embedding-3` | Model for `create_embeddings()`. |
| `providers.zai.default_image_model` | string |  | `cogview-4` | Model for image generation. |
| `providers.zai.default_tts_model` | string |  | `glm-tts` | Model for speech synthesis. |
| `providers.zai.default_stt_model` | string |  | `glm-asr-2512` | Model for transcription. |
| `providers.zai.default_ocr_model` | string |  | `glm-ocr` | Model for OCR. |
| `providers.zai.default_video_model` | string |  | `cogvideox-3` | Model for video generation. |
| `providers.zai.timeout` | integer |  | `300` | Request timeout in seconds. |
| `providers.zai.responses_api` | enum |  | `never` | `never` (Chat Completions) or `always` (`https://api.z.ai/api/v1/responses`). Any other value raises `ConfigError`. |
| `providers.zai.thinking` | enum |  | `enabled` | Default thinking mode: `enabled` or `disabled`. An invalid value is replaced by `enabled` with a warning. |
| `providers.zai.reasoning_effort` | enum |  | `high` | Default reasoning effort: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. An invalid value becomes `high`. The glm-5.3 family takes only `low`, `high` and `max`; other values move to the nearest. |
| `providers.zai.clear_thinking` | boolean |  | *(unset)* | `false` keeps earlier turns' reasoning in context (preserved thinking). Unset leaves the API default. |

## 🌙 Provider: Kimi (Moonshot AI)

Native provider for the Kimi Open Platform (Moonshot AI). The table name `moonshot` is an alias. Keys issued for `api.moonshot.ai`, `api.moonshot.cn` and Kimi Code are not interchangeable.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.kimi.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `MOONSHOT_API_KEY` (`KIMI_API_KEY` for a Kimi Code base URL). |
| `providers.kimi.api_key_env_var` | string |  | `MOONSHOT_API_KEY` | Environment variable that holds the API key. The default is `KIMI_API_KEY` for the HTTPS `api.kimi.com` origin on port 443. Unconfigured routes use Moonshot's endpoint and key. |
| `providers.kimi.default_model` | string |  | `kimi-k3.1-pro` | Model used when a call names none. |
| `providers.kimi.timeout` | integer |  | `300` | Request timeout in seconds. |
| `providers.kimi.responses_api` | enum |  | `never` | `never` (Chat Completions) or `always` (Moonshot's `/v1/responses`). Any other value raises `ConfigError`. |
| `providers.kimi.thinking` | enum |  | `enabled` | Default thinking mode for kimi-k2.6 and kimi-k2.7-code: `enabled` or `disabled`. An invalid value is replaced by `enabled`. Not used by the K3 models. |
| `providers.kimi.thinking_keep` | enum |  | *(unset)* | Preserved thinking for kimi-k2.6: `all`, or unset. Any other value is ignored with a warning. |
| `providers.kimi.base_url` | url |  | `https://api.moonshot.ai/v1` | API root. China platform: `https://api.moonshot.cn/v1`. Kimi Code: `https://api.kimi.com/coding/v1`. |

## 🤗 Provider: Hugging Face

Hugging Face Inference Providers router for chat, plus media (image generation, transcription, speech) on the router or on your own dedicated Inference Endpoints. Requires the `huggingface_hub` package. Scalar keys must come before the `[providers.huggingface.media_models]` and `[providers.huggingface.endpoints]` sub-tables in the file. Guide: [HuggingFace_media_usage.md](HuggingFace_media_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.huggingface.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "huggingface"` to use this provider under another table name. |
| `providers.huggingface.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`. |
| `providers.huggingface.api_key_env_var` | string |  | `HF_TOKEN` | Environment variable that holds the token. |
| `providers.huggingface.default_model` | string |  | `openai/gpt-oss-120b` | Chat model used when a call names none. Append `:fastest`, `:cheapest`, `:preferred` or `:<provider>` to choose the route. |
| `providers.huggingface.timeout` | integer |  | `120` | Request timeout in seconds. |
| `providers.huggingface.provider` | string |  | *(unset)* | Pin one inference provider served by the router, for example `cerebras`. Unset lets the router choose. |
| `providers.huggingface.bill_to` | string |  | *(unset)* | Hugging Face organization billed for usage. Unset bills the token's own account. |
| `providers.huggingface.media_backend` | enum |  | `auto` | Transport for media calls: `auto` (the SDK for router traffic, direct HTTP for dedicated endpoints and binary-input tasks such as transcription), `sdk` or `httpx`. Any other value behaves as `auto`. |
| `providers.huggingface.media_models` | table |  | `{}` | Media model per capability on the shared router. Keys: `image_generate`, `asr`, `tts`. Entries are merged over the built-in defaults listed below. |
| `providers.huggingface.media_models.image_generate` | string |  | `black-forest-labs/FLUX.1-schnell` | Image generation model. |
| `providers.huggingface.media_models.asr` | string |  | `openai/whisper-large-v3-turbo` | Transcription model. |
| `providers.huggingface.media_models.tts` | string |  | `hexgrad/Kokoro-82M` | Speech synthesis model. |
| `providers.huggingface.endpoints` | table |  | `{}` | Dedicated Inference Endpoint URL per capability. A capability listed here is sent to that URL as given, over direct HTTP, with no provider routing and no model id in the path. |
| `providers.huggingface.endpoints.asr` | url |  | *(unset)* | Example entry: the endpoint URL used for transcription. Any media capability name can be a key. |

## 🌊 Provider: DeepInfra

DeepInfra serverless inference behind an OpenAI-compatible API: chat, vision, tools, structured output, embeddings, image generation, speech synthesis and transcription. Built on the OpenAI provider class; `responses_api = "always"` uses DeepInfra's stateless `/v1/openai/responses`.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.deepinfra.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "deepinfra"` to use this provider under another table name. |
| `providers.deepinfra.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `DEEPINFRA_TOKEN`, then `DEEPINFRA_API_KEY`. |
| `providers.deepinfra.api_key_env_var` | string |  | `DEEPINFRA_TOKEN` | Environment variable that holds the API key. |
| `providers.deepinfra.default_model` | string |  | `deepseek-ai/DeepSeek-V4-Flash` | Chat model used when a call names none. `MODEL_NAME:VERSION` and `deploy_id:DEPLOY_ID` are accepted. |
| `providers.deepinfra.base_url` | url |  | `https://api.deepinfra.com/v1/openai` | OpenAI-compatible API root. The audio root (`/v1/audio/*`) is derived by removing the trailing `/openai`. |
| `providers.deepinfra.timeout` | integer |  | `120` | Request timeout in seconds. When the key is absent the provider uses 60. |
| `providers.deepinfra.default_context_length` | integer |  | `32768` | Context length for a model with no model card and no live catalogue entry. |
| `providers.deepinfra.responses_api` | enum |  | `never` | `never` (Chat Completions), `always` (`/v1/openai/responses`) or `auto`. |

## 🖥️ Provider: gpu.ai

gpu.ai serverless inference (chat and embeddings) behind an OpenAI-compatible API. Built on the OpenAI provider class. The default config declares the `[providers.gpuai]` table with no keys; the table's presence is what creates the provider, and it loads only when an API key resolves. `max_tokens` includes reasoning tokens: a budget below about 256 can return empty content on reasoning models. Guide: [GpuAI_provider_usage.md](GpuAI_provider_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.gpuai` | table |  | `{}` | The provider table itself. It is declared empty in the default config so that the provider exists; every key below is optional. |
| `providers.gpuai.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "gpuai"` to use this provider under another table name. |
| `providers.gpuai.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `GPUAI_API_KEY`, then `GPU_AI_API_KEY`. |
| `providers.gpuai.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the API key. Not listed in the default config. |
| `providers.gpuai.base_url` | url |  | `https://api.gpu.ai/v1` | API root, including `/v1`. |
| `providers.gpuai.default_model` | string |  | `gpuai/qwen3.8-flash` | Chat model used when a call names none. |
| `providers.gpuai.default_context_length` | integer |  | `32768` | Context length used when neither the live catalogue nor a model card states one. |
| `providers.gpuai.timeout` | integer |  | `60` | Request timeout in seconds. The fallback is the OpenAI provider's 60, not the 120 shown in the default config's comment. |
| `providers.gpuai.max_retries` | integer |  | `2` | Retries performed by the SDK client. The fallback is the OpenAI provider's 2, not the 3 shown in the default config's comment. |
| `providers.gpuai.responses_api` | enum |  | `never` | Always `never`: gpu.ai has no `/v1/responses`, and any other value is replaced with a warning. |

## 🎬 Provider: fal.ai

fal.ai model marketplace for generative media, used through `llm.media`. Media only: `chat_completion()` raises. Every request is queued, so every capability returns a job handle. Model ids are endpoint paths. Install with `pip install namandu-llmcore[fal]`. The table name `fal_ai` is an alias. Guide: [Fal_provider_usage.md](Fal_provider_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.fal.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "fal"` to use this provider under another table name. Aliases: `fal_ai`. |
| `providers.fal.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `FAL_KEY`, then `FAL_API_KEY`. |
| `providers.fal.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the API key, tried before `FAL_KEY` and `FAL_API_KEY`. |
| `providers.fal.backend` | enum |  | *(unset)* | Transport: `httpx` (direct REST) or `sdk` (the `fal-client` package). Unset or `auto` prefers `httpx`; an unknown or unavailable value falls back with a warning. |
| `providers.fal.timeout` | integer |  | `300` | Timeout in seconds for each HTTP request, including each status poll. |
| `providers.fal.webhook_url` | url |  | *(unset)* | Static callback URL registered with each submission. A per-job URL issued by llmcore's webhook receiver (`media.jobs.webhook_base_url`) takes precedence when there is one. |
| `providers.fal.base_url` | url |  | `https://queue.fal.run` | Queue API root. |
| `providers.fal.default_model` | string |  | *(unset)* | Model reported as the provider default. Unset uses the `image_generate` entry. Not listed in the default config. |
| `providers.fal.models` | table |  | `{}` | fal endpoint path per capability, merged over the built-in defaults listed below. Keys: `image_generate`, `image_edit`, `image_upscale`, `video_generate`, `video_interpolate`, `sfx`, `music`, `tts`, `asr`. A call can still pass `model=`. |
| `providers.fal.models.image_generate` | string |  | `fal-ai/flux/schnell` | Image generation endpoint. |
| `providers.fal.models.image_edit` | string |  | `fal-ai/flux-pro/kontext` | Image editing endpoint. |
| `providers.fal.models.image_upscale` | string |  | `fal-ai/clarity-upscaler` | Image upscaling endpoint. |
| `providers.fal.models.video_generate` | string |  | `fal-ai/minimax/hailuo-2.3/standard/text-to-video` | Video generation endpoint. Passing a first frame switches to the matching `image-to-video` path. |
| `providers.fal.models.video_interpolate` | string |  | `fal-ai/film` | Frame interpolation endpoint. |
| `providers.fal.models.sfx` | string |  | `fal-ai/mmaudio-v2` | Sound effects endpoint. |
| `providers.fal.models.music` | string |  | `fal-ai/stable-audio` | Music generation endpoint. |
| `providers.fal.models.tts` | string |  | `fal-ai/kokoro/american-english` | Speech synthesis endpoint. |
| `providers.fal.models.asr` | string |  | `fal-ai/whisper` | Transcription endpoint. |

## 🎞️ Provider: Higgsfield

Higgsfield image and video generation (Soul, Kling, Hailuo), used through `llm.media`. The credential is a pair: the API expects `Key <key-id>:<key-secret>`. Install with `pip install namandu-llmcore[higgsfield]`.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.higgsfield.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "higgsfield"` to use this provider under another table name. |
| `providers.higgsfield.api_key` | secret |  | *(unset)* | Credential in the joined `<key-id>:<key-secret>` form. Resolution order: this key, `api_key_id` plus `api_key_secret`, `api_key_env_var`, then `HIGGSFIELD_API_KEY`, then `HIGGSFIELD_KEY`. A value without `:` is accepted with a warning and rejected by the API. |
| `providers.higgsfield.api_key_id` | secret |  | *(unset)* | Key id, when the two halves are stored separately. Used only together with `api_key_secret`. |
| `providers.higgsfield.api_key_secret` | secret |  | *(unset)* | Key secret, when the two halves are stored separately. Used only together with `api_key_id`. |
| `providers.higgsfield.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the joined credential, tried before the two default names. Not listed in the default config. |
| `providers.higgsfield.backend` | enum |  | *(unset)* | Transport: `httpx` (direct REST) or `sdk` (the `higgsfield-client` package). Unset or `auto` prefers `httpx`; an unknown or unavailable value falls back with a warning. |
| `providers.higgsfield.timeout` | integer |  | `300` | Timeout in seconds for each HTTP request. |
| `providers.higgsfield.webhook_url` | url |  | *(unset)* | Static callback URL. A per-job URL issued by llmcore's webhook receiver (`media.jobs.webhook_base_url`) takes precedence when there is one. |
| `providers.higgsfield.base_url` | url |  | `https://api.higgsfield.ai` | API root. Not listed in the default config. |
| `providers.higgsfield.default_model` | string |  | *(unset)* | Model reported as the provider default. Unset uses the `image_generate` entry. Not listed in the default config. |
| `providers.higgsfield.models` | table |  | `{}` | Higgsfield model path per capability, merged over the built-in defaults listed below. Keys: `image_generate`, `video_generate`. A call can still pass `model=`. |
| `providers.higgsfield.models.image_generate` | string |  | `higgsfield-ai/soul/standard` | Image generation model path. |
| `providers.higgsfield.models.video_generate` | string |  | `minimax/hailuo-2.3/standard/text-to-video` | Video generation model path. Passing a first frame switches to the matching `image-to-video` path. |

## 🔁 Provider: Replicate

Replicate predictions for generative media, used through `llm.media`. One adapter serves the whole catalogue. Model references are `owner/name` or `owner/name:version`. Install with `pip install namandu-llmcore[replicate]`. Guide: [Replicate_provider_usage.md](Replicate_provider_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.replicate.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "replicate"` to use this provider under another table name. |
| `providers.replicate.api_key` | secret |  | *(unset)* | API token. Resolution order: this key, `api_key_env_var`, then `REPLICATE_API_TOKEN`, then `REPLICATE_API_KEY`. Not listed in the default config. |
| `providers.replicate.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the token, tried before the two default names. |
| `providers.replicate.backend` | enum |  | *(unset)* | Transport: `httpx` (direct REST) or `sdk` (the `replicate` package). Unset or `auto` prefers `httpx`; an unknown or unavailable value falls back with a warning. |
| `providers.replicate.timeout` | integer |  | `300` | Timeout in seconds for each HTTP request, including each status poll. |
| `providers.replicate.use_schema` | boolean |  | `true` | Map portable arguments (`prompt`, `image`, `audio`, `n`) onto each model's own input names, read from its published OpenAPI schema. `false` sends the portable names as given. |
| `providers.replicate.cancel_after` | string |  | *(unset)* | Maximum runtime per prediction, sent as the `Cancel-After` header: `30s`, `5m`, `1h30m` or a number of seconds, minimum 5 seconds. `httpx` backend only. Per call: `cancel_after=`. |
| `providers.replicate.base_url` | url |  | `https://api.replicate.com` | API root. Not listed in the default config. |
| `providers.replicate.default_model` | string |  | *(unset)* | Model reported as the provider default. Unset uses the `image_generate` entry. Not listed in the default config. |
| `providers.replicate.models` | table |  | `{}` | Replicate model reference per capability, merged over the built-in defaults listed below. Keys: `image_generate`, `image_edit`, `image_upscale`, `video_generate`, `asr`, `tts`, `music`. A call can still pass `model=`. |
| `providers.replicate.models.image_generate` | string |  | `black-forest-labs/flux-schnell` | Image generation model. |
| `providers.replicate.models.image_edit` | string |  | `black-forest-labs/flux-kontext-pro` | Image editing model. |
| `providers.replicate.models.image_upscale` | string |  | `nightmareai/real-esrgan` | Image upscaling model. |
| `providers.replicate.models.video_generate` | string |  | `minimax/hailuo-2.3` | Video generation model. |
| `providers.replicate.models.asr` | string |  | `openai/whisper` | Transcription model. |
| `providers.replicate.models.tts` | string |  | `jaaari/kokoro-82m` | Speech synthesis model. |
| `providers.replicate.models.music` | string |  | `meta/musicgen` | Music generation model. |

## 🔊 Provider: ElevenLabs

ElevenLabs voice and audio through `llm.media`: speech synthesis (batch and streaming), transcription, sound effects, music and voice design. Install with `pip install namandu-llmcore[elevenlabs]`. The table name `eleven_labs` is an alias. Guide: [ElevenLabs_provider_usage.md](ElevenLabs_provider_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.elevenlabs.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "elevenlabs"` to use this provider under another table name. Aliases: `eleven_labs`. |
| `providers.elevenlabs.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `ELEVENLABS_API_KEY`, then `ELEVEN_API_KEY`. |
| `providers.elevenlabs.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the API key, tried before the two default names. |
| `providers.elevenlabs.backend` | enum |  | *(unset)* | Transport: `httpx` (direct REST) or `sdk` (the `elevenlabs` package). Unset or `auto` prefers `httpx`; an unknown or unavailable value falls back with a warning. |
| `providers.elevenlabs.timeout` | integer |  | `120` | Request timeout in seconds. |
| `providers.elevenlabs.voice_id` | string |  | `EXAVITQu4vr4xnSDxMaL` | Default voice for speech synthesis. The default is the premade voice "Sarah". |
| `providers.elevenlabs.output_format` | string |  | `mp3_44100_128` | Audio encoding for every capability that returns audio, for example `mp3_44100_128`, `pcm_24000`, `opus_48000_128`, `ulaw_8000`. |
| `providers.elevenlabs.resolve_consent` | boolean |  | `true` | Attach the voice's consent metadata (category, ownership, verification state) to synthesized audio. One cached lookup per voice. |
| `providers.elevenlabs.base_url` | url |  | `https://api.elevenlabs.io` | API root. Not listed in the default config. |
| `providers.elevenlabs.default_model` | string |  | *(unset)* | Model reported as the provider default. Unset uses the `tts` entry. Not listed in the default config. |
| `providers.elevenlabs.models` | table |  | `{}` | ElevenLabs model id per capability, merged over the built-in defaults listed below. Keys: `tts`, `tts_stream`, `asr`, `asr_stream`, `sfx`, `music`, `voice_design`. A call can still pass `model=`. |
| `providers.elevenlabs.models.tts` | string |  | `eleven_v4` | Speech synthesis model. |
| `providers.elevenlabs.models.tts_stream` | string |  | `eleven_v4_turbo` | Streaming speech synthesis model. |
| `providers.elevenlabs.models.asr` | string |  | `scribe_v3` | Transcription model. |
| `providers.elevenlabs.models.asr_stream` | string |  | `scribe_v2_realtime` | Realtime transcription model (WebSocket). |
| `providers.elevenlabs.models.sfx` | string |  | `eleven_text_to_sound_v3` | Sound effects model. |
| `providers.elevenlabs.models.music` | string |  | `music_v2_5` | Music generation model. |
| `providers.elevenlabs.models.voice_design` | string |  | `eleven_ttv_v3` | Voice design model. |

## 🎙️ Provider: Deepgram

Deepgram speech provider: transcription (batch and streaming), Flux conversational transcription, speech synthesis (batch and streaming) and the Voice Agent. Not a chat provider: `chat_completion()` is unsupported. Install with `pip install namandu-llmcore[deepgram]`. This table holds connection settings and default models; the `stt`, `flux`, `tts` and `agent` sub-tables are described in the sections that follow. Guide: [Deepgram_provider_usage.md](Deepgram_provider_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.deepgram.type` | string |  | *(unset)* | Provider class for this table. Detected from the table name; set `type = "deepgram"` to use this provider under another table name. |
| `providers.deepgram.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `DEEPGRAM_API_KEY`. |
| `providers.deepgram.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the API key, tried before `DEEPGRAM_API_KEY`. |
| `providers.deepgram.access_token` | secret |  | *(unset)* | Bearer access token. When set it is sent in addition to any API key and takes precedence. The provider needs either an API key or an access token. |
| `providers.deepgram.session_id` | string |  | *(unset)* | Value sent as the `x-deepgram-session-id` header. Unset lets the SDK generate one. |
| `providers.deepgram.backend` | enum |  | `sdk` | Transport: `sdk` (the `deepgram-sdk` package) or `httpx` (direct REST for batch transcription, batch speech and model listing). An unknown value, or `httpx` without the `httpx` package, uses `sdk`. Not listed in the default config. |
| `providers.deepgram.timeout` | integer |  | `60` | Request timeout in seconds. |
| `providers.deepgram.max_retries` | integer |  | `2` | Retries performed by the SDK client. |
| `providers.deepgram.mip_opt_out` | boolean |  | `false` | Default for opting requests out of Deepgram's Model Improvement Program. A call can override it. |
| `providers.deepgram.fallback_context_length` | integer |  | `2000` | Value returned by `get_max_context_length()`. Deepgram has no token context window; the default is the REST text-to-speech input limit in characters. |
| `providers.deepgram.base_url` | url |  | *(unset)* | REST root override. Unset uses `https://api.deepgram.com`. |
| `providers.deepgram.ws_url` | string |  | *(unset)* | WebSocket root override for streaming transcription and speech. Unset uses `wss://api.deepgram.com`. |
| `providers.deepgram.agent_ws_url` | string |  | *(unset)* | Voice Agent WebSocket root override. Unset uses `wss://agent.deepgram.com`. |
| `providers.deepgram.agent_rest_url` | url |  | *(unset)* | Voice Agent configuration REST root override. Unset uses `https://agent.deepgram.com`. |
| `providers.deepgram.default_stt_model` | string |  | `nova-3` | Transcription model when neither the call nor `stt.model` names one. |
| `providers.deepgram.default_flux_model` | string |  | `flux-general-en` | Flux transcription model when neither the call nor `flux.model` names one. |
| `providers.deepgram.default_tts_model` | string |  | `aura-2-thalia-en` | Speech model when neither the call nor `tts.model` names one. The voice is part of the model id. |

## 🎙️ Provider: Deepgram — transcription defaults

Defaults merged into every transcription request: `[providers.deepgram.stt]` for batch and streaming, `[providers.deepgram.stt.streaming]` for streaming only, `[providers.deepgram.flux]` for Flux. A call argument overrides the value here. Keys that the target API does not accept are dropped before the request is sent. Any other parameter Deepgram's listen API accepts (for example `diarize_model`, `utt_split`, `language_hint`, `callback`) can be set in the same tables.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.deepgram.stt.model` | string |  | `nova-3` | Transcription model. |
| `providers.deepgram.stt.language` | string |  | `en` | Language code. `multi` enables multilingual code-switching on nova-3. |
| `providers.deepgram.stt.smart_format` | boolean |  | `true` | Apply Deepgram smart formatting. |
| `providers.deepgram.stt.punctuate` | boolean |  | `true` | Add punctuation and capitalisation. |
| `providers.deepgram.stt.diarize` | boolean |  | *(unset)* | Label speakers. |
| `providers.deepgram.stt.numerals` | boolean |  | *(unset)* | Write numbers as digits. |
| `providers.deepgram.stt.paragraphs` | boolean |  | *(unset)* | Split the transcript into paragraphs. Batch only. |
| `providers.deepgram.stt.utterances` | boolean |  | *(unset)* | Return utterance segments. Batch only. |
| `providers.deepgram.stt.profanity_filter` | boolean |  | *(unset)* | Mask profanity. |
| `providers.deepgram.stt.filler_words` | boolean |  | *(unset)* | Keep filler words such as "uh". Batch only. |
| `providers.deepgram.stt.measurements` | boolean |  | *(unset)* | Abbreviate spoken measurements. Batch only. |
| `providers.deepgram.stt.dictation` | boolean |  | *(unset)* | Convert spoken punctuation commands. |
| `providers.deepgram.stt.detect_entities` | boolean |  | *(unset)* | Detect entities. |
| `providers.deepgram.stt.detect_language` | boolean |  | *(unset)* | Detect the spoken language. Batch only. |
| `providers.deepgram.stt.redact` | list[string] |  | *(unset)* | Redaction categories, for example `["pci", "ssn"]`. |
| `providers.deepgram.stt.keyterm` | list[string] |  | *(unset)* | Key terms to boost (nova-3 keyterm prompting). |
| `providers.deepgram.stt.keywords` | list[string] |  | *(unset)* | Legacy keyword boosting, `term:intensifier`, for example `["KubeCon:2"]`. |
| `providers.deepgram.stt.replace` | list[string] |  | *(unset)* | Find-and-replace pairs, `find:replace`. |
| `providers.deepgram.stt.search` | list[string] |  | *(unset)* | Terms to search for in the audio. |
| `providers.deepgram.stt.language_hint` | list[string] |  | *(unset)* | Languages to expect when `language = "multi"`, for example `["pt", "es"]`. |
| `providers.deepgram.stt.encoding` | string |  | *(unset)* | Audio encoding, for example `linear16`. Required when sending raw audio without a container. |
| `providers.deepgram.stt.sample_rate` | integer |  | *(unset)* | Sample rate of raw audio in Hz. For batch requests it is sent only with `backend = "httpx"`. |
| `providers.deepgram.stt.channels` | integer |  | *(unset)* | Channel count of raw audio. For batch requests it is sent only with `backend = "httpx"`. |
| `providers.deepgram.stt.multichannel` | boolean |  | *(unset)* | Transcribe each channel separately. |
| `providers.deepgram.stt.version` | string |  | *(unset)* | Model version to pin, for example `latest`. |
| `providers.deepgram.stt.tag` | list[string] |  | *(unset)* | Tags attached to the request for usage reporting. |
| `providers.deepgram.stt.summarize` | string |  | *(unset)* | Summarisation version, for example `v2`. Batch only. |
| `providers.deepgram.stt.topics` | boolean |  | *(unset)* | Detect topics. Batch only. |
| `providers.deepgram.stt.intents` | boolean |  | *(unset)* | Detect intents. Batch only. |
| `providers.deepgram.stt.sentiment` | boolean |  | *(unset)* | Analyse sentiment. Batch only. |
| `providers.deepgram.stt.custom_topic` | list[string] |  | *(unset)* | Custom topics to detect. Batch only. |
| `providers.deepgram.stt.custom_topic_mode` | string |  | *(unset)* | How custom topics combine with detected ones, for example `extended`. Batch only. |
| `providers.deepgram.stt.custom_intent` | list[string] |  | *(unset)* | Custom intents to detect. Batch only. |
| `providers.deepgram.stt.custom_intent_mode` | string |  | *(unset)* | How custom intents combine with detected ones, for example `extended`. Batch only. |
| `providers.deepgram.stt.streaming.interim_results` | boolean |  | `true` | Send interim transcripts while a streaming session is open. |
| `providers.deepgram.stt.streaming.vad_events` | boolean |  | `true` | Send voice-activity events. |
| `providers.deepgram.stt.streaming.endpointing` | integer or `false` |  | *(unset)* | Milliseconds of silence that end an utterance, or `false` to disable endpointing. |
| `providers.deepgram.stt.streaming.utterance_end_ms` | integer |  | *(unset)* | Milliseconds of silence after which an `UtteranceEnd` message is sent. |
| `providers.deepgram.stt.streaming.keepalive_interval` | float |  | `8.0` | Seconds between `KeepAlive` frames that hold the socket open during silence. `0` or `false` disables them. A call can pass `keepalive_interval=`. |
| `providers.deepgram.stt.streaming.finalize_on_close` | boolean |  | `true` | **Not applied.** The provider does not read this key. Sending `Finalize` before the socket closes is controlled by the call argument `finalize_on_close`, which defaults to `true`. |
| `providers.deepgram.flux.model` | string |  | `flux-general-en` | Flux transcription model. |
| `providers.deepgram.flux.encoding` | string |  | *(unset)* | Audio encoding, for example `linear16`. |
| `providers.deepgram.flux.sample_rate` | integer |  | *(unset)* | Sample rate in Hz. |
| `providers.deepgram.flux.eot_threshold` | float |  | *(unset)* | End-of-turn confidence threshold, for example `0.7`. |
| `providers.deepgram.flux.eager_eot_threshold` | float |  | *(unset)* | Eager (early) end-of-turn threshold, for example `0.3`. |
| `providers.deepgram.flux.eot_timeout_ms` | integer |  | *(unset)* | Milliseconds after which a turn is ended regardless of confidence. |
| `providers.deepgram.flux.keyterm` | list[string] |  | *(unset)* | Key terms to boost. |
| `providers.deepgram.flux.language_hint` | string |  | *(unset)* | Language to expect, for example `en`. |
| `providers.deepgram.flux.keepalive_interval` | float |  | `8.0` | **Not applied.** Flux has no `KeepAlive` frame; the provider drops this value. |

## 🎙️ Provider: Deepgram — speech defaults

Defaults merged into every speech synthesis request: `[providers.deepgram.tts]` for batch and streaming, `[providers.deepgram.tts.streaming]` for streaming only. A call argument overrides the value here. The streaming API accepts only `model`, `encoding`, `sample_rate` and `speed`; the other keys apply to batch requests.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.deepgram.tts.model` | string |  | `aura-2-thalia-en` | Speech model. The voice is part of the model id. Flux voices (`flux-<voice>-<lang>`) use `/v2/speak`. |
| `providers.deepgram.tts.encoding` | enum |  | `mp3` | Audio encoding: `linear16`, `mp3`, `opus`, `flac`, `aac`, `mulaw` or `alaw`. |
| `providers.deepgram.tts.container` | string |  | *(unset)* | Container format, for example `none` or `wav`. Batch only. |
| `providers.deepgram.tts.sample_rate` | integer |  | *(unset)* | Output sample rate in Hz, for example `24000`. |
| `providers.deepgram.tts.bit_rate` | integer |  | *(unset)* | Output bit rate in bits per second, for example `48000`. Batch only. |
| `providers.deepgram.tts.speed` | float |  | *(unset)* | Speaking rate multiplier, for example `1.0`. |
| `providers.deepgram.tts.tag` | list[string] |  | *(unset)* | Tags attached to the request for usage reporting. Batch only. |
| `providers.deepgram.tts.streaming.flush_on_close` | boolean |  | `true` | **Not applied.** The provider does not read this key. |

## 🎙️ Provider: Deepgram — Voice Agent

Defaults for the Voice Agent `Settings` message sent by `open_voice_agent()`. The whole `[providers.deepgram.agent]` table is copied into that message: `audio` stays at the top level, as do `flags`, `tags`, `experimental` and `mip_opt_out`; every other key is placed under the message's `agent` object. Any field of Deepgram's Settings schema can therefore be set here, including `think.prompt`, `think.functions` and `think.endpoint`. No system prompt is set by default.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `providers.deepgram.agent.greeting` | string |  | *(unset)* | First sentence the agent speaks. |
| `providers.deepgram.agent.experimental` | boolean |  | *(unset)* | Sent as the top-level `experimental` flag. |
| `providers.deepgram.agent.keepalive_interval` | float |  | `8.0` | **Not applied.** The provider runs no keep-alive loop for the agent socket; the value is only copied into the Settings message, where Deepgram does not define it. |
| `providers.deepgram.agent.audio.input.encoding` | string |  | `linear16` | Encoding of the audio sent to the agent. |
| `providers.deepgram.agent.audio.input.sample_rate` | integer |  | `24000` | Sample rate in Hz of the audio sent to the agent. |
| `providers.deepgram.agent.audio.output.encoding` | string |  | `linear16` | Encoding of the audio the agent returns. |
| `providers.deepgram.agent.audio.output.sample_rate` | integer |  | `24000` | Sample rate in Hz of the audio the agent returns. |
| `providers.deepgram.agent.audio.output.container` | string |  | *(unset)* | Container of the returned audio, for example `none`. |
| `providers.deepgram.agent.listen.provider.type` | string |  | `deepgram` | Provider of the transcription leg. |
| `providers.deepgram.agent.listen.provider.model` | string |  | `nova-3` | Model of the transcription leg. |
| `providers.deepgram.agent.listen.provider.keyterms` | list[string] |  | *(unset)* | Key terms to boost in the transcription leg. |
| `providers.deepgram.agent.think.provider.type` | string |  | `open_ai` | Provider of the LLM leg, for example `open_ai`, `anthropic`, `groq` or `deepgram`. |
| `providers.deepgram.agent.think.provider.model` | string |  | `gpt-4o-mini` | Model of the LLM leg. |
| `providers.deepgram.agent.think.provider.temperature` | float |  | *(unset)* | Sampling temperature of the LLM leg. |
| `providers.deepgram.agent.think.endpoint.url` | url |  | *(unset)* | Chat completions URL of your own LLM endpoint, for a bring-your-own LLM leg. |
| `providers.deepgram.agent.think.endpoint.headers` | table |  | *(unset)* | Headers sent to your own LLM endpoint, for example an `authorization` header. |
| `providers.deepgram.agent.speak.provider.type` | string |  | `deepgram` | Provider of the speech leg. |
| `providers.deepgram.agent.speak.provider.model` | string |  | `aura-2-thalia-en` | Model of the speech leg. |

## 🖼️ Media

Routing, artifact handling and job policy for `llm.media`. Media providers are not configured here: every configured `[providers.<name>]` instance that implements a media capability is used, with its own credential. The whole table is optional; without it `llm.media` uses the defaults below.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `media.artifact_materialize` | enum |  | `on_expiry` | When a remote artifact is downloaded into the local store: `on_expiry` (only artifacts whose URL carries an expiry), `always` or `never`. An unknown value is treated as `on_expiry` with a warning. |
| `media.artifact_path` | path |  | `~/.llmcore/media` | Directory of the content-addressed store for downloaded artifacts. |
| `media.routing` | table |  | `{}` | Provider preference order per capability: capability name to a list of provider names (a single name is accepted). Declared empty in the default config. An entry replaces the built-in order of that capability, shown in the rows below; unknown capability names are ignored. |
| `media.routing.tts` | list[string] |  | `["elevenlabs", "openai", "deepgram", "zai", "mistral", "deepinfra"]` | Speech synthesis. |
| `media.routing.tts_stream` | list[string] |  | `["elevenlabs", "deepgram", "openai"]` | Streaming speech synthesis. |
| `media.routing.asr` | list[string] |  | `["deepgram", "openai", "elevenlabs", "mistral", "zai", "friendli"]` | Transcription. |
| `media.routing.asr_stream` | list[string] |  | `["deepgram", "openai", "elevenlabs"]` | Streaming transcription. |
| `media.routing.voice_agent` | list[string] |  | `["deepgram", "openai"]` | Realtime voice agent sessions. |
| `media.routing.music` | list[string] |  | `["elevenlabs", "fal", "replicate"]` | Music generation. |
| `media.routing.sfx` | list[string] |  | `["elevenlabs", "fal", "replicate"]` | Sound effects. |
| `media.routing.image_generate` | list[string] |  | `["openai", "gemini", "fal", "zai", "replicate", "deepinfra"]` | Image generation. |
| `media.routing.image_edit` | list[string] |  | `["openai", "gemini", "bfl", "fal"]` | Image editing. |
| `media.routing.image_upscale` | list[string] |  | `["fal", "replicate", "luma"]` | Image upscaling. |
| `media.routing.ocr` | list[string] |  | `["mistral", "zai", "gemini"]` | OCR. |
| `media.routing.video_generate` | list[string] |  | `["gemini", "fal", "replicate", "luma", "zai"]` | Video generation. |
| `media.routing.video_edit` | list[string] |  | `["luma", "fal", "replicate"]` | Video editing. |
| `media.routing.video_interpolate` | list[string] |  | `["fal", "replicate"]` | Frame interpolation. |
| `media.jobs.poll_initial_seconds` | float |  | `2` | First wait after a job is submitted, in seconds. |
| `media.jobs.poll_max_seconds` | float |  | `30` | Ceiling of the exponential poll backoff, in seconds. Raised to `poll_initial_seconds` if set lower. |
| `media.jobs.job_timeout_seconds` | float |  | `1800` | Default time budget of `llm.media.wait(job)`, in seconds. A timeout does not cancel the job; the handle can be waited on again. |
| `media.jobs.webhook_base_url` | url |  | `""` | Public base URL where vendors can POST job callbacks. Empty means polling only. A callback only shortens the wait; `llm.media.wait()` keeps polling alongside it. Mount the receiver with `llmcore.media.create_webhook_app()`. |
| `media.jobs.webhook_secret` | secret |  | *(unset)* | HMAC key for the single-use callback tokens. Unset generates one per process, so tokens do not survive a restart. |

### `media.routing`

A call is served by the first match of: the `provider=` argument; the configured provider whose model cards list the `model=` argument; the first name in the capability's order that is configured and supports it; then any other configured provider that supports it, in alphabetical order.

The capabilities `voice_design`, `image_variate`, `video_reframe`, `video_upscale` and `video_extend` have no built-in order; they can be given one here.

```toml
[media.routing]
tts = ["elevenlabs", "openai", "deepgram"]
video_generate = ["gemini", "fal", "replicate"]
```

## ☁️ Remote GPU Runtimes

Provision remote compute, serve an open-weights model on it and attach the endpoint as a provider instance. A runtime bills per minute from the moment it is assigned. The subsystem is off by default, `LLMCore.create()` never provisions anything, and `up()` refuses without spend confirmation. `estimate()` works while disabled. Backends: `colab`, `gpuai`, `deepinfra`. Guide: [Runtimes_usage.md](Runtimes_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `runtimes.enabled` | boolean |  | `false` | Allow provisioning. While `false`, operations that start or change a runtime raise. |
| `runtimes.default_backend` | enum |  | `colab` | Backend used when a call names none: `colab`, `gpuai` or `deepinfra`. |
| `runtimes.state_dir` | path |  | `~/.llmcore/runtimes` | Directory holding one JSON file per runtime llmcore started, so a running runtime can always be found and stopped. |
| `runtimes.defaults.recipe` | string |  | `vllm` | **Not applied.** The value is read and never used. The serving recipe is chosen from the model: `llamacpp` for GGUF weights, `vllm` otherwise. |
| `runtimes.defaults.confirm_spend` | boolean |  | `true` | Require `confirm_spend=True` on every `up()` call. |
| `runtimes.defaults.idle_minutes` | integer |  | `45` | Stop a runtime after this many minutes without requests. `0` disables the idle limit. |
| `runtimes.defaults.max_lifetime_minutes` | integer |  | `240` | Stop a runtime this many minutes after start regardless of activity. `0` disables the limit. |
| `runtimes.defaults.gpu_memory_utilization` | float |  | `0.9` | Fraction of GPU memory the served model may use, applied when sizing and when starting the server. |
| `runtimes.defaults.headroom_fraction` | float |  | `0.15` | Extra memory margin, as a fraction, required on top of a model's estimated need when choosing a GPU. |
| `runtimes.defaults.supervise_seconds` | float |  | `60` | Seconds between supervisor passes that probe liveness and apply the idle and lifetime limits. `0` is treated as 60; only a negative value disables the supervisor, and with it both limits. |
| `runtimes.colab.cli_path` | string |  | `colab` | Colab CLI executable (`pip install google-colab-cli`). Looked for next to the running interpreter first, then on `PATH`. |
| `runtimes.colab.drive_cache_dir` | string |  | `/content/drive/MyDrive/.llmcore-cache` | Path on the Colab VM (in the mounted Google Drive) where environments and weights are cached between runs. |
| `runtimes.colab.sku_ladder` | list[string] |  | `["T4", "L4", "G4", "A100", "H100"]` | GPU types to try, cheapest first. Names are the ones `colab new --gpu` accepts. |
| `runtimes.colab.keepalive_seconds` | float |  | `60` | Seconds between keep-alive calls that stop Colab reclaiming the VM. Runs in the llmcore process. `0` is treated as 60; only a negative value disables it. |
| `runtimes.colab.hf_token_env_var` | string |  | `HF_TOKEN` | Environment variable holding the Hugging Face token for gated repositories. `HUGGING_FACE_HUB_TOKEN` is tried next. |
| `runtimes.colab.auth` | string |  | *(unset)* | Value passed to the Colab CLI's global `--auth` flag. Unset omits the flag. Not listed in the default config. |
| `runtimes.gpuai.api_key_env_var` | string |  | `GPUAI_API_KEY` | Environment variable holding the gpu.ai API key. Not listed in the default config. |
| `runtimes.gpuai.base_url` | url |  | `https://api.gpu.ai/v1` | gpu.ai API root. Not listed in the default config. |
| `runtimes.gpuai.template` | string |  | `vllm` | gpu.ai instance template. Not listed in the default config. |
| `runtimes.gpuai.sku_ladder` | list[string] |  | *(unset)* | GPU types to try, in order. Unset uses the live catalogue sorted by hourly price. Not listed in the default config. |
| `runtimes.gpuai.ssh_key_ids` | list[string] |  | *(unset)* | SSH key ids attached to a new instance. Not listed in the default config. |
| `runtimes.gpuai.hf_token_env_var` | string |  | `HF_TOKEN` | Environment variable holding the Hugging Face token. `HUGGING_FACE_HUB_TOKEN` is tried next. Not listed in the default config. |
| `runtimes.gpuai.create_timeout_seconds` | float |  | `900` | Seconds to wait for instance creation. Not listed in the default config. |
| `runtimes.gpuai.ready_timeout_seconds` | float |  | `1200` | Seconds to wait for the served model to become ready. Not listed in the default config. |
| `runtimes.gpuai.owned_name_prefix` | string |  | *(unset)* | Name prefix that marks an instance as started by llmcore. Not listed in the default config. |
| `runtimes.gpuai.owned_ids` | list[string] |  | *(unset)* | Instance ids to treat as started by llmcore. Not listed in the default config. |
| `runtimes.deepinfra.api_key_env_var` | string |  | `DEEPINFRA_API_KEY` | Environment variable holding the DeepInfra API key. Not listed in the default config. |
| `runtimes.deepinfra.base_url` | url |  | `https://api.deepinfra.com` | DeepInfra API root. Not listed in the default config. |
| `runtimes.deepinfra.owner` | string |  | *(unset)* | Account display name that prefixes deployment names. Unset is read from the DeepInfra API. Not listed in the default config. |
| `runtimes.deepinfra.sku_ladder` | list[string] |  | *(unset)* | GPU types to try, in order. Unset uses the live catalogue sorted by hourly price. Not listed in the default config. |
| `runtimes.deepinfra.hf_token_env_var` | string |  | `HF_TOKEN` | Environment variable holding the Hugging Face token. `HUGGING_FACE_HUB_TOKEN` is tried next. Not listed in the default config. |
| `runtimes.deepinfra.ready_timeout_seconds` | float |  | `1800` | Seconds to wait for a deployment to become ready. Not listed in the default config. |
| `runtimes.deepinfra.usage_window_days` | float |  | `30` | Days of usage history read when reporting cost. Not listed in the default config. |
| `runtimes.deepinfra.assumed_price_per_hour` | float |  | *(unset)* | Hourly price recorded for a billed deployment when set. Not listed in the default config. |
| `runtimes.deepinfra.owned_name_prefix` | string |  | *(unset)* | Name prefix that marks a deployment as started by llmcore. Not listed in the default config. |
| `runtimes.deepinfra.owned_ids` | list[string] |  | *(unset)* | Deployment ids to treat as started by llmcore. Not listed in the default config. |

## 🧭 Routing: Core & Cooldowns

Pools, lanes, failover and per-request routing. Every key is a default: a per-call argument such as `llm.chat(..., pool="main", max_attempts=5)` overrides it. A provider and model that have no `[providers]` table are still reachable by spec string, for example `target="xai:grok-4.7?effort=high"`, when the credential is in the environment; set `autoprovision = false` to prevent that. Guide: [Routing_usage.md](Routing_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `routing.enabled` | boolean |  | `true` | Use pools, lanes and classifiers. With `false`, `target=` still works. |
| `routing.autoprovision` | boolean |  | `true` | Build a provider instance on demand for a target that has no `[providers]` table, when its credential can be found. `false` limits calls to the configured tables. |
| `routing.autoprovision_cache` | boolean |  | `true` | Keep on-demand provider instances for the life of the process. |
| `routing.default_pool` | string |  | `""` | Pool used when a call names no pool, lane or target. Empty means no pooling: calls go to `llmcore.default_provider`. |
| `routing.default_strategy` | enum |  | `priority` | Selection strategy for a pool that declares none: `priority`, `round_robin`, `weighted`, `lowest_latency`, `lowest_cost`, `least_busy` or `most_credits`. An invalid value uses `priority`. |
| `routing.default_lane` | string |  | `""` | Lane used when no classifier decides. Empty falls through to the pool. |
| `routing.max_attempts` | integer |  | `3` | Distinct targets tried per request. Minimum 1. |
| `routing.retry_same_attempts` | integer |  | `1` | Extra tries against the same target after a failure where that helps (5xx, dropped connection). Minimum 0. |
| `routing.on_refusal` | enum |  | `fail` | When a provider refuses on content grounds: `fail` (return the refusal) or `failover` (try the next target). An invalid value uses `fail`. |
| `routing.on_unsupported_param` | enum |  | `drop` | When a target does not support a requested parameter: `drop` (remove it with a warning) or `error` (fail the request). |
| `routing.reroute_on_context_overflow` | boolean |  | `true` | Send a prompt that exceeds a target's context window to a target with a larger one instead of failing. |
| `routing.affinity` | enum |  | `session` | `session` pins a conversation to its first target; a failure moves only that turn. `none` selects a target for every request. |
| `routing.cooldowns.rate_limit` | float |  | `20.0` | Seconds a target sits out after a rate-limit failure. A `Retry-After` header overrides it. |
| `routing.cooldowns.insufficient_credit` | float |  | `600.0` | Seconds a target sits out after an insufficient-credit failure. |
| `routing.cooldowns.timeout` | float |  | `15.0` | Seconds a target sits out after a timeout. |
| `routing.cooldowns.server` | float |  | `10.0` | Seconds a target sits out after a server error. |
| `routing.cooldowns.unknown` | float |  | `10.0` | Seconds a target sits out after an unclassified failure. |
| `routing.cooldowns.model_not_found` | float |  | `600.0` | Seconds a target sits out after a model-not-found failure. Not listed in the default config. |
| `routing.cooldowns.context_length` | float |  | `0.0` | Seconds a target sits out after a context-length failure. `0` means no cooldown. Not listed in the default config. |
| `routing.cooldowns.bad_request` | float |  | `0.0` | Seconds a target sits out after a bad-request failure. Not listed in the default config. |
| `routing.cooldowns.refusal` | float |  | `0.0` | Seconds a target sits out after a content refusal. Not listed in the default config. |
| `routing.cooldowns.auth` | float |  | *(unset)* | Seconds a target sits out after an authentication failure. Unset marks the target unusable for the life of the process; fix the key and restart, or call `llm.routing.clear_health()`. Not listed in the default config. |
| `routing.budget.max_steps` | integer |  | *(unset)* | Step limit of a turn's budget. Unset means unbounded. Not listed in the default config. |
| `routing.budget.max_cost_usd` | float |  | *(unset)* | Cost limit of a turn's budget in US dollars. Unset means unbounded. Not listed in the default config. |
| `routing.budget.warn_at_fraction` | float |  | `0.8` | Fraction of a budget at which a warning is raised. Must be above 0 and at most 1. Not listed in the default config. |
| `routing.budget.action` | enum |  | `warn` | On a budget breach: `report` (record only), `warn` (serve the request and report it) or `stop` (refuse the next step). An unknown value uses `warn`. Not listed in the default config. |

The `routing.budget.*` keys are read only by the proxy ([Routing: Proxy](#-routing-proxy)); they set the per-turn budget of requests it serves.

## 🗂️ Routing: Pools, Lanes & Profiles

Named tables you define. None exist by default. A pool is a set of interchangeable targets; a lane is a named destination that a classifier or a caller picks; a profile is a named bundle of call parameters. Names are lower-cased. A malformed pool is skipped with a warning and the other pools still load. Guide: [Routing_usage.md](Routing_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `routing.pools` | table |  | *(unset)* | Pools by name. Each value is a table (keys below), a list of targets, or a single target string. |
| `routing.pools.<name>.targets` | list[string] | yes | *(unset)* | Targets as `provider:model` spec strings. `members` is accepted as an alias. A spec may carry `?weight=N` (relative weight for the `weighted` strategy; `0` means spare only) and `?order=N` (priority tier; a higher tier is used only when no lower tier has a usable member). |
| `routing.pools.<name>.strategy` | enum |  | *(unset)* | Selection strategy; one of the `routing.default_strategy` values. Unset uses `routing.default_strategy`. |
| `routing.pools.<name>.affinity` | enum |  | `session` | `session` or `none`, as `routing.affinity`. |
| `routing.pools.<name>.max_attempts` | integer |  | *(unset)* | Distinct targets tried per request for this pool. Unset uses `routing.max_attempts`. |
| `routing.pools.<name>.weights` | table |  | *(unset)* | Weight per target, as an alternative to `?weight=` in the spec. Not listed in the default config. |
| `routing.pools.<name>.orders` | table |  | *(unset)* | Priority tier per target, as an alternative to `?order=` in the spec. Not listed in the default config. |
| `routing.lanes` | table |  | *(unset)* | Lanes by name. Each value is a destination string (`pool:<name>` or a target spec) or a table (keys below). |
| `routing.lanes.<name>.target` | string |  | *(unset)* | Target spec the lane resolves to. `destination` is accepted as an alias. Give exactly one of `target` and `pool`. |
| `routing.lanes.<name>.pool` | string |  | *(unset)* | Pool the lane resolves to. Give exactly one of `target` and `pool`. |
| `routing.lanes.<name>.params` | table |  | *(unset)* | Call parameters applied when the lane is chosen, for example `{ effort = "max" }`. |
| `routing.lanes.<name>.description` | string |  | *(unset)* | What belongs in the lane. The zero-shot classifiers score the prompt against this text. |
| `routing.profiles` | table |  | *(unset)* | Parameter profiles by name. Each value is a table of call parameters, applied over a lane's `params` and under a per-call argument. Select one with `llm.chat(..., profile="<name>")`. |

```toml
[routing.pools.main]
targets = ["anthropic:claude-opus-5-5?effort=high", "openai:gpt-5.4"]
strategy = "priority"

[routing.pools.local_first]
targets = ["ollama:llama3.3:70b", "openai:gpt-5.4?order=1"]

[routing.lanes]
trivial = "pool:cheap"
standard = "pool:main"

[routing.lanes.deep]
target = "anthropic:claude-opus-5-5"
params = { effort = "max" }
description = "Multi-step reasoning, proofs, architecture review, hard debugging"

[routing.profiles.frugal]
effort = "minimal"
max_tokens = 512
```

## 🏷️ Routing: Classifiers

Classifiers decide which lane a request belongs in. They name a lane, never a model. Available: `hint` (an explicit `lane=`, `complexity=` or `effort=` argument), `script` (your own function), `magic_string` (a `[[lane:deep]]` marker in the prompt), `heuristic` (length, code fences, simple-task verbs), `local_encoder` (a local zero-shot model), `typesafe_jev` (alias `jev`; a TypeSafe `choice` question) and `llm` (a cheap llmcore target). llmcore evaluates the chain cheapest first, and explicit instructions before guesses. Guide: [Routing_usage.md](Routing_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `routing.classifier.chain` | list[string] |  | `[]` | Classifier names to run. Empty means no classification: calls go to `routing.default_pool`. |
| `routing.classifier.min_confidence` | float |  | `0.55` | A classification below this confidence counts as an abstention and the next classifier runs. |
| `routing.classifier.bias` | enum |  | `quality` | Which way to lean when a classifier is near its floor: `quality`, `cost` or `neutral`. An invalid value uses `quality`. |
| `routing.classifier.magic_pattern` | string |  | `""` | Regular expression for the `magic_string` classifier. It must define the named groups `key` and `value`. Matches are always removed from the prompt before it is sent. Empty uses the built-in `[[lane:deep]]` and `[[effort:max]]` form. |
| `routing.classifier.heuristic.trivial_lane` | string |  | `trivial` | Lane the heuristic names for short, simple prompts. A lane that is not defined in `[routing.lanes]` makes the heuristic abstain. |
| `routing.classifier.heuristic.standard_lane` | string |  | `standard` | Lane the heuristic names for ordinary prompts. |
| `routing.classifier.heuristic.deep_lane` | string |  | `deep` | Lane the heuristic names for long prompts. |
| `routing.classifier.heuristic.code_lane` | string |  | *(unset)* | Lane the heuristic names for prompts that contain code. Unset disables that rule. |
| `routing.classifier.heuristic.trivial_max_tokens` | integer |  | `60` | Prompts up to this many tokens can be classified as trivial. |
| `routing.classifier.heuristic.deep_min_tokens` | integer |  | `1500` | Prompts of at least this many tokens are classified as deep. |
| `routing.classifier.local_encoder.model_id` | string |  | `LiquidAI/LFM2.5-Encoder-350M-Prompt-Router` | Hugging Face model id of the local zero-shot router. Needs `pip install namandu-llmcore[local]`. |
| `routing.classifier.local_encoder.device` | string |  | `cpu` | Device the model runs on, for example `cpu` or `cuda`. |
| `routing.classifier.local_encoder.min_confidence` | float |  | `0.25` | Confidence floor of this classifier. When the key is absent the classifier uses 0.35. |
| `routing.classifier.local_encoder.revision` | string |  | *(unset)* | Commit SHA of the model repository to pin. Recommended: the model loads with `trust_remote_code`, which runs Python from the repository. |
| `routing.classifier.local_encoder.max_chars` | integer |  | `2000` | Prompt characters passed to the model; the rest is cut off. Not listed in the default config. |
| `routing.classifier.local_encoder.trust_remote_code` | boolean |  | `true` | Allow the model repository's Python code to run when loading. Not listed in the default config. |

## 🪜 Routing: Cascade

Answer with a cheap target, verify the answer, and escalate only if it fell short. Off by default: it adds latency and one extra call in exchange for lower cost. Guide: [Routing_usage.md](Routing_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `routing.cascade.enabled` | boolean |  | `false` | Use cascades. |
| `routing.cascade.max_rungs` | integer |  | `2` | Maximum escalation steps. Minimum 1. |
| `routing.cascade.threshold` | float |  | `0.7` | Verifier score at or above which an answer is kept. |
| `routing.cascade.on_unknown` | enum |  | `accept` | When the verifier cannot judge: `accept` (keep the answer) or `escalate` (move up a rung). An invalid value uses `accept`. |
| `routing.cascade.rungs` | table |  | *(unset)* | Cascades by name. The cascade named `default` also supplies the verifier settings. |
| `routing.cascade.rungs.<name>.rungs` | list[string] |  | *(unset)* | Destinations from cheapest to most capable: `pool:<name>` or target specs. |
| `routing.cascade.rungs.default.verifier` | enum |  | *(unset)* | Verifier: `script`, `json`, `non_empty`, `typesafe_jev` (alias `jev`) or `llm`. Unset means no verifier. `routing.cascade.verifier` is read when this is unset. |
| `routing.cascade.rungs.default.script` | string |  | *(unset)* | For the `script` verifier: the function to call, as `module:function`. `verifier_script` is an alias. |
| `routing.cascade.rungs.default.threshold` | float |  | `0.7` | Verifier pass threshold. Unset uses `routing.cascade.threshold`. Not listed in the default config. |
| `routing.cascade.rungs.default.min_chars` | integer |  | `16` | For the `non_empty` verifier: minimum answer length in characters. Not listed in the default config. |
| `routing.cascade.rungs.default.required_keys` | list[string] |  | *(unset)* | For the `json` verifier: keys the answer must contain. Not listed in the default config. |

When `[routing.cascade.rungs]` is empty, `routing.cascade.default.rungs` (or a list at `routing.cascade.default`) is read as the `default` cascade.

```toml
[routing.cascade]
enabled = true

[routing.cascade.rungs.default]
rungs = ["pool:cheap", "pool:main", "anthropic:claude-opus-5-5?effort=max"]
verifier = "script"
script = "my_module:check_answer"
```

## 🧹 Routing: Transforms & PII

Transforms run on a request before it is sent. Available: `pii` and `strip_magic`. `strip_magic` is added automatically whenever the `magic_string` classifier is in the classifier chain. Guide: [Routing_usage.md](Routing_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `routing.transforms.chain` | list[string] |  | `[]` | Transform names, applied in order; each sees the previous one's output. |
| `routing.transforms.fail_closed` | boolean |  | `true` | A transform that raises blocks the request. `false` logs the failure and continues with the next transform. |
| `routing.transforms.pii.detector` | enum |  | `regex` | `regex` (email, Luhn-valid card numbers, IBAN, SSN, phone, IP, common API-key prefixes) or `vela_pii` (alias `vela`; a local token classifier that also finds names and addresses, needs `pip install namandu-llmcore[local]`). Any other value raises `ValueError`. |
| `routing.transforms.pii.on_detect` | enum |  | `constrain` | What a detection does: `constrain` (route the request to `pool`), `redact` (rewrite the prompt), `block` (refuse to send) or `allow` (record findings only). Any other value raises `ValueError`. |
| `routing.transforms.pii.pool` | string |  | `""` | Pool used by `on_detect = "constrain"`. It must contain only targets you trust with the data. When it is empty, a detection blocks the request. `constrain_to_pool` is an alias. |
| `routing.transforms.pii.redact` | boolean |  | `false` | Also redact the prompt when constraining. |
| `routing.transforms.pii.local_providers` | list[string] |  | `["ollama", "vllm"]` | Providers treated as not leaving the machine. |
| `routing.transforms.pii.audit` | boolean |  | `true` | Record findings in routing events as hashes, never the matched value. |
| `routing.transforms.pii.hash_salt` | string |  | `""` | Salt for the finding hashes, so digests of low-entropy values cannot be compared against a precomputed list. |
| `routing.transforms.pii.kinds` | list[string] |  | *(unset)* | Pattern kinds the `regex` detector looks for: `email`, `credit_card`, `us_ssn`, `iban`, `phone`, `api_key`. Unset uses every built-in pattern. Not listed in the default config. |
| `routing.transforms.pii.placeholder` | string |  | `[redacted:{kind}]` | Replacement text for a redacted value; `{kind}` is the finding kind. Not listed in the default config. |
| `routing.transforms.pii.model_id` | string |  | `llm-semantic-router/Vela-1.0-Encoder-307M-PII` | Hugging Face model id for the `vela_pii` detector. Not listed in the default config. |
| `routing.transforms.pii.revision` | string |  | *(unset)* | Model revision to pin for the `vela_pii` detector. Not listed in the default config. |
| `routing.transforms.pii.device` | string |  | `cpu` | Device for the `vela_pii` detector. Not listed in the default config. |
| `routing.transforms.pii.min_score` | float |  | `0.5` | Minimum score for a `vela_pii` finding to count. Not listed in the default config. |

## 🔌 Routing: Proxy

llmcore as an OpenAI-compatible endpoint. A client pointed at `http://127.0.0.1:8900/v1` with `model="lane:standard"` gets llmcore's routing, cascades and transforms. The proxy holds every configured provider credential, so it binds to loopback by default. Guide: [Routing_usage.md](Routing_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `routing.proxy.enabled` | boolean |  | `false` | **Not applied.** The proxy does not read this key; it runs when you start it. |
| `routing.proxy.host` | string |  | `127.0.0.1` | Address to bind. A non-loopback address without `api_key` raises `ValueError` at start-up. |
| `routing.proxy.port` | port |  | `8900` | Port to bind. |
| `routing.proxy.api_key` | secret |  | `""` | Bearer token clients must present. Required for any non-loopback `host`. |
| `routing.proxy.advertise_lanes` | boolean |  | `true` | List lanes in `GET /v1/models`. |
| `routing.proxy.advertise_pools` | boolean |  | `true` | List pools in `GET /v1/models`. |
| `routing.proxy.default_model` | string |  | `auto` | Model name used for a request that names none. Not listed in the default config. |

## 🔎 Search Providers

Web and data search instances under `[search_providers.<name>]`, used by `llm.web_search()`, `llm.scrape_url()`, `llm.discover()`, `llm.list_datasets()` and `llm.dataset_search()`. Search is optional. An instance whose constructor fails (for example a missing API key) is skipped with a warning; the search methods raise only when called. The table name selects the provider class unless `type` is set. `llmcore.default_search_provider` names the default instance. The default config declares `brightdata`, `serper`, `serpapi` and `semanticscholar`. Guide: [Search_providers_usage.md](Search_providers_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `search_providers.local_search.type` | string |  | *(unset)* | Example of a named instance (commented out in the default config): `type = "searxng"` selects the SearXNG provider. SearXNG needs no credentials. Install with `pip install namandu-llmcore[searxng]`. |
| `search_providers.local_search.endpoint` | url | yes | *(unset)* | SearXNG search URL, for example `http://127.0.0.1:8080/search`. Required. Must be HTTP or HTTPS without credentials, query or fragment. |
| `search_providers.local_search.timeout` | float |  | `20` | Request timeout in seconds. Must be a positive number. |
| `search_providers.local_search.max_response_bytes` | integer |  | `1048576` | Largest response body accepted, in bytes. Must be a positive integer. |
| `search_providers.local_search.retain_raw` | boolean |  | `false` | Keep the raw response on each result. |

## 🔎 Search Provider: Bright Data

Bright Data: SERP search, Web Unlocker scraping, Discover and the Dataset Marketplace. One token authenticates every endpoint. Install with `pip install namandu-llmcore[brightdata]`. Guide: [Search_providers_usage.md](Search_providers_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `search_providers.brightdata.type` | string |  | *(unset)* | Provider class. Detected from the table name; set `type = "brightdata"` to configure a second instance under another table name. Aliases: `bright_data`, `bright-data`. |
| `search_providers.brightdata.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `BRIGHTDATA_API_TOKEN`. |
| `search_providers.brightdata.api_key_env_var` | string |  | `BRIGHTDATA_API_TOKEN` | Environment variable that holds the API token. |
| `search_providers.brightdata.base_url` | url |  | `https://api.brightdata.com` | API root. |
| `search_providers.brightdata.serp_zone` | string |  | *(unset)* | SERP API zone used by `web_search()`. Create it in the Bright Data control panel; zones are not created automatically. |
| `search_providers.brightdata.unlocker_zone` | string |  | *(unset)* | Web Unlocker zone used by `scrape_url()`. Create it in the Bright Data control panel. `web_unlocker_zone` is accepted as an alias. |
| `search_providers.brightdata.default_engine` | enum |  | `google` | Search engine for `web_search()`: `google`, `bing` or `yandex`. Any other value uses `google` with a warning. |
| `search_providers.brightdata.timeout` | integer |  | `60` | Timeout in seconds for each request, including each poll. |
| `search_providers.brightdata.poll_interval` | integer |  | `2` | Seconds between status polls in asynchronous mode. |
| `search_providers.brightdata.poll_timeout` | integer |  | `60` | Maximum seconds to wait for an asynchronous result. |
| `search_providers.brightdata.max_retries` | integer |  | `3` | Attempts for transient transport and 5xx errors. |
| `search_providers.brightdata.ssl_verify` | boolean |  | `true` | Verify TLS certificates. |

## 🔎 Search Provider: Serper.dev

Serper.dev Google Search API: search verticals, batched queries and URL scraping. The key is sent as the `X-API-KEY` header. Install with `pip install namandu-llmcore[serper]`. Guide: [Search_providers_usage.md](Search_providers_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `search_providers.serper.type` | string |  | *(unset)* | Provider class. Detected from the table name; set `type = "serper"` to configure a second instance under another table name. Aliases: `serper_dev`, `serperdev`. |
| `search_providers.serper.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `SERPER_API_KEY`. |
| `search_providers.serper.api_key_env_var` | string |  | `SERPER_API_KEY` | Environment variable that holds the API key. |
| `search_providers.serper.base_url` | url |  | `https://google.serper.dev` | Search API root. |
| `search_providers.serper.scrape_base_url` | url |  | `https://scrape.serper.dev` | Scrape API root. |
| `search_providers.serper.default_search_type` | enum |  | `search` | Vertical for `web_search()` when `search_type` is not passed: `search`, `news`, `images`, `videos`, `shopping`, `scholar`, `patents`, `maps`, `places` or `autocomplete`. Any other value uses `search` with a warning. |
| `search_providers.serper.timeout` | integer |  | `30` | Request timeout in seconds. |
| `search_providers.serper.max_retries` | integer |  | `3` | Attempts for transient transport, 429 and 5xx errors. |
| `search_providers.serper.ssl_verify` | boolean |  | `true` | Verify TLS certificates. |
| `search_providers.serper.trust_env` | boolean |  | `true` | Let the HTTP client read proxy settings from the environment. Not listed in the default config. |
| `search_providers.serper.max_response_bytes` | integer |  | *(unset)* | Largest response body accepted, in bytes. Unset means no limit. Must be a positive integer. Not listed in the default config. |

To use a Serper instance for [research](#-research), it must keep the default `base_url`, have `ssl_verify = true`, `trust_env = false`, `max_retries = 1`, a `max_response_bytes` value, and `llmcore.log_raw_payloads` off.

## 🔎 Search Provider: SerpApi

SerpApi: one endpoint for many search engines, selected with `engine`. The key is sent as the `api_key` query parameter. Install with `pip install namandu-llmcore[serpapi]`. Guide: [Search_providers_usage.md](Search_providers_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `search_providers.serpapi.type` | string |  | *(unset)* | Provider class. Detected from the table name; set `type = "serpapi"` to configure a second instance under another table name. |
| `search_providers.serpapi.api_key` | secret |  | *(unset)* | API key. Resolution order: this key, `api_key_env_var`, then `SERPAPI_API_KEY` (`SERPAPI_KEY` is also read). |
| `search_providers.serpapi.api_key_env_var` | string |  | `SERPAPI_API_KEY` | Environment variable that holds the API key. |
| `search_providers.serpapi.base_url` | url |  | `https://serpapi.com` | API root. |
| `search_providers.serpapi.default_engine` | string |  | `google` | Engine for `web_search()` when `engine` is not passed. Any SerpApi engine string is accepted, for example `google`, `bing`, `duckduckgo`, `google_news`, `google_scholar`, `youtube`. |
| `search_providers.serpapi.default_output` | enum |  | `json` | `json` (structured results) or `html` (raw HTML kept on `result.raw["raw_html"]`). Any other value uses `json` with a warning. |
| `search_providers.serpapi.no_cache` | boolean |  | `false` | Fetch even when SerpApi has a cached result. Dropped automatically in asynchronous mode. |
| `search_providers.serpapi.zero_trace` | boolean |  | `false` | Enterprise ZeroTrace mode: SerpApi does not store search parameters, files or metadata. |
| `search_providers.serpapi.json_restrictor` | string |  | *(unset)* | JSON Restrictor expression that trims responses, for example `organic_results[].{title,link}`. Unset returns the full response. |
| `search_providers.serpapi.timeout` | integer |  | `60` | Timeout in seconds for each request, including each poll. |
| `search_providers.serpapi.max_retries` | integer |  | `3` | Attempts for transient transport, 429 and 5xx errors. |
| `search_providers.serpapi.poll_interval` | integer |  | `2` | Seconds between status polls in asynchronous mode. |
| `search_providers.serpapi.poll_timeout` | integer |  | `60` | Maximum seconds to wait for an asynchronous result. |
| `search_providers.serpapi.max_concurrency` | integer |  | `5` | Concurrent requests in `batch_search()`. Each query is one request and one search credit. Minimum 1. |
| `search_providers.serpapi.ssl_verify` | boolean |  | `true` | Verify TLS certificates. |

## 🔎 Search Provider: Semantic Scholar

Semantic Scholar academic search, recommendations and dataset links. The API key is optional: without one the provider uses the shared, rate-limited public pool. The default config declares this table, so the instance is loaded. Install with `pip install namandu-llmcore[semanticscholar]`. Guide: [Search_providers_usage.md](Search_providers_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `search_providers.semanticscholar.type` | string |  | *(unset)* | Provider class. Detected from the table name; set `type = "semanticscholar"` to configure a second instance under another table name. |
| `search_providers.semanticscholar.api_key` | secret |  | *(unset)* | API key, sent as the `x-api-key` header. Optional. Resolution order: this key, `api_key_env_var`, then `SEMANTIC_SCHOLAR_API_KEY` (`S2_API_KEY` is also read). |
| `search_providers.semanticscholar.api_key_env_var` | string |  | `SEMANTIC_SCHOLAR_API_KEY` | Environment variable that holds the API key. |
| `search_providers.semanticscholar.base_url` | url |  | `https://api.semanticscholar.org` | API root shared by the Graph, Recommendations and Datasets APIs. |
| `search_providers.semanticscholar.default_search_type` | enum |  | `relevance` | Search type for `web_search()` when `search_type` is not passed: `relevance`, `bulk`, `match` or `snippet`. Any other value uses `relevance` with a warning. |
| `search_providers.semanticscholar.default_fields` | string |  | *(unset)* | Comma-separated paper fields requested when `fields` is not passed. Unset uses `title,abstract,url,venue,year,publicationDate,authors,citationCount,influentialCitationCount,externalIds,openAccessPdf,publicationTypes`. |
| `search_providers.semanticscholar.default_author_fields` | string |  | `name,url,affiliations,homepage,paperCount,citationCount,hIndex` | Comma-separated author fields requested for author lookups. Not listed in the default config. |
| `search_providers.semanticscholar.timeout` | integer |  | `30` | Request timeout in seconds. |
| `search_providers.semanticscholar.max_retries` | integer |  | `3` | Attempts for transient transport, 429 and 5xx errors, with exponential backoff. |
| `search_providers.semanticscholar.max_concurrency` | integer |  | `1` | Concurrent requests in `batch_search()`. Minimum 1. |
| `search_providers.semanticscholar.min_request_interval` | float |  | `0` | Minimum seconds between request starts. `0` disables spacing. |
| `search_providers.semanticscholar.ssl_verify` | boolean |  | `true` | Verify TLS certificates. |

## 💾 Storage: Session & Vector

Persistence backends for conversation history and RAG documents.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `storage.session.type` | enum |  | `sqlite` | Type: Determines the storage backend. - "json": Simple, human-readable. Good for |
| `storage.session.path` | path |  | `~/.llmcore/sessions.db` | Path: Filesystem path for "json" and "sqlite" backends. The `~` character is exp *(when `storage.session.type != 'postgres'`)* |
| `storage.session.db_url` | string |  | — | Database URL: Full connection URL for "postgres". It is STRONGLY recommended to  *(when `storage.session.type == 'postgres'`)* |
| `storage.sqlite.journal_mode` | enum |  | `preserve` | Journal mode for SQLite session storage. *(when `storage.session.type == 'sqlite'`)* |
| `storage.sqlite.busy_timeout_ms` | integer |  | `5000` | Wait for SQLite session locks in milliseconds. *(when `storage.session.type == 'sqlite'`)* |
| `storage.vector.type` | enum |  | `chromadb` | Type: Determines the vector database backend. - "chromadb": (Default) Easy to se |
| `storage.vector.default_collection` | string |  | `llmcore_default_rag` | Default Collection: A namespace for RAG documents. Allows you to maintain multip |
| `storage.vector.path` | path |  | `~/.llmcore/chroma_db` | Path: Filesystem path for file-based vector stores like "chromadb". *(when `storage.vector.type == 'chromadb'`)* |
| `storage.vector.db_url` | string |  | — | Database URL: Connection URL for "pgvector". It is STRONGLY recommended to set t *(when `storage.vector.type == 'pgvector' || storage.vector.type == 'pgvector_legacy'`)* |

### `storage.session.type`

Type: Determines the storage backend. - "json": Simple, human-readable. Good for low-concurrency apps. - "sqlite": (Default) Excellent for single-process apps and local dev. - "postgres": Recommended for production, especially with multiple workers.

**Options:**

- `sqlite`: SQLite (default)
- `json`: JSON files
- `postgres`: PostgreSQL

### `storage.session.path`

Path: Filesystem path for "json" and "sqlite" backends. The `~` character is expanded to your home directory.

### `storage.session.db_url`

Database URL: Full connection URL for "postgres". It is STRONGLY recommended to set this via an environment variable.

### `storage.sqlite.journal_mode`

The default `preserve` keeps the database's journal mode. Set `wal` for
write-ahead logging on a local filesystem with an SQLite build that contains
the WAL-reset fix. llmcore uses FULL synchronization for this mode. SQLite
persists WAL selection in the database. Set `delete` to return to rollback
journaling. Close other users of the database before switching it back.
The database path and the stored session IDs retain their values.
[SQLite WAL behavior and version information](https://sqlite.org/wal.html)

### `storage.sqlite.busy_timeout_ms`

Each session connection waits up to this many milliseconds on SQLite lock
contention. The value applies to database startup as well as session reads
and writes. Use `0` for immediate lock errors. The default is five seconds.
Set `LLMCORE_STORAGE__SQLITE__BUSY_TIMEOUT_MS` to override the profile value.

### `storage.vector.type`

Type: Determines the vector database backend. - "chromadb": (Default) Easy to set up for local development. - "pgvector": Excellent for production if you already use PostgreSQL. - "pgvector_legacy": Uses original PgVectorStorage

**Options:**

- `chromadb`: ChromaDB (default)
- `pgvector`: pgvector (PostgreSQL)
- `pgvector_legacy`: pgvector legacy

### `storage.vector.default_collection`

Default Collection: A namespace for RAG documents. Allows you to maintain multiple distinct knowledge bases in the same vector store.

### `storage.vector.db_url`

Database URL: Connection URL for "pgvector". It is STRONGLY recommended to set this via an environment variable.

## 📈 Storage: Observability

Instrumentation, metrics, event logging, and tracing for storage operations.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `storage.observability.enabled` | boolean |  | `True` | Master switch for all observability features. When false, all observability comp |
| `storage.observability.log_queries` | boolean |  | `False` | Log ALL queries at DEBUG level. WARNING: Very verbose. Use only for debugging sp *(when `storage.observability.enabled == true`)* |
| `storage.observability.log_slow_queries` | boolean |  | `True` | Log queries that exceed the slow query threshold at WARNING level. Recommended t *(when `storage.observability.enabled == true`)* |
| `storage.observability.slow_query_threshold_seconds` | float |  | `1.0` | Threshold (in seconds) for slow query detection. Queries taking longer than this *(when `storage.observability.enabled == true`)* |
| `storage.observability.include_query_params` | boolean |  | `False` | Include query parameters in logs. WARNING: Security risk - may expose sensitive  *(when `storage.observability.enabled == true`)* |
| `storage.observability.metrics_enabled` | boolean |  | `True` | Enable metrics collection (counters, histograms, gauges). *(when `storage.observability.enabled == true`)* |
| `storage.observability.metrics_backend` | enum |  | `memory` | Metrics backend type. - "prometheus": Expose metrics via HTTP endpoint for Prome *(when `storage.observability.enabled == true && storage.observability.metrics_enabled == true`)* |
| `storage.observability.metrics_prefix` | string |  | `llmcore_storage` | Prefix for all metric names. *(when `storage.observability.enabled == true && storage.observability.metrics_enabled == true`)* |
| `storage.observability.metrics_port` | port |  | `9090` | Port for Prometheus metrics HTTP endpoint (when metrics_backend = "prometheus"). *(when `storage.observability.enabled == true && storage.observability.metrics_backend == 'prometheus'`)* |
| `storage.observability.event_logging_enabled` | boolean |  | `True` | Enable persistent event logging to database. Events are stored in the storage_ev *(when `storage.observability.enabled == true`)* |
| `storage.observability.event_retention_days` | integer |  | `30` | Days to retain events in the database. Set to 0 to retain events forever (not re *(when `storage.observability.enabled == true && storage.observability.event_logging_enabled == true`)* |
| `storage.observability.event_table_name` | string |  | `storage_events` | Database table name for event storage. *(when `storage.observability.enabled == true && storage.observability.event_logging_enabled == true`)* |
| `storage.observability.event_batch_size` | integer |  | `100` | Number of events to batch before flushing to database. Higher values reduce data *(when `storage.observability.enabled == true && storage.observability.event_logging_enabled == true`)* |
| `storage.observability.event_flush_interval_seconds` | float |  | `5.0` | Interval (in seconds) for flushing events to database. Events are flushed when b *(when `storage.observability.enabled == true && storage.observability.event_logging_enabled == true`)* |
| `storage.observability.tracing_enabled` | boolean |  | `False` | Enable distributed tracing. Requires OpenTelemetry SDK to be installed and confi *(when `storage.observability.enabled == true`)* |
| `storage.observability.tracing_backend` | enum |  | `none` | Tracing backend type. *(when `storage.observability.enabled == true && storage.observability.tracing_enabled == true`)* |
| `storage.observability.tracing_endpoint` | url |  | `http://localhost:4317` | OTLP collector endpoint for trace export. *(when `storage.observability.enabled == true && storage.observability.tracing_enabled == true`)* |
| `storage.observability.tracing_service_name` | string |  | `llmcore-storage` | Service name for traces. *(when `storage.observability.enabled == true && storage.observability.tracing_enabled == true`)* |
| `storage.observability.tracing_sample_rate` | float |  | `1.0` | Sampling rate for traces (0.0 to 1.0). 1.0 = trace all requests, 0.1 = trace 10% *(when `storage.observability.enabled == true && storage.observability.tracing_enabled == true`)* |

### `storage.observability.enabled`

Master switch for all observability features. When false, all observability components are disabled with zero overhead.

### `storage.observability.log_queries`

Log ALL queries at DEBUG level. WARNING: Very verbose. Use only for debugging specific issues.

### `storage.observability.log_slow_queries`

Log queries that exceed the slow query threshold at WARNING level. Recommended to keep enabled for production monitoring.

### `storage.observability.slow_query_threshold_seconds`

Threshold (in seconds) for slow query detection. Queries taking longer than this will be logged and recorded.

### `storage.observability.include_query_params`

Include query parameters in logs. WARNING: Security risk - may expose sensitive data in logs.

### `storage.observability.metrics_backend`

Metrics backend type. - "prometheus": Expose metrics via HTTP endpoint for Prometheus scraping - "memory": In-memory storage for testing/debugging - "none": Disable metrics collection

**Options:**

- `memory`: In-memory (dev/test)
- `prometheus`: Prometheus (production)
- `none`: Disabled

### `storage.observability.event_logging_enabled`

Enable persistent event logging to database. Events are stored in the storage_events table for audit and analysis.

### `storage.observability.event_retention_days`

Days to retain events in the database. Set to 0 to retain events forever (not recommended for production).

### `storage.observability.event_batch_size`

Number of events to batch before flushing to database. Higher values reduce database writes but increase memory usage.

### `storage.observability.event_flush_interval_seconds`

Interval (in seconds) for flushing events to database. Events are flushed when batch_size is reached OR this interval elapses.

### `storage.observability.tracing_enabled`

Enable distributed tracing. Requires OpenTelemetry SDK to be installed and configured.

### `storage.observability.tracing_backend`

Tracing backend type.

**Options:**

- `none`: Disabled
- `opentelemetry`: OpenTelemetry

### `storage.observability.tracing_sample_rate`

Sampling rate for traces (0.0 to 1.0). 1.0 = trace all requests, 0.1 = trace 10% of requests.

## 🃏 Model Card Library

Metadata for LLM models — context limits, capabilities, pricing, lifecycle.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `model_cards.user_cards_path` | path |  | `~/.config/llmcore/model_cards` | Path to user-defined model cards directory. Cards in this directory override bui |
| `model_cards.auto_load` | boolean |  | `True` | Automatically load model cards on first registry access. Set to false if you wan |
| `model_cards.strict_validation` | boolean |  | `False` | Validation strictness for model card files. If true, invalid JSON files will rai |

### `model_cards.user_cards_path`

Path to user-defined model cards directory. Cards in this directory override built-in cards with the same model_id. Organize cards by provider subdirectory: model_cards/<provider>/<model>.json The `~` character is expanded to your home directory.

### `model_cards.auto_load`

Automatically load model cards on first registry access. Set to false if you want to control loading timing manually via registry.load()

### `model_cards.strict_validation`

Validation strictness for model card files. If true, invalid JSON files will raise errors during loading. If false, invalid files are logged as warnings and skipped.

## 📐 Embedding Providers

Per-provider settings for embedding generation. The model is chosen by `llmcore.default_embedding_model` or by the identifier passed to a call: `provider:model` selects the `[embedding.<provider>]` table, and a bare name selects a local Sentence Transformers model and the `[embedding.sentence_transformer]` table. The model in the identifier always replaces a table's `default_model`.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `embedding.openai.api_key` | secret |  | *(unset)* | API key for OpenAI embeddings. Unset leaves the key to the `openai` SDK, which reads `OPENAI_API_KEY`. |
| `embedding.openai.default_model` | string |  | `text-embedding-3-small` | **Not applied.** Replaced by the model named in the embedding identifier. |
| `embedding.openai.base_url` | url |  | *(unset)* | API root for a proxy. Unset uses the SDK default. |
| `embedding.openai.timeout` | float |  | `60.0` | Request timeout in seconds. Not listed in the default config. |
| `embedding.openai.dimensions` | integer |  | *(unset)* | Output dimensions, for models that support shortening. Not listed in the default config. |
| `embedding.openai.encoding_format` | string |  | *(unset)* | Encoding format passed to the embeddings API. Not listed in the default config. |
| `embedding.google.api_key` | secret |  | *(unset)* | API key for Gemini embeddings. Unset leaves the key to the `google-genai` SDK, which reads it from the environment. |
| `embedding.google.default_model` | string |  | `gemini-embedding-001` | **Not applied.** Replaced by the model named in the embedding identifier. |
| `embedding.google.task_type` | string |  | `RETRIEVAL_DOCUMENT` | Embedding task type, for example `RETRIEVAL_DOCUMENT`, `RETRIEVAL_QUERY`, `SEMANTIC_SIMILARITY`, `CLASSIFICATION`, `CLUSTERING`, `QUESTION_ANSWERING`. |
| `embedding.google.output_dimensionality` | integer |  | *(unset)* | Reduced output dimensions, for models that support it. |
| `embedding.ollama.host` | url |  | *(unset)* | URL of the Ollama server. Unset uses the `ollama` library default. |
| `embedding.ollama.default_model` | string |  | `mxbai-embed-large` | **Not applied.** Replaced by the model named in the embedding identifier. |
| `embedding.ollama.timeout` | integer |  | `120` | Request timeout in seconds. |
| `embedding.ollama.dimensions` | integer |  | *(unset)* | Output dimensions requested from the server. Not listed in the default config. |
| `embedding.ollama.truncate` | boolean |  | *(unset)* | Whether the server truncates input that exceeds the model's context. Not listed in the default config. |
| `embedding.deepinfra.api_key` | secret |  | *(unset)* | API key for DeepInfra embeddings. Resolution order: this key, `api_key_env_var`, then `DEEPINFRA_TOKEN`, then `DEEPINFRA_API_KEY`. With none of them the first embedding call raises `ConfigError`; `OPENAI_API_KEY` is not used for this endpoint. |
| `embedding.deepinfra.api_key_env_var` | string |  | *(unset)* | Environment variable that holds the API key. |
| `embedding.deepinfra.default_model` | string |  | `Qwen/Qwen3-Embedding-8B` | **Not applied.** Replaced by the model named in the embedding identifier. |
| `embedding.deepinfra.base_url` | url |  | `https://api.deepinfra.com/v1/openai` | OpenAI-compatible API root. |
| `embedding.deepinfra.dimensions` | integer |  | *(unset)* | Output dimensions, for Matryoshka models such as `Qwen/Qwen3-Embedding-8B`. |
| `embedding.sentence_transformer` | table |  | `{}` | Settings for local Sentence Transformers models. Declared empty in the default config; the only key read is `device`. |
| `embedding.sentence_transformer.device` | enum |  | *(unset)* | Device the model runs on: `cpu`, `cuda` or `mps`. Unset lets the library choose. |

## 🗄️ Embedding Cache

Two-tier caching (LRU memory + SQLite disk) for embedding vectors.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `embedding.cache.enabled` | boolean |  | `True` | Master switch for embedding caching. Reduce API costs by caching identical embed |
| `embedding.cache.memory_size` | integer |  | `10000` | Maximum number of embeddings to keep in memory (LRU cache). Fast access to frequ *(when `embedding.cache.enabled == true`)* |
| `embedding.cache.disk_enabled` | boolean |  | `True` | Enable SQLite disk persistence for embeddings. Cache survives process restarts. *(when `embedding.cache.enabled == true`)* |
| `embedding.cache.disk_path` | path |  | `~/.cache/llmcore/embeddings.db` | Path to SQLite database for cached embeddings. Persistent storage location. *(when `embedding.cache.enabled == true && embedding.cache.disk_enabled == true`)* |
| `embedding.cache.disk_max_entries` | integer |  | `0` | Maximum number of embeddings to store on disk (0 = unlimited). Limit disk space  *(when `embedding.cache.enabled == true && embedding.cache.disk_enabled == true`)* |
| `embedding.cache.ttl_hours` | integer |  | `0` | Hours before cached embeddings expire (0 = never expire). Ensure cache freshness *(when `embedding.cache.enabled == true`)* |

### `embedding.cache.enabled`

Master switch for embedding caching. Reduce API costs by caching identical embeddings.

### `embedding.cache.memory_size`

Maximum number of embeddings to keep in memory (LRU cache). Fast access to frequently used embeddings.

### `embedding.cache.disk_max_entries`

Maximum number of embeddings to store on disk (0 = unlimited). Limit disk space usage.

### `embedding.cache.ttl_hours`

Hours before cached embeddings expire (0 = never expire). Ensure cache freshness when embedding models change.

## 📑 Context Management & RAG

Prompt assembly, truncation strategy, RAG retrieval, and templates.

### Local tokenizer cache

Automatic token counting uses an already loaded tiktoken encoding or reads a
verified built-in vocabulary from disk. A missing or corrupt cache entry
falls back to the available estimator. Token counting during startup and
prompt preparation leaves vocabulary downloads to an explicit warmup.

Set `TIKTOKEN_CACHE_DIR` to choose a persistent cache directory.
`DATA_GYM_CACHE_DIR` is the fallback when that variable is unset. With
neither set, llmcore uses tiktoken's default cache directory under the
system temporary directory. An empty value disables reading from disk.
For explicit warmup, run `python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'`
with the same cache directory. Models associated with `o200k_base` can warm
that vocabulary in the same way.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `context_management.inclusion_priority` | string |  | `system_history,explicitly_staged,user_items_active,history_chat,final_user_query` | A comma-separated list defining the order in which context components are added  |
| `context_management.model_catalog_ttl_ms` | integer |  | `15000` | Reuse generic context-window discovery per provider instance for this many milliseconds. Zero disables reuse. |
| `context_management.model_catalog_timeout_ms` | integer |  | `1500` | Fall back to the adapter's context limit after this many milliseconds of generic model catalog discovery. |
| `context_management.truncation_priority` | string |  | `history_chat,user_items_active,rag_in_query,explicitly_staged` | A comma-separated list defining the order in which context types are removed to  |
| `context_management.default_prompt_template` | string |  | `You are an AI assistant specialized in answering questions about codebases
  based on provided context.
  Use ONLY the following pieces of retrieved context to answer the user's question.
  If the answer is not found in the context, state that you cannot answer based on the provided information.
  Do not make up an answer or use external knowledge. Keep the answer concise and relevant to the question.
  Include relevant source file paths and line numbers if possible, based *only* on the provided context metadata.

  Context:
  ---------------------
  {context}
  ---------------------

  Question: {question}

  Answer:` | The template used to format the final query when RAG is enabled. It will be form |
| `context_management.prompt_template_path` | path |  | — | Optional path to a custom prompt template file. Overrides the string above. |
| `context_management.rag_retrieval_k` | integer |  | `3` | Default number of documents to retrieve for RAG. |
| `context_management.reserved_response_tokens` | integer |  | `500` | Number of tokens to leave free in the context window for the model's response. |
| `context_management.minimum_history_messages` | integer |  | `1` | **Not applied.** No code reads this key, so truncation does not honour it. |
| `context_management.user_retained_messages_count` | integer |  | `5` | Prioritizes keeping the N most recent user messages (and their preceding assista |
| `context_management.max_chars_per_user_item` | integer |  | `40000000` | A safeguard character limit for a single user-provided context item. The default |

### `context_management.inclusion_priority`

A comma-separated list defining the order in which context components are added to the prompt. Gives fine-grained control over the final prompt's structure. Valid Components: "system_history", "explicitly_staged", "user_items_active", "history_chat", "final_user_query". Default: "system_history,explicitly_staged,user_items_active,history_chat,final_user_query"

### `context_management.truncation_priority`

A comma-separated list defining the order in which context types are removed to meet token limits. Controls what information is sacrificed when the context is too long. Valid Components: "history_chat", "user_items_active", "rag_in_query", "explicitly_staged". Default: "history_chat,user_items_active,rag_in_query,explicitly_staged"

### `context_management.default_prompt_template`

The template used to format the final query when RAG is enabled. It will be formatted with `{context}` (retrieved documents) and `{question}` (the user's query). To instruct the LLM on how to use the provided RAG context.

### `context_management.user_retained_messages_count`

Prioritizes keeping the N most recent user messages (and their preceding assistant responses) during truncation.

### `context_management.max_chars_per_user_item`

A safeguard character limit for a single user-provided context item. The default is very large to accommodate large documents.

## 📊 Observability & Cost Tracking

API usage tracking, cost estimation, and latency metrics.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `observability.enabled` | boolean |  | `True` | Top-level observability enable (affects all observability features) |
| `observability.cost_tracking.enabled` | boolean |  | `True` | Enable recording of API usage and cost estimation. Budget monitoring and usage a *(when `observability.enabled == true`)* |
| `observability.cost_tracking.db_path` | path |  | `~/.llmcore/costs.db` | Path to SQLite database for cost records. Persistent storage for usage analytics *(when `observability.enabled == true && observability.cost_tracking.enabled == true`)* |
| `observability.cost_tracking.retention_days` | integer |  | `90` | Days to retain cost records (0 = forever). Manage database size. *(when `observability.enabled == true && observability.cost_tracking.enabled == true`)* |
| `observability.cost_tracking.log_to_console` | boolean |  | `False` | Log usage records to console. Real-time visibility during development. *(when `observability.enabled == true && observability.cost_tracking.enabled == true`)* |
| `observability.cost_tracking.track_latency` | boolean |  | `True` | Record request latency with usage records. Performance monitoring. *(when `observability.enabled == true && observability.cost_tracking.enabled == true`)* |

### `observability.cost_tracking.enabled`

Enable recording of API usage and cost estimation. Budget monitoring and usage analytics.

### `observability.cost_tracking.db_path`

Path to SQLite database for cost records. Persistent storage for usage analytics.

## 🎯 Autonomous: Core & Goals

Autonomous operation — goal management and decomposition.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `autonomous.enabled` | boolean |  | `True` | Master switch — set to false to disable all autonomous capabilities |
| `autonomous.goals.persist_goals` | boolean |  | `True` | Enable persistent goal storage across sessions *(when `autonomous.enabled == true`)* |
| `autonomous.goals.storage_path` | path |  | `~/.local/share/llmcore/goals.json` | Path to goals storage file (JSON format). Supports ~ expansion and ${ENV_VAR} su *(when `autonomous.enabled == true && autonomous.goals.persist_goals == true`)* |
| `autonomous.goals.auto_decompose` | boolean |  | `True` | Automatically decompose high-level goals into sub-goals via LLM *(when `autonomous.enabled == true`)* |
| `autonomous.goals.max_sub_goals` | integer |  | `10` | Maximum number of sub-goals per parent goal (1–50) *(when `autonomous.enabled == true`)* |
| `autonomous.goals.max_goal_depth` | integer |  | `4` | Maximum nesting depth for goal hierarchies (1–10) *(when `autonomous.enabled == true`)* |
| `autonomous.goals.max_attempts_per_goal` | integer |  | `10` | Maximum retry attempts before marking a goal as failed (1–100) *(when `autonomous.enabled == true`)* |
| `autonomous.goals.base_cooldown_seconds` | integer |  | `60` | Base cooldown between retry attempts in seconds (exponential backoff) *(when `autonomous.enabled == true`)* |
| `autonomous.goals.max_cooldown_seconds` | integer |  | `3600` | Maximum cooldown cap in seconds for exponential backoff *(when `autonomous.enabled == true`)* |

### `autonomous.goals.storage_path`

Path to goals storage file (JSON format). Supports ~ expansion and ${ENV_VAR} substitution.

## 💓 Autonomous: Heartbeat

Periodic task scheduler for autonomous operation.

*Visible when*: `autonomous.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `autonomous.heartbeat.enabled` | boolean |  | `True` | Enable the heartbeat task scheduler *(when `autonomous.enabled == true`)* |
| `autonomous.heartbeat.base_interval` | integer |  | `60` | Base heartbeat interval in seconds (1–3600) *(when `autonomous.heartbeat.enabled == true`)* |
| `autonomous.heartbeat.max_concurrent_tasks` | integer |  | `3` | Maximum number of heartbeat tasks running concurrently (1–20) *(when `autonomous.heartbeat.enabled == true`)* |

## 🚨 Autonomous: Escalation

Human escalation framework — webhook and file notification channels.

*Visible when*: `autonomous.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `autonomous.escalation.enabled` | boolean |  | `True` | Enable human escalation *(when `autonomous.enabled == true`)* |
| `autonomous.escalation.auto_resolve_below` | enum |  | `advisory` | Auto-resolve escalations below this level without human intervention. Levels (as *(when `autonomous.escalation.enabled == true`)* |
| `autonomous.escalation.dedup_window` | integer |  | `300` | Deduplication window in seconds — identical escalations within this window are s *(when `autonomous.escalation.enabled == true`)* |
| `autonomous.escalation.webhook.enabled` | boolean |  | `False` |  *(when `autonomous.escalation.enabled == true`)* |
| `autonomous.escalation.webhook.url` | url |  | `${ESCALATION_WEBHOOK_URL}` |  *(when `autonomous.escalation.webhook.enabled == true`)* |
| `autonomous.escalation.webhook.headers.Authorization` | string |  | `Bearer ${WEBHOOK_TOKEN}` |  *(when `autonomous.escalation.webhook.enabled == true`)* |
| `autonomous.escalation.file.enabled` | boolean |  | `True` |  *(when `autonomous.escalation.enabled == true`)* |
| `autonomous.escalation.file.path` | path |  | `~/.local/share/llmcore/escalations.log` |  *(when `autonomous.escalation.file.enabled == true`)* |

### `autonomous.escalation.auto_resolve_below`

Auto-resolve escalations below this level without human intervention. Levels (ascending severity): debug, info, advisory, action, urgent, critical

**Options:**

- `debug`: Debug
- `info`: Info
- `advisory`: Advisory
- `action`: Action
- `urgent`: Urgent
- `critical`: Critical

### `autonomous.escalation.dedup_window`

Deduplication window in seconds — identical escalations within this window are suppressed (0 = no deduplication, max 86400)

## 📟 Autonomous: Resource Monitoring

Hardware limits, API cost limits, and token budgets.

*Visible when*: `autonomous.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `autonomous.resources.enabled` | boolean |  | `True` | Enable resource monitoring *(when `autonomous.enabled == true`)* |
| `autonomous.resources.check_interval` | integer |  | `30` | Resource check interval in seconds (5–600) *(when `autonomous.resources.enabled == true`)* |
| `autonomous.resources.max_cpu_percent` | float |  | `80.0` | Hardware limits *(when `autonomous.resources.enabled == true`)* |
| `autonomous.resources.max_memory_percent` | float |  | `80.0` |  *(when `autonomous.resources.enabled == true`)* |
| `autonomous.resources.max_temperature_c` | float |  | `75.0` |  *(when `autonomous.resources.enabled == true`)* |
| `autonomous.resources.min_disk_free_gb` | float |  | `1.0` |  *(when `autonomous.resources.enabled == true`)* |
| `autonomous.resources.max_hourly_cost_usd` | float |  | `1.0` | API cost limits (USD) *(when `autonomous.resources.enabled == true`)* |
| `autonomous.resources.max_daily_cost_usd` | float |  | `10.0` |  *(when `autonomous.resources.enabled == true`)* |
| `autonomous.resources.max_hourly_tokens` | integer |  | `100000` | Token limits *(when `autonomous.resources.enabled == true`)* |
| `autonomous.resources.max_daily_tokens` | integer |  | `1000000` |  *(when `autonomous.resources.enabled == true`)* |

## 🔄 Autonomous: Context Synthesis

Adaptive context window management for autonomous sessions.

*Visible when*: `autonomous.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `autonomous.context.max_context_tokens` | integer |  | `100000` | Maximum tokens for the synthesized context window *(when `autonomous.enabled == true`)* |
| `autonomous.context.compression_threshold` | float |  | `0.75` | Compression triggers when context usage exceeds this fraction (0.0–1.0) *(when `autonomous.enabled == true`)* |
| `autonomous.context.prioritization_strategy` | enum |  | `recency_relevance` | Context prioritization strategy: recency_relevance — balance recency and semanti *(when `autonomous.enabled == true`)* |

### `autonomous.context.prioritization_strategy`

Context prioritization strategy: recency_relevance — balance recency and semantic relevance (default) relevance_only    — rank purely by semantic similarity recency_only      — rank purely by temporal proximity

**Options:**

- `recency_relevance`: Recency + Relevance (balanced)
- `relevance_only`: Relevance Only
- `recency_only`: Recency Only

## 🪄 Grimoire Control Plane

The grimoire control plane (0.52.0) supplying EVERY agent prompt (spells) and
the builtin tool contracts (runes). Grimoire is a **hard dependency**: with no
configuration the packaged `llmcore-builtin` pack loads as the base layer and
agents work out of the box. Overlay layers compose lowest → highest precedence
as `bundled < extra packs < admin < user…` (highest layer defining a spell id
wins). **Fail-loud**: overlay layers load strict, and startup validation
renders every required template — a broken override raises `ConfigError`
naming the template, spell, winning layer, and cause. There is never a silent
fallback (the pre-0.52 f-string fallbacks are deleted).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `grimoire.admin_repo_path` | string |  | `""` | Optional read-only admin overlay layer (above bundled/extra packs, below user) |
| `grimoire.user_repo_paths` | list[string] |  | `[]` | Ordered user overlay roots, lowest → highest precedence; the LAST one is the writable layer |
| `grimoire.extra_pack_paths` | list[string] |  | `[]` | Additional read-only packs layered ABOVE bundled and BELOW admin/user (hosts like wairu register their bundled packs here) |
| `grimoire.prompt_map` | table |  | `{}` | llmcore template id → spell id overrides (merged over the built-in `DEFAULT_TEMPLATE_MAP`) |
| `grimoire.strict` | boolean |  | `True` | Strict conjure — a missing required variable raises instead of rendering blank |
| `grimoire.validate_on_startup` | boolean |  | `True` | With overlays configured, render every required template at init and hard-fail on any error |
| `grimoire.metrics.enabled` | boolean |  | `False` | Persist prompt-usage telemetry to JSONL |
| `grimoire.metrics.path` | string |  | `""` | JSONL path (default: `~/.local/state/llmcore/prompt_usage.jsonl`) |

```toml
[grimoire]
# Zero config → bundled pack only. Add an overlay to override prompts by id:
user_repo_paths = ["~/.config/llmcore/grimoire"]
strict = true
validate_on_startup = true
# prompt_map = { thinking_prompt = "my/cognitive/think" }

[grimoire.metrics]
enabled = false
```

## 🛡️ Moderation

Content-moderation policy and gateway, built by `llmcore.moderation.build_moderation_policy()` and `build_moderation_gateway()`. llmcore does not call these itself: a host application builds the gateway from this table and applies it to its own inputs and outputs. With `enabled = false` `build_moderation_gateway()` returns `None`; when enabled, a gateway that cannot be built (no API key, missing `openai` package, unknown provider) raises instead.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `moderation.enabled` | boolean |  | `false` | Build a gateway. When `false` or absent, `build_moderation_gateway()` returns `None`. |
| `moderation.provider` | enum |  | `openai` | Gateway implementation: `openai` (the OpenAI moderation endpoint) or `noop`. Any other value raises `ConfigError`. |
| `moderation.model` | string |  | `omni-moderation-latest` | Moderation model sent to the OpenAI gateway. |
| `moderation.fail_safe` | boolean |  | `true` | When the gateway call fails (timeout, auth, transport) treat the content as blocked. `false` lets content through on a gateway failure and logs it. |
| `moderation.default_action` | enum |  | `block` | What a policy match does: `block`, or `warn` (the content passes and the decision is reported). Any other value is treated as `block` with a warning. |
| `moderation.timeout` | float |  | `30.0` | Gateway request timeout in seconds. |
| `moderation.max_retries` | integer |  | `2` | Retries performed by the OpenAI SDK client for the gateway call. |
| `moderation.api_key` | secret |  | *(unset)* | API key for the OpenAI gateway. When unset, `api_key_env_var` is read, then `OPENAI_API_KEY`. |
| `moderation.api_key_env_var` | string |  | *(unset)* | Environment variable holding the gateway API key. When unset or empty, `OPENAI_API_KEY` is used. |
| `moderation.base_url` | url |  | *(unset)* | Base URL for the OpenAI gateway client. Unset uses the OpenAI SDK default. Not listed in the default config. |
| `moderation.default_threshold` | float |  | *(unset)* | Score from 0.0 to 1.0 applied to categories not listed in `[moderation.thresholds]`. When unset, those categories follow the provider's own per-category flag. |
| `moderation.thresholds` | table |  | *(unset)* | Per-category score thresholds, inclusive, 0.0 to 1.0. A listed category triggers on its score alone and ignores the provider's flag. Category names are snake_case, for example `violence`, `self_harm`, `self_harm_intent`, `harassment_threatening`, `violence_graphic`. |

```toml
[moderation]
enabled = true
default_action = "block"
default_threshold = 0.9

[moderation.thresholds]
violence = 0.8
self_harm = 0.5
```

## 🤖 Agents: Core

Agent execution limits and sandbox mode selection.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.max_iterations` | integer |  | `10` | Default maximum iterations for agent loops |
| `agents.default_timeout` | integer |  | `600` | Default timeout for agent tasks (in seconds) |
| `agents.sandbox.mode` | enum |  | `docker` | Sandbox mode determines which backend to use for isolation. - docker: Use Docker |
| `agents.sandbox.fallback_enabled` | boolean |  | `True` | Enable fallback to VM if primary mode fails (only applies to hybrid mode) *(when `agents.sandbox.mode == 'hybrid'`)* |

### `agents.sandbox.mode`

Sandbox mode determines which backend to use for isolation. - docker: Use Docker containers (recommended for most use cases) - vm: Use SSH to a dedicated VM (for high-security scenarios) - hybrid: Try Docker first, fall back to VM if Docker unavailable

**Options:**

- `docker`: Docker (recommended)
- `vm`: VM (high-security)
- `hybrid`: Hybrid (Docker → VM fallback)

## 🐳 Agents: Sandbox Docker

Docker container settings for isolated agent code execution.

*Visible when*: `agents.sandbox.mode != 'vm'`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.sandbox.docker.enabled` | boolean |  | `True` | Enable Docker sandbox support *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.image` | string |  | `python:3.11-slim` | Default Docker image for sandbox containers. Should be a Python image with neces *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.image_whitelist` | list |  | `['python:3.*-slim', 'python:3.*-bookworm', 'llmcore-sandbox:*']` | Whitelist of allowed Docker images (glob patterns supported). Only images matchi *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.full_access_label` | string |  | `llmcore.sandbox.full_access=true` | Docker label that grants FULL access level. Containers with this label bypass to *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.full_access_name_patterns` | list |  | `['llmcore-trusted-*']` | **Not applied.** The sandbox loader does not read this key; it reads `full_access_name_pattern`. *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.full_access_name_pattern` | string |  | `*-full-access` | Glob matched against the sandbox image name; a matching image runs with FULL access. Not listed in the default config. *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.memory_limit` | string |  | `1g` | Memory limit for containers (Docker memory limit format). *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.cpu_limit` | float |  | `2.0` | CPU limit for containers (number of CPU cores). *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.timeout_seconds` | integer |  | `600` | Default timeout for operations in seconds. *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.network_enabled` | boolean |  | `False` | **Not applied.** The sandbox loader does not read this key; a container gets network access only when `agents.sandbox.docker.host` is set. *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.host` | string |  | *(unset)* | URL of a remote Docker daemon, for example `tcp://192.168.1.100:2375`. Unset uses the local Docker socket. Environment variable: `LLMCORE_AGENTS_SANDBOX_DOCKER_HOST` (single underscores). *(when `agents.sandbox.mode != 'vm'`)* |
| `agents.sandbox.docker.docker_host` | string |  | *(unset)* | **Not applied.** A name older configs may carry. The sandbox loader reads `agents.sandbox.docker.host`. *(when `agents.sandbox.mode != 'vm'`)* |

### `agents.sandbox.docker.image`

Default Docker image for sandbox containers. Should be a Python image with necessary tools.

**Dynamic discovery** (`docker_python_images`):

  List locally available Docker images suitable for sandbox
  - Command: `docker images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -iE 'python|llmcore|sandbox|ubuntu|debian' | sort -u | head -30`
  - Populates: suggestions
  - Merge: prepend
  - Condition: `variables.has_docker`

### `agents.sandbox.docker.image_whitelist`

Whitelist of allowed Docker images (glob patterns supported). Only images matching these patterns can be used.

### `agents.sandbox.docker.full_access_label`

Docker label that grants FULL access level. Containers with this label bypass tool restrictions.

### `agents.sandbox.docker.network_enabled`

Not applied. The sandbox loader builds its Docker settings from `enabled`, `image`, `image_whitelist`, `full_access_label`, `full_access_name_pattern`, `host`, `auto_pull`, `memory_limit`, `cpu_limit` and `timeout_seconds`; `network_enabled` is not among them. Network access is granted only when `agents.sandbox.docker.host` is set.

## 🖥️ Agents: Sandbox VM

SSH-based VM sandbox for high-security agent execution.

*Visible when*: `agents.sandbox.mode != 'docker'`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.sandbox.vm.enabled` | boolean |  | `False` | Enable VM sandbox support (requires SSH access to a VM). |
| `agents.sandbox.vm.host` | string |  | — | VM host address. *(when `agents.sandbox.vm.enabled == true`)* |
| `agents.sandbox.vm.port` | port |  | `22` | SSH port. *(when `agents.sandbox.vm.enabled == true`)* |
| `agents.sandbox.vm.username` | string |  | `agent` | SSH username. *(when `agents.sandbox.vm.enabled == true`)* |
| `agents.sandbox.vm.private_key_path` | path |  | — | Path to SSH private key file. WARNING: Use SSH agent or environment variable in  *(when `agents.sandbox.vm.enabled == true && agents.sandbox.vm.use_ssh_agent == false`)* |
| `agents.sandbox.vm.known_hosts_path` | path |  | — | known_hosts file that holds the VM's SSH host key, read in addition to ~/.ssh/kn *(when `agents.sandbox.vm.enabled == true`)* |
| `agents.sandbox.vm.use_ssh_agent` | boolean |  | `False` | Use SSH agent for authentication instead of key file. *(when `agents.sandbox.vm.enabled == true`)* |
| `agents.sandbox.vm.full_access_hosts` | list |  | — | List of hosts that grant FULL access level. VMs in this list bypass tool restric *(when `agents.sandbox.vm.enabled == true`)* |
| `agents.sandbox.vm.timeout_seconds` | integer |  | `600` | Default timeout for operations in seconds. *(when `agents.sandbox.vm.enabled == true`)* |
| `agents.sandbox.vm.working_directory` | path |  | `/tmp/llmcore_sandbox` | Working directory on the VM. *(when `agents.sandbox.vm.enabled == true`)* |

### `agents.sandbox.vm.private_key_path`

Path to SSH private key file. WARNING: Use SSH agent or environment variable in production.

### `agents.sandbox.vm.known_hosts_path`

known_hosts file that holds the VM's SSH host key, read in addition to ~/.ssh/known_hosts. The connection is refused when the VM's key is in neither file or differs from the recorded one. Leave empty to use ~/.ssh/known_hosts only.

### `agents.sandbox.vm.full_access_hosts`

List of hosts that grant FULL access level. VMs in this list bypass tool restrictions.

## 📂 Agents: Sandbox Volumes & Tools

Volume mounts, tool access control, and output tracking.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.sandbox.volumes.share_path` | path |  | `~/.llmcore/agent_share` | Host path for shared data that persists across sandbox instances. This directory |
| `agents.sandbox.volumes.outputs_path` | path |  | `~/.llmcore/agent_outputs` | Host path for agent output files. Files saved here persist after sandbox cleanup |
| `agents.sandbox.tools.allowed` | list |  | `['execute_shell', 'execute_python', 'save_file', 'load_file', 'replace_in_file', 'append_to_file', 'list_files', 'file_exists', 'delete_file', 'create_directory', 'get_state', 'set_state', 'list_state', 'get_sandbox_info', 'get_recorded_files', 'semantic_search', 'episodic_search', 'calculator', 'finish', 'human_approval']` | List of tools allowed for RESTRICTED access level sandboxes. FULL access sandbox |
| `agents.sandbox.tools.denied` | list |  | — | List of tools explicitly denied for all access levels. These tools are never ava |
| `agents.sandbox.output_tracking.enabled` | boolean |  | `True` | Enable persistent tracking of agent outputs. |
| `agents.sandbox.output_tracking.max_log_entries` | integer |  | `1000` | Maximum number of execution log entries per run. |
| `agents.sandbox.output_tracking.max_run_age_days` | integer |  | `30` | Maximum age of runs to keep (in days). 0 = keep forever. |
| `agents.sandbox.output_tracking.max_runs` | integer |  | `100` | Maximum number of runs to keep. 0 = no limit. |

### `agents.sandbox.volumes.share_path`

Host path for shared data that persists across sandbox instances. This directory is mounted read-write in sandboxes.

### `agents.sandbox.volumes.outputs_path`

Host path for agent output files. Files saved here persist after sandbox cleanup.

### `agents.sandbox.tools.allowed`

List of tools allowed for RESTRICTED access level sandboxes. FULL access sandboxes bypass this restriction.

### `agents.sandbox.tools.denied`

List of tools explicitly denied for all access levels. These tools are never available, even for FULL access.

## ⚡ Agents: Circuit Breaker

Detect and interrupt failing agent loops.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.circuit_breaker.enabled` | boolean |  | `True` | Enable circuit breaker protection |
| `agents.circuit_breaker.max_iterations` | integer |  | `15` | Maximum iterations (overrides agent max_iterations as hard limit) *(when `agents.circuit_breaker.enabled == true`)* |
| `agents.circuit_breaker.max_same_errors` | integer |  | `3` | Trip after N identical consecutive errors *(when `agents.circuit_breaker.enabled == true`)* |
| `agents.circuit_breaker.max_execution_time_seconds` | integer |  | `1800` | Trip after N seconds of total execution time *(when `agents.circuit_breaker.enabled == true`)* |
| `agents.circuit_breaker.max_total_cost` | float |  | `25.0` | Trip if total cost exceeds this amount (USD) *(when `agents.circuit_breaker.enabled == true`)* |
| `agents.circuit_breaker.progress_stall_threshold` | integer |  | `5` | Trip if progress stalls for N iterations (no output change) *(when `agents.circuit_breaker.enabled == true`)* |
| `agents.circuit_breaker.progress_stall_tolerance` | float |  | `0.01` | Progress similarity tolerance (0.0 = exact match, 1.0 = any difference) *(when `agents.circuit_breaker.enabled == true`)* |

## 🎭 Agents: Activity System

XML-based structured output for models without native tool/function calling.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.activities.enabled` | boolean |  | `True` | Enable activity system as fallback for models without native tool support |
| `agents.activities.fallback_to_native_tools` | boolean |  | `True` | Fall back to native tools if activity parsing fails *(when `agents.activities.enabled == true`)* |
| `agents.activities.max_per_iteration` | integer |  | `10` | Maximum activities per LLM output iteration *(when `agents.activities.enabled == true`)* |
| `agents.activities.max_total` | integer |  | `100` | Maximum total activities per session *(when `agents.activities.enabled == true`)* |
| `agents.activities.default_timeout_seconds` | integer |  | `60` | Default timeout for activity execution (seconds) *(when `agents.activities.enabled == true`)* |
| `agents.activities.total_timeout_seconds` | integer |  | `300` | Total timeout for activity loop (seconds) *(when `agents.activities.enabled == true`)* |
| `agents.activities.stop_on_error` | boolean |  | `False` | Stop processing activities on first error *(when `agents.activities.enabled == true`)* |
| `agents.activities.parallel_execution` | boolean |  | `False` | Execute activities in parallel when possible *(when `agents.activities.enabled == true`)* |
| `agents.activities.max_observation_length` | integer |  | `4000` | Maximum observation length in characters *(when `agents.activities.enabled == true`)* |

## ✅ Agents: Capability Check

Pre-flight capability validation before agent execution.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.capability_check.enabled` | boolean |  | `True` | Enable pre-flight capability checking |
| `agents.capability_check.use_model_cards` | boolean |  | `True` | Consult model card registry for capability information *(when `agents.capability_check.enabled == true`)* |
| `agents.capability_check.use_runtime_query` | boolean |  | `True` | Use runtime query to verify capabilities (if model card not found) *(when `agents.capability_check.enabled == true`)* |
| `agents.capability_check.strict_mode` | boolean |  | `False` | Strict mode: fail if model doesn't support required capabilities When false, fal *(when `agents.capability_check.enabled == true`)* |
| `agents.capability_check.suggest_alternatives` | boolean |  | `True` | Suggest alternative models if capability check fails *(when `agents.capability_check.enabled == true`)* |

### `agents.capability_check.strict_mode`

Strict mode: fail if model doesn't support required capabilities When false, falls back to activity system for non-tool models

## 👤 Agents: Human-in-the-Loop

Human approval workflows for sensitive agent operations.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.hitl.enabled` | boolean |  | `True` | Enable HITL approval system |
| `agents.hitl.global_risk_threshold` | enum |  | `medium` | Global risk threshold for requiring approval *(when `agents.hitl.enabled == true`)* |
| `agents.hitl.default_timeout_seconds` | integer |  | `300` | Default timeout for approval requests (seconds) *(when `agents.hitl.enabled == true`)* |
| `agents.hitl.timeout_policy` | enum |  | `reject` | Policy when approval times out *(when `agents.hitl.enabled == true`)* |
| `agents.hitl.batch_similar_requests` | boolean |  | `True` | Batch similar approval requests *(when `agents.hitl.enabled == true`)* |
| `agents.hitl.audit_logging_enabled` | boolean |  | `True` | Enable audit logging of all approval decisions *(when `agents.hitl.enabled == true`)* |
| `agents.hitl.audit_log_path` | path |  | `~/.llmcore/logs/hitl_audit.jsonl` | Path for HITL audit log (JSONL format) *(when `agents.hitl.enabled == true && agents.hitl.audit_logging_enabled == true`)* |

### `agents.hitl.global_risk_threshold`

Global risk threshold for requiring approval

**Options:**

- `low`: Low
- `medium`: Medium
- `high`: High
- `critical`: Critical

### `agents.hitl.timeout_policy`

Policy when approval times out

**Options:**

- `reject`: Reject (safest)
- `approve`: Auto-approve
- `escalate`: Escalate

## 🔀 Agents: Model Routing

This table is not applied. No agent loop chooses its model from it, and `llmcore.agents.routing.ModelRouter`, the class it was written for, is not called by any loop and does not read it. The model for `chat()` and for an agent's model calls is chosen by the top-level [`[routing]`](#routing) section: pools, lanes and failover. The keys remain so that a configuration file that has them still loads.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.routing.enabled` | boolean |  | `True` | **Not applied.** Nothing reads this key. Models are chosen by the top-level `[routing]` section. |
| `agents.routing.strategy` | enum |  | `cost_optimized` | **Not applied.** Nothing reads this key. Models are chosen by the top-level `[routing]` section. |
| `agents.routing.fallback_enabled` | boolean |  | `True` | **Not applied.** Nothing reads this key. Models are chosen by the top-level `[routing]` section. |
| `agents.routing.tiers.fast` | list |  | `[]` | **Not applied.** Nothing reads this key. Models are chosen by the top-level `[routing]` section. |
| `agents.routing.tiers.balanced` | list |  | `[]` | **Not applied.** Nothing reads this key. Models are chosen by the top-level `[routing]` section. |
| `agents.routing.tiers.capable` | list |  | `[]` | **Not applied.** Nothing reads this key. Models are chosen by the top-level `[routing]` section. |

### `agents.routing.strategy`

Not applied. The accepted values are listed so that a file that sets the key still validates.

**Options:**

- `cost_optimized`: Cost Optimized
- `quality_optimized`: Quality Optimized
- `latency_optimized`: Latency Optimized

## 🎯 Agents: Goal Classification

Complexity classification for fast-path routing and iteration limits.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.goals.classifier_enabled` | boolean |  | `True` | Enable goal complexity classification When enabled, goals are analyzed before ex |
| `agents.goals.use_llm_fallback` | boolean |  | `False` | Use LLM for uncertain classifications Falls back to LLM when heuristic confidenc *(when `agents.goals.classifier_enabled == true`)* |
| `agents.goals.heuristic_confidence_threshold` | float |  | `0.9` | Confidence threshold for heuristic classification If heuristic confidence is bel *(when `agents.goals.classifier_enabled == true`)* |
| `agents.goals.trivial_max_iterations` | integer |  | `1` | Maximum iterations by complexity level These override max_iterations based on go *(when `agents.goals.classifier_enabled == true`)* |
| `agents.goals.simple_max_iterations` | integer |  | `5` |  *(when `agents.goals.classifier_enabled == true`)* |
| `agents.goals.moderate_max_iterations` | integer |  | `10` |  *(when `agents.goals.classifier_enabled == true`)* |
| `agents.goals.complex_max_iterations` | integer |  | `15` |  *(when `agents.goals.classifier_enabled == true`)* |

### `agents.goals.classifier_enabled`

Enable goal complexity classification When enabled, goals are analyzed before execution to determine complexity.

### `agents.goals.use_llm_fallback`

Use LLM for uncertain classifications Falls back to LLM when heuristic confidence is below threshold. Slower but more accurate for edge cases.

### `agents.goals.heuristic_confidence_threshold`

Confidence threshold for heuristic classification If heuristic confidence is below this, uses LLM fallback (if enabled).

### `agents.goals.trivial_max_iterations`

Maximum iterations by complexity level These override max_iterations based on goal complexity.

## ⚡ Agents: Fast Path

Fast-path executor for trivial goals — bypasses full cognitive cycle.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.fast_path.enabled` | boolean |  | `True` | Enable fast-path for trivial goals When enabled, trivial goals (like "hello") sk |
| `agents.fast_path.cache_enabled` | boolean |  | `True` | Use cached responses for identical/similar queries *(when `agents.fast_path.enabled == true`)* |
| `agents.fast_path.cache_max_entries` | integer |  | `100` | Maximum cache entries *(when `agents.fast_path.enabled == true && agents.fast_path.cache_enabled == true`)* |
| `agents.fast_path.cache_ttl_seconds` | integer |  | `3600` | Cache TTL in seconds (1 hour default) *(when `agents.fast_path.enabled == true && agents.fast_path.cache_enabled == true`)* |
| `agents.fast_path.templates_enabled` | boolean |  | `True` | Use template responses for known trivial patterns *(when `agents.fast_path.enabled == true`)* |
| `agents.fast_path.max_response_time_ms` | integer |  | `5000` | Maximum response time before timeout (milliseconds) *(when `agents.fast_path.enabled == true`)* |
| `agents.fast_path.temperature` | float |  | `0.7` | Temperature for fast-path LLM calls *(when `agents.fast_path.enabled == true`)* |
| `agents.fast_path.max_tokens` | integer |  | `500` | Maximum tokens for fast-path responses *(when `agents.fast_path.enabled == true`)* |
| `agents.fast_path.fallback_on_timeout` | boolean |  | `True` | Fall back to full cognitive cycle on timeout *(when `agents.fast_path.enabled == true`)* |

### `agents.fast_path.enabled`

Enable fast-path for trivial goals When enabled, trivial goals (like "hello") skip the full cognitive cycle.

## 🧬 Agents: Darwin Enhancements

Failure learning, TDD support, and multi-attempt arbiter.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.darwin.enabled` | boolean |  | `True` | Enable Darwin agent enhancements When false, Darwin uses basic cognitive cycle w |
| `agents.darwin.failure_learning.enabled` | boolean |  | `True` | Enable failure learning system When true, failures are logged and retrieved for  *(when `agents.darwin.enabled == true`)* |
| `agents.darwin.failure_learning.backend` | enum |  | `sqlite` | Storage backend for failure logs - sqlite: File-based storage (recommended for d *(when `agents.darwin.enabled == true && agents.darwin.failure_learning.enabled == true`)* |
| `agents.darwin.failure_learning.db_path` | path |  | `~/.local/share/llmcore/failures.db` | SQLite database path (used when backend = "sqlite") *(when `agents.darwin.failure_learning.enabled == true && agents.darwin.failure_learning.backend == 'sqlite'`)* |
| `agents.darwin.failure_learning.db_url` | string |  | — | PostgreSQL connection URL (used when backend = "postgres") postgresql://user:pas *(when `agents.darwin.failure_learning.enabled == true && agents.darwin.failure_learning.backend == 'postgres'`)* |
| `agents.darwin.failure_learning.max_failures_to_retrieve` | integer |  | `5` | Maximum number of similar failures to retrieve before planning Higher values pro *(when `agents.darwin.failure_learning.enabled == true`)* |
| `agents.darwin.failure_learning.postgres.min_pool_size` | integer |  | `2` | Minimum number of connections in pool *(when `agents.darwin.failure_learning.backend == 'postgres'`)* |
| `agents.darwin.failure_learning.postgres.max_pool_size` | integer |  | `10` | Maximum number of connections in pool *(when `agents.darwin.failure_learning.backend == 'postgres'`)* |
| `agents.darwin.failure_learning.postgres.table_prefix` | string |  | — | Table name prefix (useful for multi-tenant deployments) *(when `agents.darwin.failure_learning.backend == 'postgres'`)* |
| `agents.darwin.tdd.enabled` | boolean |  | `False` | Enable TDD workflow When true, tests are generated before implementation code. *(when `agents.darwin.enabled == true`)* |
| `agents.darwin.tdd.default_framework` | enum |  | `pytest` | Default test framework *(when `agents.darwin.tdd.enabled == true`)* |
| `agents.darwin.tdd.min_tests` | integer |  | `5` | Minimum number of tests to generate *(when `agents.darwin.tdd.enabled == true`)* |
| `agents.darwin.tdd.max_iterations` | integer |  | `3` | Maximum TDD iteration cycles (generate tests → code → verify → retry) *(when `agents.darwin.tdd.enabled == true`)* |
| `agents.darwin.arbiter.enabled` | boolean |  | `False` | Enable multi-attempt generation When true, generates N candidates and uses arbit *(when `agents.darwin.enabled == true`)* |
| `agents.darwin.arbiter.num_candidates` | integer |  | `3` | Number of candidates to generate Higher values increase quality but also cost an *(when `agents.darwin.arbiter.enabled == true`)* |
| `agents.darwin.arbiter.temperatures` | list |  | `[0.3, 0.7, 1.0]` | Temperature values for candidate generation Different temperatures produce diver *(when `agents.darwin.arbiter.enabled == true`)* |
| `agents.darwin.arbiter.use_llm_arbiter` | boolean |  | `True` | Use LLM-based arbiter for selection When true, uses LLM to score and select best *(when `agents.darwin.arbiter.enabled == true`)* |
| `agents.darwin.arbiter.scoring.correctness` | float |  | `0.5` |  *(when `agents.darwin.arbiter.enabled == true`)* |
| `agents.darwin.arbiter.scoring.completeness` | float |  | `0.3` |  *(when `agents.darwin.arbiter.enabled == true`)* |
| `agents.darwin.arbiter.scoring.style` | float |  | `0.2` |  *(when `agents.darwin.arbiter.enabled == true`)* |

### `agents.darwin.enabled`

Enable Darwin agent enhancements When false, Darwin uses basic cognitive cycle without enhancements.

### `agents.darwin.failure_learning.enabled`

Enable failure learning system When true, failures are logged and retrieved for future reference. When false, failure learning is disabled (no-op).

### `agents.darwin.failure_learning.backend`

Storage backend for failure logs - sqlite: File-based storage (recommended for development) - postgres: PostgreSQL database (recommended for production)

**Options:**

- `sqlite`: SQLite (development)
- `postgres`: PostgreSQL (production)

### `agents.darwin.failure_learning.db_url`

PostgreSQL connection URL (used when backend = "postgres") postgresql://user:password@host:port/database

### `agents.darwin.failure_learning.max_failures_to_retrieve`

Maximum number of similar failures to retrieve before planning Higher values provide more context but increase prompt size.

### `agents.darwin.tdd.default_framework`

Default test framework

**Options:**

- `pytest`: pytest
- `unittest`: unittest
- `jest`: Jest (JavaScript)

### `agents.darwin.arbiter.enabled`

Enable multi-attempt generation When true, generates N candidates and uses arbiter to select best.

### `agents.darwin.arbiter.num_candidates`

Number of candidates to generate Higher values increase quality but also cost and latency.

### `agents.darwin.arbiter.temperatures`

Temperature values for candidate generation Different temperatures produce diverse solutions.

### `agents.darwin.arbiter.use_llm_arbiter`

Use LLM-based arbiter for selection When true, uses LLM to score and select best candidate. When false, uses simple heuristics.

## 🔍 Agents: Observability

Structured event logging, metrics, replay, sinks, and performance.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.observability.enabled` | boolean |  | `True` | Master switch for the entire observability system. Quickly disable all observabi |
| `agents.observability.events.enabled` | boolean |  | `True` | Enable/disable structured event logging to file. Capture detailed execution trac *(when `agents.observability.enabled == true`)* |
| `agents.observability.events.log_path` | path |  | `~/.llmcore/events.jsonl` | Path to the JSONL file where events are written. Persistent storage for executio *(when `agents.observability.enabled == true && agents.observability.events.enabled == true`)* |
| `agents.observability.events.min_severity` | enum |  | `info` | Filter events by minimum severity level. Control verbosity of event logging. *(when `agents.observability.enabled == true && agents.observability.events.enabled == true`)* |
| `agents.observability.events.categories` | list |  | — | Whitelist of event categories to capture. Selectively enable/disable logging for *(when `agents.observability.enabled == true && agents.observability.events.enabled == true`)* |
| `agents.observability.events.rotation.strategy` | enum |  | `size` | Rotation strategy: "none", "daily", "size", "both" - none: No rotation, single f *(when `agents.observability.events.enabled == true`)* |
| `agents.observability.events.rotation.max_size_mb` | integer |  | `100` | Maximum log file size in MB before rotation (if strategy includes "size"). *(when `agents.observability.events.enabled == true`)* |
| `agents.observability.events.rotation.max_files` | integer |  | `10` | Number of rotated log files to keep. 0 = keep all. *(when `agents.observability.events.enabled == true`)* |
| `agents.observability.events.rotation.compress` | boolean |  | `True` | Compress rotated files with gzip. *(when `agents.observability.events.enabled == true`)* |
| `agents.observability.buffer.enabled` | boolean |  | `True` | Enable write buffering for better performance. Batch multiple events before writ *(when `agents.observability.enabled == true`)* |
| `agents.observability.buffer.size` | integer |  | `100` | Maximum number of events to buffer before flushing. Balance between I/O efficien *(when `agents.observability.enabled == true && agents.observability.buffer.enabled == true`)* |
| `agents.observability.buffer.flush_interval_seconds` | integer |  | `5` | Maximum time (seconds) to hold events before flushing. Ensure events are persist *(when `agents.observability.buffer.enabled == true`)* |
| `agents.observability.buffer.flush_on_shutdown` | boolean |  | `True` | Flush all buffered events when agent shuts down. Prevent data loss on graceful s *(when `agents.observability.buffer.enabled == true`)* |
| `agents.observability.metrics.enabled` | boolean |  | `True` | Enable/disable execution metrics collection. Track performance, cost, and usage  *(when `agents.observability.enabled == true`)* |
| `agents.observability.metrics.collect` | list |  | — | Whitelist of metric types to collect. Control which metrics are tracked. - "iter *(when `agents.observability.metrics.enabled == true`)* |
| `agents.observability.metrics.track_cost` | boolean |  | `True` | Enable estimated cost calculation for LLM calls. Budget monitoring and optimizat *(when `agents.observability.metrics.enabled == true`)* |
| `agents.observability.metrics.track_tokens` | boolean |  | `True` | Track input/output token counts per call. Usage analysis and optimization. *(when `agents.observability.metrics.enabled == true`)* |
| `agents.observability.metrics.latency_percentiles` | list |  | `[50, 90, 95, 99]` | Percentiles to calculate for latency metrics. Understand latency distribution (p *(when `agents.observability.metrics.enabled == true`)* |
| `agents.observability.replay.enabled` | boolean |  | `True` | Enable execution replay functionality. Debug and analyze past executions step-by *(when `agents.observability.enabled == true`)* |
| `agents.observability.replay.cache_enabled` | boolean |  | `True` | Cache parsed events in memory for faster replay. Speed up repeated replay operat *(when `agents.observability.replay.enabled == true`)* |
| `agents.observability.replay.cache_max_executions` | integer |  | `50` | Maximum number of executions to cache. Limit memory usage. *(when `agents.observability.replay.enabled == true && agents.observability.replay.cache_enabled == true`)* |
| `agents.observability.sinks.file_enabled` | boolean |  | `True` | Primary sink - writes to JSONL file (configured above in events.log_path) *(when `agents.observability.enabled == true`)* |
| `agents.observability.sinks.memory_enabled` | boolean |  | `False` | Store events in memory for debugging/testing. Inspect events without file I/O du *(when `agents.observability.enabled == true`)* |
| `agents.observability.sinks.memory_max_events` | integer |  | `1000` | Maximum events to keep in memory sink. 0 = unlimited. *(when `agents.observability.sinks.memory_enabled == true`)* |
| `agents.observability.sinks.callback_enabled` | boolean |  | `False` | Call a user-defined function for each event. Custom integrations (e.g., send to  *(when `agents.observability.enabled == true`)* |
| `agents.observability.performance.async_logging` | boolean |  | `True` | Write events asynchronously to avoid blocking execution. Minimize observability  *(when `agents.observability.enabled == true`)* |
| `agents.observability.performance.sampling_rate` | float |  | `1.0` | Sample rate for high-frequency events (0.0 to 1.0). Reduce volume for very activ *(when `agents.observability.enabled == true`)* |
| `agents.observability.performance.max_event_data_bytes` | integer |  | `10000` | Maximum size (bytes) for event data fields. Prevent huge events from bloating lo *(when `agents.observability.enabled == true`)* |
| `agents.observability.performance.overhead_warning_threshold_percent` | integer |  | `5` | Warn if logging overhead exceeds this percentage of execution time. Detect perfo *(when `agents.observability.enabled == true`)* |

### `agents.observability.enabled`

Master switch for the entire observability system. Quickly disable all observability features without changing other settings.

### `agents.observability.events.enabled`

Enable/disable structured event logging to file. Capture detailed execution traces for debugging and analysis.

### `agents.observability.events.log_path`

Path to the JSONL file where events are written. Persistent storage for execution events. Events are written as newline-delimited JSON (JSONL/NDJSON).

### `agents.observability.events.min_severity`

Filter events by minimum severity level. Control verbosity of event logging.

**Options:**

- `debug`: Debug
- `info`: Info
- `warning`: Warning
- `error`: Error
- `critical`: Critical

### `agents.observability.events.categories`

Whitelist of event categories to capture. Selectively enable/disable logging for specific event types. "metric", "memory", "sandbox", "rag" Empty list means log ALL categories.

### `agents.observability.events.rotation.strategy`

Rotation strategy: "none", "daily", "size", "both" - none: No rotation, single file grows indefinitely - daily: Rotate at midnight each day - size: Rotate when file exceeds max_size_mb - both: Rotate on either condition

**Options:**

- `none`: No rotation
- `daily`: Daily
- `size`: By size
- `both`: Daily + size

### `agents.observability.buffer.enabled`

Enable write buffering for better performance. Batch multiple events before writing to reduce I/O overhead.

### `agents.observability.buffer.size`

Maximum number of events to buffer before flushing. Balance between I/O efficiency and data freshness.

### `agents.observability.buffer.flush_interval_seconds`

Maximum time (seconds) to hold events before flushing. Ensure events are persisted even during low activity.

### `agents.observability.buffer.flush_on_shutdown`

Flush all buffered events when agent shuts down. Prevent data loss on graceful shutdown.

### `agents.observability.metrics.enabled`

Enable/disable execution metrics collection. Track performance, cost, and usage statistics.

### `agents.observability.metrics.collect`

Whitelist of metric types to collect. Control which metrics are tracked. - "iterations": Cognitive loop iterations - "llm_calls": LLM API calls (latency, tokens, cost) - "activities": Tool/activity executions - "hitl": Human approval metrics - "errors": Error counts and types - "duration": Execution timing - "tokens": Token usage - "cost": Estimated costs Empty list means collect ALL metrics.

### `agents.observability.metrics.track_cost`

Enable estimated cost calculation for LLM calls. Budget monitoring and optimization.

### `agents.observability.metrics.latency_percentiles`

Percentiles to calculate for latency metrics. Understand latency distribution (p50, p95, p99).

### `agents.observability.replay.enabled`

Enable execution replay functionality. Debug and analyze past executions step-by-step. Requires events.enabled = true

### `agents.observability.replay.cache_enabled`

Cache parsed events in memory for faster replay. Speed up repeated replay operations.

### `agents.observability.sinks.memory_enabled`

Store events in memory for debugging/testing. Inspect events without file I/O during development. WARNING: Memory usage grows with event count. Use only for debugging.

### `agents.observability.sinks.callback_enabled`

Call a user-defined function for each event. Custom integrations (e.g., send to external monitoring). Callback must be registered programmatically, this just enables it.

### `agents.observability.performance.async_logging`

Write events asynchronously to avoid blocking execution. Minimize observability overhead on agent performance.

### `agents.observability.performance.sampling_rate`

Sample rate for high-frequency events (0.0 to 1.0). Reduce volume for very active agents. Lifecycle and error events are never sampled.

### `agents.observability.performance.max_event_data_bytes`

Maximum size (bytes) for event data fields. Prevent huge events from bloating log files. Large data is truncated with "[TRUNCATED]" marker.

### `agents.observability.performance.overhead_warning_threshold_percent`

Warn if logging overhead exceeds this percentage of execution time. Detect performance problems from observability.

## 🧰 Agents: Tool Inventory

Compact tool summaries placed in the agent's cognitive prompts, and an optional cap on the number of full provider-native tool schemas sent with THINK requests.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `agents.tool_inventory.enabled` | boolean |  | `true` | Add the tool inventory to cognitive prompts. |
| `agents.tool_inventory.max_description_chars` | integer |  | `180` | Maximum description length per inventory entry, in characters. Valid range 20 to 4000. |
| `agents.tool_inventory.include_parameters` | boolean |  | `false` | Include each tool's full parameter schema in its inventory entry. |
| `agents.tool_inventory.max_native_tool_schemas` | integer |  | *(unset)* | Maximum native tool schemas sent with a THINK request. Unset sends every loaded schema; `0` sends none, leaving textual ReAct and activity execution. |

## 🔬 Semantiscan: Core & Database

RAG/ingestion engine — database and vector backend configuration.

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.enabled` | boolean |  | `True` | Top-level semantiscan enablement flag (for future use) |
| `semantiscan.database.type` | enum |  | `chromadb` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.database.collection_name` | string |  | `default_semantiscan` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.database.vector_backend` | enum |  | `llmcore` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.database.user_id` | string |  | `project_123` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.database.namespace` | string |  | `dev` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.database.enable_hybrid_search` | boolean |  | `True` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.database.path` | path |  | `~/.llmcore/chroma_db` | type = "chromadb"  # Currently only ChromaDB is supported by semantiscan Default *(when `semantiscan.enabled == true`)* |

### `semantiscan.database.type`

**Options:**

- `chromadb`: ChromaDB

### `semantiscan.database.vector_backend`

**Options:**

- `llmcore`: llmcore (unified)
- `chromadb`: ChromaDB (standalone)

### `semantiscan.database.path`

type = "chromadb"  # Currently only ChromaDB is supported by semantiscan Default path - should be synchronized with llmcore's vector storage path

## 🗃️ Semantiscan: Metadata Store

External metadata store for ingestion history and Git tracking.

*Visible when*: `semantiscan.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.metadata_store.enable` | boolean |  | `False` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.metadata_store.type` | enum |  | `sqlite` |  *(when `semantiscan.metadata_store.enable == true`)* |
| `semantiscan.metadata_store.path` | path |  | `~/.local/share/semantiscan/metadata.db` |  *(when `semantiscan.metadata_store.enable == true && semantiscan.metadata_store.type == 'sqlite'`)* |
| `semantiscan.metadata_store.connection_string` | string |  | — |  *(when `semantiscan.metadata_store.enable == true && semantiscan.metadata_store.type == 'postgresql'`)* |
| `semantiscan.metadata_store.table_name` | string |  | `chunk_metadata` | Primary table for storing rich chunk metadata *(when `semantiscan.metadata_store.enable == true`)* |
| `semantiscan.metadata_store.ingestion_log_table_name` | string |  | `ingestion_log` | Table for tracking ingestion state per repo/branch *(when `semantiscan.metadata_store.enable == true`)* |
| `semantiscan.metadata_store.file_history_table_name` | string |  | `file_history` | Table for tracking file changes per commit ('historical_delta' mode) *(when `semantiscan.metadata_store.enable == true`)* |

### `semantiscan.metadata_store.type`

**Options:**

- `sqlite`: SQLite
- `postgresql`: PostgreSQL

## 🧲 Semantiscan: Embeddings

Embedding model configurations for chunking ingestion.

*Visible when*: `semantiscan.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.embeddings.default_model` | string |  | `sentence_transformer_local` |  |
| `semantiscan.embeddings.models.sentence_transformer_local.provider` | string |  | `sentence-transformers` |  |
| `semantiscan.embeddings.models.sentence_transformer_local.model_name` | string |  | `all-MiniLM-L6-v2` |  |
| `semantiscan.embeddings.models.sentence_transformer_local.device` | enum |  | `cpu` |  |
| `semantiscan.embeddings.models.sentence_transformer_local.max_request_tokens` | integer |  | `8000` |  |
| `semantiscan.embeddings.models.sentence_transformer_local.base_url` | string |  | — |  |
| `semantiscan.embeddings.models.sentence_transformer_local.tokenizer_name` | string |  | — |  |
| `semantiscan.embeddings.models.sentence_transformer_local.uses_doc_query_prefixes` | boolean |  | `False` |  |
| `semantiscan.embeddings.models.sentence_transformer_local.query_prefix` | string |  | — |  |
| `semantiscan.embeddings.models.sentence_transformer_local.document_prefix` | string |  | — |  |
| `semantiscan.embeddings.models.openai_ada.provider` | string |  | `openai` |  |
| `semantiscan.embeddings.models.openai_ada.model_name` | string |  | `text-embedding-ada-002` |  |
| `semantiscan.embeddings.models.openai_ada.device` | string |  | `cpu` |  |
| `semantiscan.embeddings.models.openai_ada.api_key_env` | string |  | `OPENAI_API_KEY` |  |
| `semantiscan.embeddings.models.openai_ada.max_request_tokens` | integer |  | `8000` |  |
| `semantiscan.embeddings.models.openai_ada.base_url` | string |  | — |  |
| `semantiscan.embeddings.models.openai_ada.tokenizer_name` | string |  | `cl100k_base` |  |
| `semantiscan.embeddings.models.openai_ada.uses_doc_query_prefixes` | boolean |  | `False` |  |
| `semantiscan.embeddings.models.openai_ada.query_prefix` | string |  | — |  |
| `semantiscan.embeddings.models.openai_ada.document_prefix` | string |  | — |  |
| `semantiscan.embeddings.models.openai_large.provider` | string |  | `openai` |  |
| `semantiscan.embeddings.models.openai_large.model_name` | string |  | `text-embedding-3-large` |  |
| `semantiscan.embeddings.models.openai_large.device` | string |  | `cpu` |  |
| `semantiscan.embeddings.models.openai_large.api_key_env` | string |  | `OPENAI_API_KEY` |  |
| `semantiscan.embeddings.models.openai_large.max_request_tokens` | integer |  | `8000` |  |
| `semantiscan.embeddings.models.openai_large.base_url` | string |  | — |  |
| `semantiscan.embeddings.models.openai_large.tokenizer_name` | string |  | `cl100k_base` |  |
| `semantiscan.embeddings.models.openai_large.uses_doc_query_prefixes` | boolean |  | `False` |  |
| `semantiscan.embeddings.models.openai_large.query_prefix` | string |  | — |  |
| `semantiscan.embeddings.models.openai_large.document_prefix` | string |  | — |  |
| `semantiscan.embeddings.models.ollama_nomic.provider` | string |  | `ollama` |  |
| `semantiscan.embeddings.models.ollama_nomic.model_name` | string |  | `nomic-embed-text:latest` |  |
| `semantiscan.embeddings.models.ollama_nomic.device` | string |  | `cpu` |  |
| `semantiscan.embeddings.models.ollama_nomic.api_key_env` | string |  | — |  |
| `semantiscan.embeddings.models.ollama_nomic.max_request_tokens` | integer |  | `2048` |  |
| `semantiscan.embeddings.models.ollama_nomic.base_url` | url |  | `http://localhost:11434` |  |
| `semantiscan.embeddings.models.ollama_nomic.tokenizer_name` | string |  | — |  |
| `semantiscan.embeddings.models.ollama_nomic.uses_doc_query_prefixes` | boolean |  | `False` |  |
| `semantiscan.embeddings.models.ollama_nomic.query_prefix` | string |  | — |  |
| `semantiscan.embeddings.models.ollama_nomic.document_prefix` | string |  | — |  |

### `semantiscan.embeddings.models.sentence_transformer_local.device`

**Options:**

- `cpu`: CPU
- `cuda`: NVIDIA GPU (CUDA)
- `mps`: Apple Silicon (MPS)

### `semantiscan.embeddings.models.ollama_nomic.model_name`

**Dynamic discovery** (`ollama_live_models`):

  Fetch locally pulled Ollama models
  - Command: `curl -sf http://localhost:11434/api/tags 2>/dev/null`
  - Populates: suggestions
  - Merge: replace
  - Condition: `variables.has_ollama`

## ✂️ Semantiscan: Chunking

File type parsing and chunking strategies for ingestion.

*Visible when*: `semantiscan.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.chunking.default_strategy` | enum |  | `RecursiveSplitter` |  |
| `semantiscan.chunking.strategies.python_code.extensions` | list |  | `['.py', '.pyw']` |  |
| `semantiscan.chunking.strategies.python_code.grammar` | string |  | `Python3` |  |
| `semantiscan.chunking.strategies.python_code.entry_points` | list |  | `['funcdef', 'async_funcdef', 'classdef', 'decorated']` |  |
| `semantiscan.chunking.strategies.python_code.parser` | string |  | — |  |
| `semantiscan.chunking.strategies.python_code.method` | string |  | — |  |
| `semantiscan.chunking.strategies.python_code.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.python_code.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.java_code.extensions` | list |  | `['.java']` |  |
| `semantiscan.chunking.strategies.java_code.grammar` | string |  | `Java` |  |
| `semantiscan.chunking.strategies.java_code.entry_points` | list |  | `['methodDeclaration', 'classDeclaration', 'interfaceDeclaration']` |  |
| `semantiscan.chunking.strategies.java_code.parser` | string |  | — |  |
| `semantiscan.chunking.strategies.java_code.method` | string |  | — |  |
| `semantiscan.chunking.strategies.java_code.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.java_code.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.cpp_code.extensions` | list |  | `['.cpp', '.cc', '.cxx', '.hpp', '.h', '.hxx']` |  |
| `semantiscan.chunking.strategies.cpp_code.grammar` | string |  | `CPP14` |  |
| `semantiscan.chunking.strategies.cpp_code.entry_points` | list |  | `['functionDefinition', 'classSpecifier']` |  |
| `semantiscan.chunking.strategies.cpp_code.parser` | string |  | — |  |
| `semantiscan.chunking.strategies.cpp_code.method` | string |  | — |  |
| `semantiscan.chunking.strategies.cpp_code.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.cpp_code.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.go_code.extensions` | list |  | `['.go']` |  |
| `semantiscan.chunking.strategies.go_code.grammar` | string |  | `Golang` |  |
| `semantiscan.chunking.strategies.go_code.entry_points` | list |  | `['functionDecl', 'methodDecl', 'typeSpec']` |  |
| `semantiscan.chunking.strategies.go_code.parser` | string |  | — |  |
| `semantiscan.chunking.strategies.go_code.method` | string |  | — |  |
| `semantiscan.chunking.strategies.go_code.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.go_code.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.yaml_format.extensions` | list |  | `['.yaml', '.yml']` |  |
| `semantiscan.chunking.strategies.yaml_format.grammar` | string |  | — |  |
| `semantiscan.chunking.strategies.yaml_format.entry_points` | list |  | — |  |
| `semantiscan.chunking.strategies.yaml_format.parser` | string |  | `PyYAML` |  |
| `semantiscan.chunking.strategies.yaml_format.method` | string |  | — |  |
| `semantiscan.chunking.strategies.yaml_format.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.yaml_format.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.json_format.extensions` | list |  | `['.json']` |  |
| `semantiscan.chunking.strategies.json_format.grammar` | string |  | — |  |
| `semantiscan.chunking.strategies.json_format.entry_points` | list |  | — |  |
| `semantiscan.chunking.strategies.json_format.parser` | string |  | `json` |  |
| `semantiscan.chunking.strategies.json_format.method` | string |  | — |  |
| `semantiscan.chunking.strategies.json_format.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.json_format.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.toml_format.extensions` | list |  | `['.toml']` |  |
| `semantiscan.chunking.strategies.toml_format.grammar` | string |  | — |  |
| `semantiscan.chunking.strategies.toml_format.entry_points` | list |  | — |  |
| `semantiscan.chunking.strategies.toml_format.parser` | string |  | `tomli` |  |
| `semantiscan.chunking.strategies.toml_format.method` | string |  | — |  |
| `semantiscan.chunking.strategies.toml_format.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.toml_format.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.xml_format.extensions` | list |  | `['.xml']` |  |
| `semantiscan.chunking.strategies.xml_format.grammar` | string |  | — |  |
| `semantiscan.chunking.strategies.xml_format.entry_points` | list |  | — |  |
| `semantiscan.chunking.strategies.xml_format.parser` | string |  | `xml.etree.ElementTree` |  |
| `semantiscan.chunking.strategies.xml_format.method` | string |  | — |  |
| `semantiscan.chunking.strategies.xml_format.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.xml_format.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.markdown_agnostic.extensions` | list |  | `['.md', '.markdown']` |  |
| `semantiscan.chunking.strategies.markdown_agnostic.grammar` | string |  | — |  |
| `semantiscan.chunking.strategies.markdown_agnostic.entry_points` | list |  | — |  |
| `semantiscan.chunking.strategies.markdown_agnostic.parser` | string |  | — |  |
| `semantiscan.chunking.strategies.markdown_agnostic.method` | string |  | `RecursiveSplitter` |  |
| `semantiscan.chunking.strategies.markdown_agnostic.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.markdown_agnostic.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.text_agnostic.extensions` | list |  | `['.txt']` |  |
| `semantiscan.chunking.strategies.text_agnostic.grammar` | string |  | — |  |
| `semantiscan.chunking.strategies.text_agnostic.entry_points` | list |  | — |  |
| `semantiscan.chunking.strategies.text_agnostic.parser` | string |  | — |  |
| `semantiscan.chunking.strategies.text_agnostic.method` | string |  | `RecursiveSplitter` |  |
| `semantiscan.chunking.strategies.text_agnostic.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.text_agnostic.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.logs_agnostic.extensions` | list |  | `['.log']` |  |
| `semantiscan.chunking.strategies.logs_agnostic.grammar` | string |  | — |  |
| `semantiscan.chunking.strategies.logs_agnostic.entry_points` | list |  | — |  |
| `semantiscan.chunking.strategies.logs_agnostic.parser` | string |  | — |  |
| `semantiscan.chunking.strategies.logs_agnostic.method` | string |  | `LineSplitter` |  |
| `semantiscan.chunking.strategies.logs_agnostic.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.logs_agnostic.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.strategies.rst_agnostic.extensions` | list |  | `['.rst']` |  |
| `semantiscan.chunking.strategies.rst_agnostic.grammar` | string |  | — |  |
| `semantiscan.chunking.strategies.rst_agnostic.entry_points` | list |  | — |  |
| `semantiscan.chunking.strategies.rst_agnostic.parser` | string |  | — |  |
| `semantiscan.chunking.strategies.rst_agnostic.method` | string |  | `RecursiveSplitter` |  |
| `semantiscan.chunking.strategies.rst_agnostic.strategy_sequence` | list |  | — |  |
| `semantiscan.chunking.strategies.rst_agnostic.hybrid_content` | boolean |  | `False` |  |
| `semantiscan.chunking.parameters.RecursiveSplitter.chunk_size` | integer |  | `1000` |  |
| `semantiscan.chunking.parameters.RecursiveSplitter.chunk_overlap` | integer |  | `150` |  |
| `semantiscan.chunking.parameters.LineSplitter.lines_per_chunk` | integer |  | `50` |  |
| `semantiscan.chunking.parameters.SubChunker.chunk_size` | integer |  | `500` |  |
| `semantiscan.chunking.parameters.SubChunker.chunk_overlap` | integer |  | `50` |  |

### `semantiscan.chunking.default_strategy`

**Options:**

- `RecursiveSplitter`: RecursiveSplitter
- `LineSplitter`: LineSplitter

## 📥 Semantiscan: Ingestion

Ingestion pipeline behaviour and Git-aware modes.

*Visible when*: `semantiscan.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.ingestion.embedding_workers` | integer |  | `4` |  |
| `semantiscan.ingestion.batch_size` | integer |  | `100` |  |
| `semantiscan.ingestion.git.enabled` | boolean |  | `False` |  |
| `semantiscan.ingestion.git.default_ref` | string |  | `main` |  *(when `semantiscan.ingestion.git.enabled == true`)* |
| `semantiscan.ingestion.git.ingestion_mode` | enum |  | `snapshot` |  *(when `semantiscan.ingestion.git.enabled == true`)* |
| `semantiscan.ingestion.git.historical_start_ref` | string |  | — |  *(when `semantiscan.ingestion.git.enabled == true`)* |
| `semantiscan.ingestion.git.enable_commit_analysis` | boolean |  | `False` |  *(when `semantiscan.ingestion.git.enabled == true`)* |
| `semantiscan.ingestion.git.enable_commit_llm_analysis` | boolean |  | `False` |  *(when `semantiscan.ingestion.git.enabled == true && semantiscan.ingestion.git.enable_commit_analysis == true`)* |
| `semantiscan.ingestion.git.commit_llm_provider_key` | string |  | — |  *(when `semantiscan.ingestion.git.enable_commit_llm_analysis == true`)* |
| `semantiscan.ingestion.git.commit_llm_prompt_template` | string |  | — |  *(when `semantiscan.ingestion.git.enable_commit_llm_analysis == true`)* |
| `semantiscan.ingestion.git.commit_message_filter_regex` | list |  | — |  *(when `semantiscan.ingestion.git.enabled == true`)* |

### `semantiscan.ingestion.git.ingestion_mode`

**Options:**

- `snapshot`: Snapshot
- `historical`: Historical
- `historical_delta`: Historical Delta
- `incremental`: Incremental

## 💬 Semantiscan: LLM

LLM configuration for query answering and advanced features.

*Visible when*: `semantiscan.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.llm.default_provider` | string |  | `ollama_llama3` |  |
| `semantiscan.llm.prompt_template_path` | path |  | — |  |
| `semantiscan.llm.enable_query_rewriting` | boolean |  | `False` |  |
| `semantiscan.llm.query_rewrite_provider_key` | string |  | — |  |
| `semantiscan.llm.show_sources_in_text` | boolean |  | `True` |  |
| `semantiscan.llm.tokenizer_name` | string |  | — |  |
| `semantiscan.llm.context_buffer` | integer |  | `200` |  |
| `semantiscan.llm.providers.ollama_llama3.provider` | string |  | `ollama` |  |
| `semantiscan.llm.providers.ollama_llama3.model_name` | string |  | `llama3:8b` |  |
| `semantiscan.llm.providers.ollama_llama3.base_url` | url |  | `http://localhost:11434` |  |
| `semantiscan.llm.providers.ollama_llama3.api_key_env` | string |  | — |  |
| `semantiscan.llm.providers.ollama_llama3.tokenizer_name` | string |  | — |  |
| `semantiscan.llm.providers.ollama_llama3.context_buffer` | integer |  | `250` |  |
| `semantiscan.llm.providers.ollama_llama3.parameters.temperature` | float |  | `0.5` |  |
| `semantiscan.llm.providers.ollama_llama3.parameters.num_ctx` | integer |  | `4096` |  |
| `semantiscan.llm.providers.ollama_llama3.parameters.top_p` | float |  | `0.9` |  |
| `semantiscan.llm.providers.openai_gpt4.provider` | string |  | `openai` |  |
| `semantiscan.llm.providers.openai_gpt4.model_name` | string |  | `gpt-4` |  |
| `semantiscan.llm.providers.openai_gpt4.base_url` | string |  | — |  |
| `semantiscan.llm.providers.openai_gpt4.api_key_env` | string |  | `OPENAI_API_KEY` |  |
| `semantiscan.llm.providers.openai_gpt4.tokenizer_name` | string |  | `cl100k_base` |  |
| `semantiscan.llm.providers.openai_gpt4.context_buffer` | integer |  | `200` |  |
| `semantiscan.llm.providers.openai_gpt4.parameters.temperature` | float |  | `0.2` |  |
| `semantiscan.llm.providers.openai_gpt4.parameters.max_tokens` | integer |  | `4000` |  |
| `semantiscan.llm.providers.openai_gpt4_turbo.provider` | string |  | `openai` |  |
| `semantiscan.llm.providers.openai_gpt4_turbo.model_name` | string |  | `gpt-4-turbo-preview` |  |
| `semantiscan.llm.providers.openai_gpt4_turbo.base_url` | string |  | — |  |
| `semantiscan.llm.providers.openai_gpt4_turbo.api_key_env` | string |  | `OPENAI_API_KEY` |  |
| `semantiscan.llm.providers.openai_gpt4_turbo.tokenizer_name` | string |  | `cl100k_base` |  |
| `semantiscan.llm.providers.openai_gpt4_turbo.context_buffer` | integer |  | `200` |  |
| `semantiscan.llm.providers.openai_gpt4_turbo.parameters.temperature` | float |  | `0.2` |  |
| `semantiscan.llm.providers.openai_gpt4_turbo.parameters.max_tokens` | integer |  | `4000` |  |

### `semantiscan.llm.providers.ollama_llama3.model_name`

**Dynamic discovery** (`ollama_live_models`):

  Fetch locally pulled Ollama models
  - Command: `curl -sf http://localhost:11434/api/tags 2>/dev/null`
  - Populates: suggestions
  - Merge: replace
  - Condition: `variables.has_ollama`

## 🔎 Semantiscan: Retrieval

RAG retrieval parameters — top_k, hybrid search, BM25.

*Visible when*: `semantiscan.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.retrieval.top_k` | integer |  | `10` |  |
| `semantiscan.retrieval.enable_hybrid_search` | boolean |  | `False` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.retrieval.bm25_k1` | float |  | `1.5` |  *(when `semantiscan.retrieval.enable_hybrid_search == true`)* |
| `semantiscan.retrieval.bm25_b` | float |  | `0.75` |  *(when `semantiscan.retrieval.enable_hybrid_search == true`)* |
| `semantiscan.retrieval.enrich_with_external_metadata` | boolean |  | `False` |  *(when `semantiscan.metadata_store.enable == true`)* |

## 📁 Semantiscan: File Discovery

File inclusion/exclusion rules during ingestion.

*Visible when*: `semantiscan.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.discovery.use_gitignore` | boolean |  | `True` |  |
| `semantiscan.discovery.excluded_dirs` | list |  | `['__pycache__', 'node_modules', '.git', 'venv', '.venv', 'build', 'dist', '.pytest_cache', '.mypy_cache', 'htmlcov', '.tox', '.eggs', '*.egg-info', 'target']` |  |
| `semantiscan.discovery.excluded_files` | list |  | `['.DS_Store', 'Thumbs.db', '*.pyc', '*.pyo', '*.pyd']` |  |

## 📝 Semantiscan: Logging

Semantiscan-specific logging (separate from unified logging).

*Visible when*: `semantiscan.enabled == true`

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `semantiscan.logging.log_level_console` | enum |  | `INFO` |  |
| `semantiscan.logging.log_file_enabled` | boolean |  | `False` |  *(when `semantiscan.enabled == true`)* |
| `semantiscan.logging.log_directory` | path |  | `~/.local/share/semantiscan/logs` |  *(when `semantiscan.logging.log_file_enabled == true`)* |
| `semantiscan.logging.log_filename_template` | string |  | `semantiscan_{timestamp:%Y%m%d_%H%M%S}.log` |  *(when `semantiscan.logging.log_file_enabled == true`)* |
| `semantiscan.logging.log_level_file` | enum |  | `DEBUG` |  *(when `semantiscan.logging.log_file_enabled == true`)* |
| `semantiscan.logging.log_format` | string |  | `%(asctime)s [%(levelname)-8s] %(name)-30s - %(message)s (%(filename)s:%(lineno)d)` |  *(when `semantiscan.logging.log_file_enabled == true`)* |

### `semantiscan.logging.log_level_console`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

### `semantiscan.logging.log_level_file`

**Options:**

- `DEBUG`: Debug
- `INFO`: Info
- `WARNING`: Warning
- `ERROR`: Error
- `CRITICAL`: Critical

## 🧪 Research

Web source collection by `llmcore.research` (`python -m llmcore.research`, `ResearchClient.from_config()`): search, fetch pages under a strict network policy, store snapshots and check quoted claims against them. It calls no language model. Fetching needs no configuration; search stays off until `search_provider` names a provider. Every key in `[research]` other than the three `search_*` keys and the `fetch` table is passed to `ResearchClient` as a constructor argument, so an unknown key raises `TypeError`. Guide: [Research_usage.md](Research_usage.md).

| Key | Type | Required | Default | Description |
|-----|------|----------|---------|-------------|
| `research.search_provider` | string |  | `""` | Name of the `[search_providers.<name>]` instance used for discovery. Empty disables search. Only a SearXNG instance, or a Serper instance that meets the conditions listed under [Search Provider: Serper.dev](#-search-provider-serperdev) together with a positive `search_max_metered_attempts`, is admitted. |
| `research.search_result_limit` | integer |  | `10` | Results requested per search. |
| `research.search_max_metered_attempts` | integer |  | `0` | Paid search attempts a job may make. `0` admits none, which rules out Serper. |
| `research.store_metered_limit` | integer |  | *(unset)* | Total paid search attempts allowed across all jobs that share one research store. Unset means no shared limit. Must be a non-negative integer. |
| `research.task_limit` | integer |  | `40` | Maximum tasks in one job; a job may ask for fewer. Must be positive. |
| `research.parallelism` | integer |  | `4` | Tasks run concurrently, further bounded by `research.fetch.global_concurrency`. Must be positive. |
| `research.passage_limit` | integer |  | `8000` | Maximum length in characters of a passage or quote requested from a snapshot. Must be positive. |
| `research.lease_s` | float |  | `120.0` | Seconds a worker's lease on a task lasts before another worker may take it. Must be positive. |
| `research.cancel_poll_s` | float |  | `0.5` | Longest interval in seconds between cancellation checks while a task runs. Must be positive. |
| `research.sqlite_timeout_s` | float |  | `10.0` | SQLite busy timeout in seconds for the ledger and the snapshot store. Must be positive. |
| `research.max_quote_chars` | integer |  | `300` | Maximum length of a claim's quoted evidence, in characters. Must be positive. |
| `research.max_source_age_s` | float |  | `0.0` | Maximum age in seconds of a source accepted when verifying a claim. `0` means no limit. |
| `research.fetch.allow_http` | boolean |  | `false` | Allow plain HTTP on port 80. With `false`, only HTTPS on port 443 is fetched. |
| `research.fetch.allowed_hosts` | list[string] |  | `[]` | Host names that may be fetched. Empty allows any public host; when set, only these hosts are fetched. |
| `research.fetch.max_bytes` | integer |  | `5242880` | Largest decoded response body kept, in bytes. |
| `research.fetch.max_wire_bytes` | integer |  | `26214400` | Largest encoded response read from the network, in bytes. |
| `research.fetch.max_header_bytes` | integer |  | `65536` | Largest response header block accepted, in bytes. |
| `research.fetch.max_redirects` | integer |  | `5` | Redirects followed per fetch. |
| `research.fetch.deadline_s` | float |  | `30.0` | Total time allowed for one fetch, in seconds. |
| `research.fetch.connect_timeout_s` | float |  | `5.0` | Connection timeout in seconds. |
| `research.fetch.read_timeout_s` | float |  | `10.0` | Read timeout in seconds. |
| `research.fetch.global_concurrency` | integer |  | `8` | Fetches in flight at once, across all jobs of the client. |
| `research.fetch.min_origin_interval_s` | float |  | `1.0` | Minimum seconds between requests to the same origin. |
| `research.fetch.robots_ttl_s` | float |  | `86400.0` | Seconds a fetched `robots.txt` is cached. |
| `research.fetch.robots_max_bytes` | integer |  | `524288` | Largest `robots.txt` read, in bytes. |
| `research.fetch.robots_overrides` | list[string] |  | `[]` | Host names whose `robots.txt` is not consulted. |
| `research.fetch.user_agent` | string |  | `llmcore-research/1.0` | User-Agent header. Must be a product token, optionally followed by `/version` and a comment. |
