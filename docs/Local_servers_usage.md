# Local model servers — usage guide

llmcore reaches three kinds of self-hosted model server through two provider
classes:

| Server | Provider `type` | Class | API llmcore speaks |
|---|---|---|---|
| Ollama | `ollama` | `OllamaProvider` | Ollama's REST API: `/api/chat`, `/api/tags`, `/api/show`, `/api/ps` |
| vLLM | `vllm` | `VLLMProvider` | OpenAI Chat Completions under `/v1`, plus vLLM's `/tokenize` |
| llama.cpp server | `vllm` | `VLLMProvider` | the same `/v1` routes, plus llama.cpp's `/apply-template` and `/tokenize` |

**llama.cpp has no provider of its own.** It is a mode of the `vllm`
provider: a `vllm`-type section that points at the llama.cpp server and sets
`chat_tokenizer = "llama_cpp"`. That key changes one thing: which endpoints
give exact token counts ([section 4](#4-llamacpp-through-the-vllm-provider)).
Every other request takes the vLLM code path.

> **How this guide was checked (2026-12-08).** The Ollama examples were run
> against a local Ollama 0.32.14 server with ollama-python 0.6.3, on both
> backends. No vLLM or llama.cpp server was available. Their examples were
> run on both transports against a mocked HTTP server that replays the
> request and response shapes of `tests/providers/test_vllm_provider.py`, so
> their output shows what llmcore does with such a reply and says nothing
> about a real server. Statements marked **verified live** for vLLM come from
> the run recorded in `CHANGELOG.md` under "Verified — vLLM against a live
> server" (a Colab L4 serving Qwen3-4B-Instruct-2507, 2026-11-16).

All snippets assume:

```python
from llmcore import LLMCore, ConfigError, ContextLengthError, ProviderError
from llmcore.models import Message, Role, Tool

WEATHER = Tool(
    name="get_weather",
    description="Current weather for a city.",
    parameters={"type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]},
)

llm = await LLMCore.create()
...
await llm.close()
```

`LLMCore.create()` reads the packaged defaults, then
`~/.config/llmcore/config.toml`, then the file named by `config_file_path=`,
then the environment, then the `config_overrides=` dictionary. Later sources
win. Call `close()` in a `finally` block: a script that raises before
`close()` may not exit.

---

## Contents

- [1. Pointing llmcore at a server](#1-pointing-llmcore-at-a-server)
- [2. Ollama](#2-ollama)
- [3. vLLM](#3-vllm)
- [4. llama.cpp (through the vllm provider)](#4-llamacpp-through-the-vllm-provider)
- [5. Comparison](#5-comparison)
- [6. Limits](#6-limits)

---

## 1. Pointing llmcore at a server

### Sections, types and instances

Each `[providers.<name>]` section builds one provider instance. `<name>` is
the instance name. It is also the provider type unless the section has a
`type` key, so `[providers.ollama]` and `[providers.vllm]` need no `type`
and any other name does:

```toml
[providers.box_a]
type = "vllm"
base_url = "http://localhost:8000/v1"
default_model = "Qwen/Qwen3-4B-Instruct-2507"

[providers.box_b]
type = "vllm"
base_url = "http://gpu-b:8000/v1"
default_model = "other/model"
```

Pick an instance per call by name, or with a target string
(`provider ":" [model] ["#" instance]`, see
[Routing — usage guide](Routing_usage.md#1-any-model-on-the-fly)):

```python
await llm.chat("hi", provider_name="box_a")           # box_a's default_model
await llm.chat("hi", provider_name="box_b", model_name="other/model")
await llm.chat("hi", target="box_b:other/model")      # instance:model
await llm.chat("hi", target="vllm:Qwen/Qwen3-4B-Instruct-2507#box_a")
print(llm.get_available_providers())
box_a = llm.get_provider("box_a")                     # the VLLMProvider object
```

```text
['ollama', 'box_a', 'box_b']
```

`ollama` is in that list because the packaged defaults carry a
`[providers.ollama]` section and set `llmcore.default_provider = "ollama"`.
With nothing else configured, `await llm.chat("hi")` goes to the local Ollama
server and its `default_model`.

A section that cannot be built is skipped. llmcore logs
`Provider '<name>' not configured: <reason>` at WARNING, leaves the name out
of `get_available_providers()`, and `llm.get_provider("<name>")` raises
`ConfigError`. The packaged config has sections for many providers, and each
one without a credential is skipped this way. `[providers.vllm]` ships
without a `base_url`, so the warning for `vllm` appears on every
`LLMCore.create()` until you set one.

A `vllm:` target with no `#instance` uses the instance named `vllm`. When
there is none, llmcore raises `ConfigError`. It cannot build a vLLM instance
on demand, because there is no `base_url` to build it from.

### Environment variables

| Variable | Effect |
|---|---|
| `OLLAMA_HOST` | Ollama server address, when `host` is not set |
| `OLLAMA_API_KEY` | Ollama bearer token, when `api_key` is not set |
| the variable named by `api_key_env_var` | API key of that section, when `api_key` is not set |
| `<NAME>_API_KEY` | API key of a section whose name differs from its type and that sets neither `api_key` nor `api_key_env_var`. `[providers.box_a]` reads `BOX_A_API_KEY`. `[providers.vllm]` reads no variable unless `api_key_env_var` names one |
| `LLMCORE_<PATH>` | any key of a section that already exists |

For `LLMCORE_<PATH>`, write the key path in upper case and join its parts
with single underscores:

```bash
export LLMCORE_PROVIDERS_VLLM_BASE_URL="http://localhost:8000/v1"  # providers.vllm.base_url
export LLMCORE_PROVIDERS_VLLM_TRANSPORT="httpx"                    # providers.vllm.transport
export LLMCORE_PROVIDERS_OLLAMA_NUM_CTX="32768"                    # providers.ollama.num_ctx
export LLMCORE_PROVIDERS_VLLM_FALLBACK_CONTEXT_LENGTH="16384"      # providers.vllm.fallback_context_length
```

Three rules decide whether such a variable takes effect:

- **The section must already exist**, in the packaged defaults
  (`[providers.ollama]` and `[providers.vllm]` both do) or in a config file.
  The key itself may be new. A variable cannot create an instance: with no
  `[providers.box_a]` section in a file, variables for `box_a` build nothing,
  and llmcore logs `Config for provider 'box_a_base_url' is not a dict.
  Skipping.`
- **An underscore inside an instance name is written twice.** The keys of
  `[providers.box_a]` are `LLMCORE_PROVIDERS_BOX__A_<KEY>`.
  `LLMCORE_PROVIDERS_BOX_A_TIMEOUT` does not reach that section.
- **Two underscores between levels work only for a key that already has a
  value** in the packaged defaults or in your config file:
  `LLMCORE_PROVIDERS__OLLAMA__DEFAULT_MODEL` sets `default_model`. For a key
  with no value yet that form is ignored without a message:
  `LLMCORE_PROVIDERS__VLLM__BASE_URL` does not set `base_url`.

---

## 2. Ollama

### Configure

```bash
pip install "namandu-llmcore[ollama]"     # installs ollama-python >= 0.6.3
ollama pull qwen3.5:4b            # llmcore's default model for this provider
```

`[providers.ollama]` (all keys optional; the two uncommented lines are the
packaged values):

```toml
[providers.ollama]
# host = "http://localhost:11434"
default_model = "qwen3.5:4b"
timeout = 240
# num_ctx = 32768
# backend = "sdk"
# keep_alive = "5m"
# models_cache_ttl = 60
# api_key = "..."
# api_key_env_var = "OLLAMA_API_KEY"
# tokenizer = "tiktoken_cl100k_base"
```

| Key | Default | Meaning |
|---|---|---|
| `host` | unset | Server address. Unset, the `sdk` backend lets ollama-python choose (`OLLAMA_HOST`, else `http://127.0.0.1:11434`) and the `httpx` backend uses `OLLAMA_HOST`, else `http://localhost:11434`. A value with no scheme gets `http://` on the `httpx` backend |
| `default_model` | `"qwen3.5:4b"` | Model used when a call names none |
| `timeout` | `240` in the packaged config | Seconds per request. With the key removed, the `httpx` backend uses 120 and ollama-python uses its own default |
| `num_ctx` | unset | Context window in tokens, sent with every request as `options.num_ctx`. See [Context length](#context-length) |
| `backend` | `"sdk"` | `"sdk"` (ollama-python) or `"httpx"` (direct REST). See [Transports](#transports) |
| `keep_alive` | unset | Sent with every request as `keep_alive` when set, for example `"10m"`. A per-call `keep_alive=` wins |
| `models_cache_ttl` | `60` | Seconds `get_models_details()` is cached. `0` or less disables the cache |
| `api_key` | unset | Sent as `Authorization: Bearer <key>`. When unset, read from the variable named by `api_key_env_var` |
| `api_key_env_var` | `"OLLAMA_API_KEY"` | Name of the environment variable that holds the key |
| `tokenizer` | `"tiktoken_cl100k_base"` | Estimator for `count_tokens()`: `tiktoken_<encoding>` or `"char_div_4"`. See [Token counting](#token-counting) |

The examples in this section name a small model explicitly, so they do not
depend on `default_model`:

```python
MODEL = "qwen3.5:0.8b"          # any pulled chat model
ollama = llm.get_provider("ollama")

reply = await llm.chat("Reply with the single word: pong",
                       provider_name="ollama", model_name=MODEL,
                       effort="none", temperature=0, max_tokens=8)
print(reply)
print(await llm.chat("Reply with the single word: pong",
                     target=f"ollama:{MODEL}?effort=none"))
```

```text
pong
pong
```

### Model discovery

`await ollama.get_models_details()` returns one `ModelDetails` for every model
the server has pulled, embedding models included. llmcore never pulls a
model.

| `ModelDetails` field | Source |
|---|---|
| `id` | the entry's `model` in `GET /api/tags` |
| `supports_tools`, `supports_vision`, `supports_reasoning` | `tools`, `vision` and `thinking` in the entry's `capabilities`. For a server whose `/api/tags` entries carry no `capabilities`, llmcore asks `POST /api/show` once per model, concurrently, and reports all three as `False` for a model whose request fails |
| `family`, `parameter_count`, `quantization_level`, `file_size_bytes` | `details.family`, `details.parameter_size`, `details.quantization_level`, `size` |
| `context_length` | `get_max_context_length(id)` at the time of the listing |
| `metadata` | `families`, `digest`, `trained_context_length`, `effective_context_length`, `embedding` (`True` for an embedding model) |

```python
models = await ollama.get_models_details()
m = next(d for d in models if d.id == MODEL)
print(m.supports_tools, m.supports_vision, m.supports_reasoning)
print(m.family, m.parameter_count, m.quantization_level)
print(m.metadata["trained_context_length"])
```

```text
True True True
qwen35 873.44M Q8_0
262144
```

The listing is cached per provider instance for `models_cache_ttl` seconds.

### Context length

Ollama loads a model with a context window of its own choosing, which can be
far smaller than the window the model was trained with, and it truncates a
longer prompt instead of rejecting it. llmcore therefore never raises
`ContextLengthError` for this provider. `ollama.get_max_context_length(model)`
reports the window the server will really give, from the first source that
has a value:

1. `num_ctx` from the config, capped at the trained window when that is known.
2. The window the server loaded the model with. llmcore reads it from
   `GET /api/ps` after the first completed call for a model and at every
   model listing that is not served from the cache.
3. The trained window the server reports (`details.context_length` in
   `/api/tags`, or `model_info.*.context_length` in `/api/show`).
4. The model card for `ollama` and that model name, then a built-in table of
   known models, looked up by full name and then by the part before `:`.
5. `4096`, with the warning
   `Unknown context length for Ollama model '<name>'. Using fallback: 4096.`

```python
await llm.chat("hi", provider_name="ollama", model_name=MODEL, effort="none")
print(ollama.get_max_context_length(MODEL))
```

```text
4096
```

The server used here loaded a model trained for 262,144 tokens with 4,096.
When the loaded window is smaller than the trained one, llmcore logs this
once per model at WARNING:

```text
Ollama runs 'qwen3.5:0.8b' with a 4096-token context (server default), not its trained 262144; longer prompts are truncated silently. Set num_ctx in [providers.ollama] (or OLLAMA_CONTEXT_LENGTH on the server).
```

Set `num_ctx` to fix it. With `num_ctx` set, llmcore sends it with every
request and does not read `/api/ps`. A per-call `num_ctx=8192` overrides the
configured value for that request.

`ModelDetails.context_length` is a snapshot taken at listing time and cached
for `models_cache_ttl` seconds. When the listing ran before the model was
loaded, it holds the trained window until the cache expires, while
`get_max_context_length()` already reports the loaded one. llmcore sizes the
prompt for `llm.chat()` from the listing, so without `num_ctx` the first
minute of a session can budget for the trained window.

### Token counting

Counts made before a call are estimates. Ollama has no tokenizer endpoint
that llmcore uses.

| Method | `tokenizer = "tiktoken_cl100k_base"` (default) | `tokenizer = "char_div_4"` |
|---|---|---|
| `await ollama.count_tokens(text)` | length of the tiktoken `cl100k_base` encoding | characters / 4, rounded up |
| `await ollama.count_message_tokens(messages)` | per message: 3 + tokens of the role + tokens of the content; plus 3 | per message: role and content estimated as above, plus 2; plus 1 |

`tokenizer` accepts any `tiktoken_<encoding>` name. An unknown value logs a
warning and falls back to `char_div_4`. Neither setting uses the model's own
tokenizer.

Exact counts come back with the response, from the server:

```python
messages = [Message(role=Role.USER, content="Reply with the single word: pong")]
print(await ollama.count_message_tokens(messages))        # estimate

response = await ollama.chat_completion(messages, model=MODEL, effort="none",
                                        temperature=0, max_tokens=8)
usage = ollama.extract_usage(response)                    # exact
print(usage["prompt_tokens"], usage["completion_tokens"], usage["finish_reason"])
```

```text
14
19 2 stop
```

`extract_usage()` returns `prompt_tokens` (`prompt_eval_count`),
`completion_tokens` (`eval_count`), `total_tokens`, `cached_tokens`
(`prompt_eval_cached_count`, `None` when the server sends none),
`finish_reason` (`done_reason`) and the server's `total_duration`,
`load_duration`, `prompt_eval_duration` and `eval_duration`.

### Chat, parameters and streaming

`llm.chat()` returns the reply text. `ollama.chat_completion(messages,
model=None, stream=False, tools=None, tool_choice=None, **kwargs)` returns
Ollama's own response dictionary (`response["message"]["content"]`), not the
OpenAI `choices` shape. Use `ollama.extract_response_content(response)` to
read it without depending on that.

Keyword arguments map onto the request like this:

| Keyword | Sent as |
|---|---|
| `max_tokens` | `options.num_predict` |
| `effort` | `think` (see [Thinking](#thinking)) |
| `format`, `keep_alive`, `think`, `logprobs`, `top_logprobs` | top-level fields of the same name |
| `temperature`, `top_p`, `top_k`, `num_ctx`, `num_predict`, `stop`, `seed`, `mirostat`, `mirostat_tau`, `mirostat_eta`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `repeat_last_n`, `tfs_z`, `typical_p`, `penalize_newline`, `num_batch`, `num_gpu`, `num_thread`, `num_keep`, `low_vram`, `use_mmap`, `use_mlock` | `options.<name>` |

Any other keyword makes `llm.chat()` raise `ValueError` (`Unsupported
parameter '<name>' for provider 'ollama'. ...`). `ollama.chat_completion()`
is looser: it logs a warning and sends the keyword inside `options`.

Images go in `Message.metadata["inline_images"]`, a list of base64 strings,
file paths, `bytes`, or dictionaries with a `data` key. They are sent as the
message's `images`.

Streaming:

```python
stream = await llm.chat("Count from 1 to 5, digits only.",
                        provider_name="ollama", model_name=MODEL, stream=True,
                        effort="none", temperature=0, max_tokens=24)
async for piece in stream:
    print(piece, end="", flush=True)
print()

last = None
async for chunk in await ollama.chat_completion(messages, model=MODEL,
                                                stream=True, effort="none"):
    text = ollama.extract_delta_content(chunk)     # "" on the last chunk
    last = chunk
print(last["done"], ollama.extract_usage(last)["prompt_tokens"])
```

```text
1, 2, 3, 4, 5
True 19
```

`llm.chat(stream=True)` yields text pieces. `chat_completion(stream=True)`
yields one dictionary per line of Ollama's newline-delimited JSON stream. The
last one has `done: true` and carries the usage counters, with no opt-in.

### Tool calls

Ollama needs no server flag for tools. The model must list the `tools`
capability (`ModelDetails.supports_tools`). A model without it is refused by
the server with a 400, which llmcore raises as `ProviderError`:
`Ollama API Error (HTTP 400): registry.ollama.ai/library/gemma3:270m does not
support tools`.

```python
messages = [Message(role=Role.USER,
                    content="What is the weather in Lisbon? Use the tool.")]
first = await ollama.chat_completion(messages, model=MODEL, tools=[WEATHER],
                                     effort="none", temperature=0)
calls = ollama.extract_tool_calls(first)          # list[ToolCall]
print(calls[0].name, calls[0].arguments)

messages += [
    Message(role=Role.ASSISTANT, content="",
            tool_calls=first["message"]["tool_calls"],
            metadata=ollama.assistant_replay_metadata(first)),
    Message(role=Role.TOOL, content="22°C, clear sky",
            tool_call_id=calls[0].id),
]
second = await ollama.chat_completion(messages, model=MODEL, tools=[WEATHER],
                                      effort="none", temperature=0)
print(ollama.extract_response_content(second))
```

```text
get_weather {'city': 'Lisbon'}
The weather in Lisbon is currently 22°C with a clear sky.
```

- `ToolCall` has `id`, `name` and `arguments` (a dictionary). The `httpx`
  backend keeps the server's call id. ollama-python drops it, so on the `sdk`
  backend llmcore generates a UUID.
- On the next request llmcore sends the assistant turn back with its
  `tool_calls` (arguments as objects) and, from
  `assistant_replay_metadata(response)`, its thinking. Each tool result is
  sent with `tool_name`, taken from `metadata["tool_name"]`, else matched
  through `tool_call_id`, else matched by position.
- `tool_choice` is accepted and ignored. Nothing is sent for it.
- Through `llm.chat(..., tools=[...])` the returned text is empty when the
  model calls a tool. Pass a `session_id` and read the full response with
  `llm.get_last_raw_response(session_id)` (non-streaming calls only), then
  `ollama.extract_tool_calls(...)`.

### Structured output

Pass `format="json"` for any JSON object, or a JSON Schema to constrain the
reply to it:

```python
import json

schema = {"type": "object",
          "properties": {"city": {"type": "string"},
                         "celsius": {"type": "number"}},
          "required": ["city", "celsius"]}
prompt = "Weather in Lisbon is 22 degrees Celsius. Return it as JSON."
response = await ollama.chat_completion(
    [Message(role=Role.USER, content=prompt)],
    model=MODEL, format=schema, effort="none", temperature=0)
print(json.loads(ollama.extract_response_content(response)))
```

```text
{'city': 'Lisbon', 'celsius': 22}
```

### Thinking

Ollama has no thinking token budget. The request field is `think`, and
llmcore's `effort=` maps onto it:

| You pass | Sent as |
|---|---|
| `effort="none"` | `think: false` |
| any other `effort` | `think: true`, or a named level when llmcore knows the model's levels (see below) |
| `think=True`, `think=False`, `think="low"`, `think="medium"`, `think="high"` | `think` as given; it wins over `effort` |
| neither | nothing; the model's default applies |

llmcore learns a model's levels (`thinking.values`) only from `/api/show`,
and it calls `/api/show` only with `backend = "httpx"` and only for a server
whose `/api/tags` entries carry no `capabilities`. In that case `effort` is
sent as the nearest listed level. Against the server used here, which lists
capabilities in `/api/tags`, every `effort` other than `"none"` is sent as
`think: true`. Pass `think="low"` yourself to ask for a level.

```python
messages = [Message(role=Role.USER,
                    content="What is 17 + 25? Answer with the number.")]
response = await ollama.chat_completion(messages, model=MODEL, effort="low",
                                        temperature=0)
print(bool(ollama.extract_reasoning_content(response)),
      ollama.extract_response_content(response))
print(sorted(ollama.assistant_replay_metadata(response)))

response = await ollama.chat_completion(messages, model=MODEL, effort="none",
                                        temperature=0)
print(ollama.extract_reasoning_content(response),
      ollama.extract_response_content(response))
```

```text
True 42
['thinking']
None 42
```

- `qwen3.5:0.8b` thinks when neither `effort` nor `think` is sent.
- `extract_reasoning_content(response)` returns the thinking text or `None`.
  In a stream, `extract_delta_reasoning_content(chunk)` returns each piece,
  and the last chunk carries the whole text for
  `assistant_replay_metadata(chunk)`.
- `llm.chat()` returns only the answer, without the thinking text.
- A model without the `thinking` capability is refused with a 400:
  `Ollama API Error (HTTP 400): "gemma3:270m" does not support thinking`.

### Transports

| `backend` | Chat | Model listing | Differences |
|---|---|---|---|
| `"sdk"` (default) | ollama-python `AsyncClient.chat()` | `list()`, `show()`, `ps()` | drops tool call ids and the thinking levels of `/api/show`; streaming errors are not wrapped (see [Errors](#errors)) |
| `"httpx"` | `POST /api/chat` | `GET /api/tags`, `POST /api/show`, `GET /api/ps` | keeps both; errors are `ProviderError`, except a timeout while streaming (see [Errors](#errors)) |

An unknown `backend` value logs a warning and uses `sdk`. Both backends need
the `ollama` package installed. `llm.chat()` adds no retry on either: one
failed request is one `ProviderError`.

### Errors

| Situation | Exception and message | `status_code` / `retryable` |
|---|---|---|
| Server not reachable | `ProviderError`: `Cannot connect to Ollama server at <address>. Is Ollama running?` | `None` / `False` |
| Model not pulled | `ProviderError`: ``Model '<name>' not found. Pull it with `ollama pull <name>`.`` | `404` on `httpx`, `None` on `sdk` / `False` |
| Other HTTP error, such as a model without tools or thinking | `ProviderError`: `Ollama API Error (HTTP <status>): <server text>` | the status / `True` from 500 up |
| Request timed out | `ProviderError`: `Ollama transport error: <detail>` on `httpx`, `An unexpected error occurred: <detail>` on `sdk` | `None` / `False` |
| Model listing failed | `ProviderError`: `Unexpected error fetching models: <detail>` or `Failed to fetch models from Ollama API: <detail>` | |
| Prompt longer than the context window | none; the server truncates the prompt | |

```python
try:
    await llm.chat("hi", provider_name="ollama", model_name="no-such-model:1b")
except ProviderError as e:
    print(e.message)
```

```text
Model 'no-such-model:1b' not found. Pull it with `ollama pull no-such-model:1b`.
```

A streaming call does not fail when you call it. The error arrives at the
first iteration of the stream, from `llm.chat(stream=True)` as well:

- `backend = "httpx"`: `ProviderError`, as in the table, except a timeout,
  which arrives as `httpx.ReadTimeout`.
- `backend = "sdk"`: the underlying exception, unwrapped.
  `ollama.ResponseError` for an HTTP error (it has `status_code` and
  `error`), `httpx.ConnectError` or `httpx.ReadTimeout` for a transport
  fault.

---

## 3. vLLM

### Configure

```bash
pip install "namandu-llmcore[vllm]"       # installs the openai SDK and httpx
```

`[providers.vllm]` (`base_url` is required and has no default):

```toml
[providers.vllm]
base_url = "http://localhost:8000/v1"
default_model = "Qwen/Qwen3-4B-Instruct-2507"
timeout = 240
# api_key = "EMPTY"
# api_key_env_var = "VLLM_API_KEY"
# transport = "sdk"
# max_retries = 2
# default_headers = { "X-Team" = "docs" }
# fallback_context_length = 8192
# chat_tokenizer = "vllm"
# supports_thinking_token_budget = true
# default_embedding_model = "Qwen/Qwen3-Embedding-0.6B"
```

| Key | Default | Meaning |
|---|---|---|
| `base_url` | none, required | Server URL including `/v1`. Missing: `ConfigError`, and the section is skipped |
| `default_model` | see [Model discovery](#model-discovery-1) | The model id the server lists |
| `timeout` | `240` | Seconds per request |
| `api_key` | `"EMPTY"` | Sent as `Authorization: Bearer <key>`. Needed only for a server started with an API key (`--api-key`) |
| `api_key_env_var` | unset | Name of a variable to read the key from when `api_key` is not set. `VLLM_API_KEY` is not read unless you name it here |
| `transport` | `"sdk"` | `"sdk"` or `"httpx"`. See [Transports](#transports-1) |
| `max_retries` | `2` | Retries done by the `openai` SDK client when you call the provider object yourself. `llm.chat()` follows `[llmcore] provider_retry_*` instead. Not used by `transport = "httpx"` |
| `default_headers` | unset | Extra HTTP headers, sent on both transports |
| `fallback_context_length` | unset | Context window to assume when the server reports none. See [Context length](#context-length-1) |
| `chat_tokenizer` | `"vllm"` | `"vllm"` or `"llama_cpp"`: which endpoints `count_rendered_chat_tokens()` calls. Any other value: `ConfigError` |
| `supports_thinking_token_budget` | `true` | `false` makes `llm.chat()` refuse `thinking_token_budget`. Must be a boolean, else `ConfigError`. See [Reasoning](#reasoning) |
| `default_embedding_model` | unset | Model for `create_embeddings()`; falls back to `default_model` |

Chat requests always go to `<base_url>/chat/completions`. A runtime started
with `llm.runtimes.up()` is registered as a `vllm`-type instance under its
own name ([Remote GPU runtimes — usage guide](Runtimes_usage.md)) and behaves
as described here.

```python
vllm = llm.get_provider("vllm")
reply = await llm.chat("Say hello.", provider_name="vllm")
```

### Model discovery

`await vllm.get_models_details()` calls `GET <base_url>/models` and returns
one `ModelDetails` per served model:

| `ModelDetails` field | Source |
|---|---|
| `id` | the entry's `id` |
| `context_length` | the entry's `max_model_len`, as an integer or a numeric string. `None` when the entry has none |
| `supports_tools` | a guess from the model id: `True` when it contains `llama-3`, `llama3`, `qwen2.5`, `qwen3`, `mistral`, `mixtral`, `hermes`, `command-r`, `deepseek`, `granite` or `functionary` |
| `supports_vision` | a guess from the model id: `True` when it contains `-vl`, `-vision`, `llava`, `pixtral`, `molmo`, `internvl`, `phi-3.5-vision` or `phi-4-multimodal` |
| `metadata` | `owned_by`, `created`, `max_model_len`, `root`, `parent` |

The two `supports_*` flags are advisory. Whether tool calls work depends on
how the server was started ([Tool calls](#tool-calls-1)), which a client
cannot see.

```python
for m in await vllm.get_models_details():
    print(m.id, m.context_length, m.supports_tools, m.supports_vision)
```

```text
Qwen/Qwen3-4B-Instruct-2507 8192 True False
```

The listing is not cached: every call asks the server. `llm.chat()` asks once
before each request.

**Set `default_model`.** Without it the provider starts with the placeholder
`meta-llama/Llama-3.1-8B-Instruct` and replaces it with the first model the
server lists the first time `get_models_details()` runs. The first
`llm.chat()` resolves its model name before that listing, so on a server
that serves a different model it fails with `ProviderError`
(`Model 'meta-llama/Llama-3.1-8B-Instruct' not found on provider 'vllm'. ...`)
and only the second call succeeds. Setting `default_model`, passing
`model_name=`, or calling `await vllm.get_models_details()` once after
`create()` avoids that.

### Context length

`vllm.get_max_context_length(model)` returns the first of:

1. The `max_model_len` the server reported for that model in the last
   `get_models_details()`.
2. `fallback_context_length` from the config. An invalid value logs a warning
   and is ignored.
3. A model card registered for this instance name and model.
4. `4096`, with a WARNING on every call:
   `Unknown context length for vLLM model '<id>'. Falling back to 4096. ...`

```python
print(vllm.get_max_context_length())
```

```text
8192
```

Verified live: 8192 from the served `max_model_len` of
Qwen3-4B-Instruct-2507, on both transports.

When the server rejects a prompt that is too long, `chat_completion()` and
`llm.chat()` raise `ContextLengthError`. Its `limit` is
`get_max_context_length(model)`, its `actual` is `0`, and its text carries
the server's message. The server's own counts are parsed only on the
tokenizer path below.

### Token counting

| Method | Result | Exact? |
|---|---|---|
| `await vllm.count_tokens(text)` | `(len(text) + 3) // 4` | no |
| `await vllm.count_message_tokens(messages)` | `(characters of all roles and contents + 15 per message) // 4` | no |
| `await vllm.count_rendered_chat_tokens(messages, model=None, *, tools=None, chat_template_kwargs=None, reasoning_effort=None)` | `RenderedChatTokens(input_tokens, context_window)` or `None` | yes, counted by the server |
| `vllm.extract_usage_details(response)` | `prompt_tokens`, `completion_tokens`, `total_tokens` and any detail fields the server sent | yes, after the call |

The two estimates never contact the server and do not use tiktoken.
`count_rendered_chat_tokens()` sends your messages and tools to the server,
which renders its chat template and counts the result without generating.
llmcore never calls it for you. With `chat_tokenizer = "vllm"` it posts
`model`, `messages` and, when given, `tools`, `chat_template_kwargs` and
`reasoning_effort` to `<server root>/tokenize`, where the server root is
`base_url` without its trailing `/v1`. It reads `count` and `max_model_len`
from the answer.

```python
messages = [Message(role=Role.USER, content="What is the weather in Lisbon?")]
print(await vllm.count_tokens("What is the weather in Lisbon?"))
print(await vllm.count_message_tokens(messages))

rendered = await vllm.count_rendered_chat_tokens(messages, tools=[WEATHER])
if rendered is not None:
    room = rendered.context_window - rendered.input_tokens
```

```text
8
12
```

| `count_rendered_chat_tokens()` outcome | Result |
|---|---|
| The endpoint answers 404, 405 or 501 | `None` |
| The prompt is over the window (400 with `type: "BadRequestError"`, `param: "input_tokens"` and vLLM's "maximum context length is N tokens ... contains M input tokens" message) | `ContextLengthError` with `limit = N` and `actual = M` |
| Another HTTP error | `ProviderError` with `status_code` |
| The request cannot be sent | `ProviderError`: `Chat tokenizer request failed` |
| The answer has no valid `count` and `max_model_len` | `ProviderError`: `Invalid vLLM chat tokenizer response` |
| The measurement exceeds `rendered_chat_tokenizer_timeout_ms` | `ProviderError` with the timeout reason |

The independent measurement deadline defaults to 5,000 ms. Both llama.cpp
HTTP operations share this deadline. Set it on the selected provider
instance to match its latency. Callers can use their local estimate after a
measurement timeout. Generation keeps its configured request timeout.

`fallback_context_length` and `chat_tokenizer` change no estimate.
`fallback_context_length` only feeds `get_max_context_length()`, and
`chat_tokenizer` only selects the endpoints of
`count_rendered_chat_tokens()`.

### Streaming

```python
stream = await llm.chat("Say hello.", provider_name="vllm", stream=True)
async for piece in stream:
    print(piece, end="", flush=True)

async for chunk in await vllm.chat_completion(
        messages, stream=True, stream_options={"include_usage": True}):
    text = vllm.extract_delta_content(chunk)
    usage = vllm.extract_usage_details(chunk)     # {} until the usage chunk
```

`chat_completion(stream=True)` yields OpenAI chunk dictionaries. llmcore
does not add `stream_options` for this provider, so a stream carries usage
only when you pass `stream_options={"include_usage": True}` yourself. A
request the server rejects fails when you call it, before the first
iteration, on both transports. Plain and streaming chat are verified live on
both transports.

### Tool calls

**vLLM needs two server flags for tools:**
`--enable-auto-tool-choice --tool-call-parser <name>`. Verified live: without
them the server answers 400 even for `required` and named tool choices, its
message names the flags, and llmcore raises it as `ProviderError` with
`status_code == 400`. With `--tool-call-parser hermes` and
Qwen3-4B-Instruct-2507, `auto`, `required` and named choices each returned
`get_weather({"city": "Lisbon"})` on both transports, the follow-up turn
answered from the tool result, and a streamed call arrived as tool-call
deltas.

```python
messages = [Message(role=Role.USER, content="What is the weather in Lisbon?")]
first = await vllm.chat_completion(messages, tools=[WEATHER], tool_choice="auto")
calls = vllm.extract_tool_calls(first)            # list[ToolCall]
print(calls[0].name, calls[0].arguments)

messages += [
    Message(role=Role.ASSISTANT, content="",
            tool_calls=first["choices"][0]["message"]["tool_calls"],
            metadata=vllm.assistant_replay_metadata(first)),
    Message(role=Role.TOOL, content="22°C", tool_call_id=calls[0].id),
]
second = await vllm.chat_completion(messages, tools=[WEATHER])
answer = vllm.extract_response_content(second)
```

```text
get_weather {'city': 'Lisbon'}
```

- Tools are sent as `[{"type": "function", "function": {name, description,
  parameters}}]`. `tool_choice` is sent as given: `"auto"`, `"required"`, or
  the named form `{"type": "function", "function": {"name": "get_weather"}}`.
- `ToolCall` has `id`, `name` and `arguments` (the JSON arguments parsed into
  a dictionary).
- In a stream, tool calls arrive as `delta.tool_calls` fragments in the chunk
  dictionaries.
- Through `llm.chat(..., tools=[...], tool_choice=...)` the returned text is
  empty when the model calls a tool. Pass a `session_id` and read the full
  response with `llm.get_last_raw_response(session_id)` (non-streaming calls
  only).

### Structured output

Use `structured_outputs`, a dictionary that llmcore sends unchanged as a
top-level field of the request body. vLLM's keys for it are `json` (a JSON
Schema), `regex`, `choice` (a list of strings), `grammar`, `json_object` and
`structural_tag`.

```python
import json

schema = {"type": "object",
          "properties": {"city": {"type": "string"},
                         "celsius": {"type": "number"}},
          "required": ["city", "celsius"]}
response = await vllm.chat_completion(
    [Message(role=Role.USER, content="Weather in Lisbon as JSON.")],
    structured_outputs={"json": schema})
data = json.loads(vllm.extract_response_content(response))

answer = await llm.chat("Is water wet? yes or no.", provider_name="vllm",
                        structured_outputs={"choice": ["yes", "no"]})
```

- `structured_outputs` with a JSON schema is verified live on both
  transports.
- The older `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`
  and `guided_whitespace_pattern` keywords are still accepted. llmcore moves
  each into `structured_outputs` (`json`, `regex`, `choice`, `grammar`,
  `whitespace_pattern`), drops `guided_decoding_backend`, and logs
  `vLLM removed <names> in v0.12 (they are ignored, not enforced); sent as
  structured_outputs instead. Use structured_outputs={...} directly.`
  Verified live for `guided_json` and `guided_choice`.
- OpenAI's `response_format={"type": "json_schema", "json_schema": {...}}` is
  passed through unchanged.

### Reasoning

| You pass | Sent as |
|---|---|
| `effort="high"` | `reasoning_effort: "high"`, lower-cased and not checked against a list |
| `reasoning_effort="high"` | the same; it wins over `effort` |
| `thinking_token_budget=512` | `thinking_token_budget: 512`, a top-level body field |
| `include_reasoning=False`, `chat_template_kwargs={"enable_thinking": False}` | top-level body fields of the same name |

```python
response = await vllm.chat_completion(
    [Message(role=Role.USER, content="What is 2 + 2?")],
    effort="high", thinking_token_budget=512)
thinking = vllm.extract_reasoning_content(response)       # str or None
replay = vllm.assistant_replay_metadata(response)         # {"reasoning_content": ...}
```

- `extract_reasoning_content(response)` reads `message.reasoning`, else
  `message.reasoning_content`. In a stream use
  `extract_delta_reasoning_content(chunk)`.
- Put `assistant_replay_metadata(response)` into the next assistant
  `Message.metadata` to send the reasoning back as `reasoning_content`, as
  the tool example does.
- `supports_thinking_token_budget = false` removes `thinking_token_budget`
  from `vllm.get_supported_parameters()`, so
  `llm.chat(..., thinking_token_budget=...)` raises `ValueError`. Set it for
  a server that has no reasoning support configured. A direct
  `vllm.chat_completion(..., thinking_token_budget=...)` still sends the
  field.
- `llm.chat()` returns only the answer, without the reasoning text.

### Other parameters and embeddings

`llm.chat()` and `chat_completion()` accept the OpenAI Chat Completions
parameters (`temperature`, `top_p`, `max_tokens`, `max_completion_tokens`,
`stop`, `seed`, `n`, `logprobs`, `top_logprobs`, `logit_bias`,
`frequency_penalty`, `presence_penalty`, `parallel_tool_calls`,
`response_format`, `stream_options`, `user`, `metadata`, `store`) and these
vLLM extensions, each sent as a top-level body field: `structured_outputs`,
`top_k`, `min_p`, `repetition_penalty`, `length_penalty`, `min_tokens`,
`ignore_eos`, `stop_token_ids`, `bad_words`, `allowed_token_ids`,
`include_stop_str_in_output`, `skip_special_tokens`,
`spaces_between_special_tokens`, `truncate_prompt_tokens`, `prompt_logprobs`,
`echo`, `add_generation_prompt`, `continue_final_message`, `chat_template`,
`chat_template_kwargs`, `mm_processor_kwargs`, `media_io_kwargs`,
`documents`, `kv_transfer_params`, `thinking_token_budget`,
`include_reasoning`, `cache_salt`, `priority`, `vllm_xargs`,
`repetition_detection`, `return_token_ids`. `extra_body={...}` adds any other
field. `vllm.get_supported_parameters()` returns the full list.

The OpenAI-only `service_tier`, `prompt_cache_key`, `prompt_cache_retention`,
`web_search_options`, `verbosity`, `prediction`, `audio` and `modalities`
are refused, as is any unknown keyword: `ValueError` from both `llm.chat()`
and `chat_completion()`.

```python
embeddings = await vllm.create_embeddings(["first text", "second text"])
vectors = [row["embedding"] for row in embeddings["data"]]
```

`create_embeddings(input_texts, *, model=None)` posts to `/v1/embeddings`
with `model`, else `default_embedding_model`, else `default_model`.

### Transports

| `transport` | Chat | Retries |
|---|---|---|
| `"sdk"` (default) | the `openai` SDK's `AsyncOpenAI` client | under `llm.chat()`: `[llmcore] provider_retry_*`; on the provider object: `max_retries` (default 2), done by the SDK |
| `"httpx"` | a direct `POST /v1/chat/completions` | under `llm.chat()`: `[llmcore] provider_retry_*`; on the provider object: none |

Both send the same request body and return the same dictionaries. Whatever
the setting, model listing and `count_rendered_chat_tokens()` use the direct
HTTP client and `create_embeddings()` uses the SDK client. An unknown value
logs a warning and uses `sdk`.

### Errors

| Situation | Exception and message | `status_code` / `retryable` |
|---|---|---|
| `base_url` missing, bad `chat_tokenizer`, non-boolean `supports_thinking_token_budget` | `ConfigError` when the section loads; the section is skipped and `llm.get_provider()` raises `ConfigError` | |
| Server not reachable | `ProviderError`: `Connection error: <detail>` from chat, `Transport error listing vLLM models at <url>: <detail>` from the listing | `None` / `True` for chat |
| Request timed out | `ProviderError`: `Timeout: <detail>` | `None` / `True` |
| Wrong or missing API key | `ProviderError`: `API Error (401): <body>`; from the listing, `Failed to list vLLM models: HTTP 401 from <url>` | `401` / `False` |
| Model id the server does not serve | `ProviderError`: `Model '<id>' not found on provider '<name>'. The provider's default model is '<default>'. ...` | `404` on `sdk`, `None` on `httpx` / `False` |
| Tools sent to a server without the tool flags | `ProviderError`: `API Error (400): <body naming the flags>` | `400` / `False` |
| Prompt over the context window | `ContextLengthError` (`limit`, `actual`, `model_name`) | |
| 429 or a 5xx | `ProviderError`: `API Error (<status>): <body>`; `retry_after_seconds` from `Retry-After` on 429 and 503 | the status / `True` |
| Unsupported keyword argument | `ValueError` | |

```python
try:
    await llm.chat("hi", provider_name="vllm", model_name="not/served")
except ContextLengthError as e:
    print(e.limit, e.actual, e.model_name)
except ProviderError as e:
    print(e.message.split(" The provider's")[0])
```

```text
Model 'not/served' not found on provider 'vllm'.
```

`llm.chat()` retries a `ProviderError` whose `retryable` flag is true, on
every transport: three attempts in total by default, set by the `[llmcore]
provider_retry_*` keys. A model that is not served (404) is not retryable and
is raised after one request. Failover across providers is configured with
pools ([Routing — usage guide](Routing_usage.md)).

---

## 4. llama.cpp (through the vllm provider)

Configure a `vllm`-type section whose `base_url` is the llama.cpp server's
`/v1` URL. Every key of [section 3](#3-vllm) applies.

```toml
[providers.llamacpp]
type = "vllm"
base_url = "http://localhost:8080/v1"
default_model = "qwen3-4b-instruct"
chat_tokenizer = "llama_cpp"
fallback_context_length = 16384
supports_thinking_token_budget = false
```

| Key | Why it matters here |
|---|---|
| `type = "vllm"` | selects `VLLMProvider`; the section name is yours |
| `default_model` | the id the server lists under `/v1/models` |
| `chat_tokenizer = "llama_cpp"` | makes `count_rendered_chat_tokens()` use llama.cpp's two endpoints |
| `fallback_context_length` | the context window llmcore assumes when `/v1/models` gives no `max_model_len`; set it to the context size the server was started with |
| `supports_thinking_token_budget = false` | makes `llm.chat()` refuse `thinking_token_budget`, a vLLM field |

```python
lc = llm.get_provider("llamacpp")
reply = await llm.chat("Say hello.", provider_name="llamacpp")
```

### Model discovery and context length

Discovery is the vLLM one: `GET <base_url>/models`, one `ModelDetails` per
entry. llmcore reads the context window only from a `max_model_len` field. An
entry without it gets `context_length = None`, and
`get_max_context_length()` falls through to `fallback_context_length`, then
a model card, then `4096` with a warning.

```python
for m in await lc.get_models_details():
    print(m.id, m.context_length)
print(lc.get_max_context_length())
```

```text
qwen3-4b-instruct None
16384
```

### Token counting

The estimates are the vLLM ones (characters / 4). With
`chat_tokenizer = "llama_cpp"`, `count_rendered_chat_tokens()` makes two
requests to the server root (`base_url` without `/v1`):

1. `POST /apply-template` with `model`, `messages`,
   `add_generation_prompt: true`, and, when given, `tools` (plus
   `tool_choice: "auto"`), `chat_template_kwargs` and `reasoning_effort`. It
   reads the rendered `prompt` string.
2. `POST /tokenize` with `{"content": <prompt>, "add_special": true,
   "parse_special": true}`. It counts the returned `tokens`.

```python
messages = [Message(role=Role.USER, content="What is the weather in Lisbon?")]
rendered = await lc.count_rendered_chat_tokens(messages, tools=[WEATHER])
print(type(rendered).__name__, rendered.context_window)
```

```text
RenderedChatTokens 16384
```

- `context_window` is `get_max_context_length(model)`, not a value from
  the server.
- The result is `None` when a message carries non-text content such as an
  image, because a text template cannot count it, and when either endpoint
  answers 404, 405 or 501.
- A 400 whose error has `type: "exceed_context_size_error"` with integer
  `n_prompt_tokens` and `n_ctx` becomes `ContextLengthError` with
  `actual = n_prompt_tokens` and `limit = n_ctx`.

### Chat, streaming, tools, structured output, reasoning

llmcore sends a llama.cpp server exactly the requests it sends vLLM:
`/v1/chat/completions` with `tools` and `tool_choice`, `stream: true`,
`response_format`, `reasoning_effort` and, if you pass them, vLLM's
extension fields such as `structured_outputs`. It does not adapt them to
llama.cpp. What the server does with each field, and which flags it needs for
tool calls or reasoning, is not recorded or tested in this repository.

### Errors

The [vLLM error table](#errors-1) applies, with one difference. On a chat
call, llmcore recognises a prompt that is too long only by OpenAI's and
vLLM's wording (`context_length`, `maximum context length`, `exceeds the
context window`, `exceed the configured limit`). A llama.cpp
`exceed_context_size_error` body without one of those phrases is raised from
`chat_completion()` and `llm.chat()` as `ProviderError` with
`status_code == 400`, not as `ContextLengthError`. Only
`count_rendered_chat_tokens()` turns it into a `ContextLengthError` with the
server's counts.

---

## 5. Comparison

| | Ollama | vLLM | llama.cpp |
|---|---|---|---|
| Provider `type` / class | `ollama` / `OllamaProvider` | `vllm` / `VLLMProvider` | `vllm` / `VLLMProvider` with `chat_tokenizer = "llama_cpp"` |
| Install extra | `namandu-llmcore[ollama]` | `namandu-llmcore[vllm]` | `namandu-llmcore[vllm]` |
| Required config | none | `base_url` | `base_url`, `type = "vllm"` |
| Address when unset | `OLLAMA_HOST`, else localhost port 11434 | no default | no default |
| API key | `api_key`, `api_key_env_var`, `OLLAMA_API_KEY` | `api_key`, `api_key_env_var`; `"EMPTY"` otherwise | as vLLM |
| Model discovery | `/api/tags` (+ `/api/show`, `/api/ps`), cached 60 s | `/v1/models`, not cached | `/v1/models`, not cached |
| Capability flags | from the server | guessed from the model id | guessed from the model id |
| Context window | `num_ctx`, loaded window, trained window, model card, table, 4096 | served `max_model_len`, `fallback_context_length`, model card, 4096 | `fallback_context_length`, model card, 4096, unless the server sends `max_model_len` |
| Prompt too long | truncated by the server, no error | `ContextLengthError` | `ProviderError` 400 on chat; `ContextLengthError` from the tokenizer path |
| Token estimate | tiktoken `cl100k_base`, or characters / 4 | characters / 4 | characters / 4 |
| Exact count before sending | none | `count_rendered_chat_tokens()` via `/tokenize` | `count_rendered_chat_tokens()` via `/apply-template` and `/tokenize`, text only |
| Exact count after the call | `extract_usage()` | `extract_usage_details()` | `extract_usage_details()` |
| Response shape | Ollama (`message`) | OpenAI (`choices`) | OpenAI (`choices`) |
| Stream usage | always, on the last chunk | with `stream_options={"include_usage": True}` | as vLLM |
| Tool calls need | a model with the `tools` capability | `--enable-auto-tool-choice --tool-call-parser <name>` | not recorded |
| `tool_choice` | ignored | sent as given | sent as given |
| Structured output | `format="json"` or a JSON Schema | `structured_outputs`, `response_format` | the vLLM fields, sent unadapted; server support not recorded |
| Reasoning control | `effort` or `think`; no token budget | `effort`, `thinking_token_budget` | `effort`, sent as `reasoning_effort`; server support not recorded |
| Transports | `backend`: `sdk`, `httpx` | `transport`: `sdk`, `httpx` | `transport`: `sdk`, `httpx` |
| Retries by `llm.chat()` | `[llmcore] provider_retry_*`, 3 attempts by default | as Ollama | as Ollama |
| Embeddings | `create_embeddings()` raises `NotImplementedError` | `create_embeddings()` | `create_embeddings()` |
| Checked against a live server | 2026-12-08 (this guide) | 2026-11-16 (changelog) | no |

---

## 6. Limits

- **llama.cpp is not verified against a live server.** Its behaviour here is
  what the code does with the response shapes replayed in the test suite.
  The server flags it needs for tools, structured output and reasoning are
  not recorded in this repository.
- **vLLM live verification covers** discovery and context, plain and
  streaming chat, `structured_outputs` with a JSON schema, the `guided_*`
  translation, token counting and tool calls, each on both transports
  (2026-11-16). Reasoning parameters, `response_format`, embeddings,
  `count_rendered_chat_tokens()` and the error bodies other than the missing
  tool flags are covered by mocked tests only.
- **Ollama has no exact pre-flight token count** and no error for an
  over-long prompt. Without `num_ctx`, the window can be far below the
  trained one, and the model listing can report the trained window for up to
  `models_cache_ttl` seconds after the model is loaded.
- **Ollama on the `sdk` backend** raises streaming errors unwrapped, loses
  tool call ids, and sends every `effort` other than `"none"` as
  `think: true`.
- **Ollama ignores `tool_choice`.** There is no way to force or forbid a
  tool call through this provider.
- **A `ContextLengthError` from a vLLM chat call has `actual == 0`.** The
  prompt size the server reported is in the message text. Structured counts
  come only from `count_rendered_chat_tokens()`.
- **vLLM capability flags are guesses** from the model id, and
  `supports_reasoning` stays `None`. llmcore reads nothing from `/v1/models`
  about tool or reasoning support.
- **A provider object does not retry on a direct transport.** Calling
  `provider.chat_completion()` yourself sends one request on
  `transport = "httpx"` and on either Ollama backend. `llm.chat()` retries on
  every transport, following `[llmcore] provider_retry_*`.
- **`VLLM_API_KEY` is not read by default**, and a `vllm` instance is never
  built on demand from a target string.
- **`count_rendered_chat_tokens()` is opt-in.** llmcore's own prompt
  budgeting for `llm.chat()` uses estimates on all three servers.
- **Media.** The `vllm` provider declares no media generation capability:
  `vllm.media_capabilities()` is empty. `OllamaProvider` has no
  `create_embeddings()`.
