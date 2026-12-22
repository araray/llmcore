# llmcore manual

This is the place to start. It takes you from an empty environment to a program
that chats, streams, keeps a conversation, calls tools, and knows what each call
cost. Every example on this page was run against a live provider on 2026-12-08
with llmcore 0.53.0; the output shown is the output that came back.

For a one-page summary, see the [cheat sheet](reference/cheatsheet.md). For
every method and its signature, see the [API reference](reference/api.md). For
everything else, see the [documentation index](README.md).

**Contents**

1. [How llmcore is organised](#1-how-llmcore-is-organised)
2. [Install](#2-install)
3. [First call](#3-first-call)
4. [Configuration](#4-configuration)
5. [Choosing the provider and model](#5-choosing-the-provider-and-model)
6. [Chat options and streaming](#6-chat-options-and-streaming)
7. [Sessions](#7-sessions)
8. [Tokens and cost](#8-tokens-and-cost)
9. [Tools](#9-tools)
10. [Structured output](#10-structured-output)
11. [Model cards](#11-model-cards)
12. [Errors](#12-errors)
13. [Logging and debugging](#13-logging-and-debugging)
14. [The other subsystems](#14-the-other-subsystems)

---

## 1. How llmcore is organised

llmcore is a library, not a service. Your program creates one `LLMCore` object
and calls methods on it. Three ideas explain most of it:

- **The facade.** `LLMCore` is the one object you hold. `await llm.chat(...)`
  is the main call. Subsystems hang off it as properties: `llm.media`,
  `llm.routing`, `llm.runtimes`.
- **Providers.** A provider is a vendor or server that answers requests:
  `openai`, `anthropic`, `gemini`, `ollama` and 21 more. Each one is configured
  in a `[providers.<name>]` section. The
  [providers reference](reference/providers.md) lists them all.
- **Model cards.** A model card is a JSON record of what one model can do, how
  large its context window is and what it costs. llmcore ships thousands of
  them and uses them to count tokens against the right limit and to price
  usage without asking the vendor.

Everything is `async`. Methods marked `async` in the API reference must be
awaited; the rest are plain calls.

---

## 2. Install

llmcore needs Python 3.11 or later. It is published on PyPI as
`namandu-llmcore`; the package you import is `llmcore`. The name `llmcore` on
PyPI belongs to another project, so `pip install llmcore` installs something
else. Install it with the extras you use. Each provider is a separate extra:

```bash
pip install "namandu-llmcore[openai]"             # one provider
pip install "namandu-llmcore[openai,anthropic]"   # several
pip install "namandu-llmcore[all]"                # everything
```

The extra for each provider is in the **Extra** column of the
[providers reference](reference/providers.md). Once llmcore is installed,
`pip install "namandu-llmcore[anthropic]"` adds an extra to it. The two
libraries llmcore depends on, confy and grimoire, are installed with it as
`namandu-confy` and `namandu-grimoire`. From a checkout, run
`pip install -e ".[dev,all]"`.

An environment that has llmcore 0.53 or earlier holds the three libraries
under their old distribution names. Run `pip uninstall llmcore confy grimoire`
before installing.

---

## 3. First call

Give llmcore a credential through the vendor's own environment variable:

```bash
export OPENAI_API_KEY="sk-..."
```

Then:

```python
import asyncio
from llmcore import LLMCore

async def main():
    config = {
        "llmcore": {"default_provider": "openai"},
        "providers": {"openai": {"default_model": "gpt-5.4-mini"}},
    }
    async with await LLMCore.create(config_overrides=config) as llm:
        print(await llm.chat("Reply with exactly: pong"))

asyncio.run(main())
```

```text
pong
```

Three things to notice:

- `LLMCore.create(...)` is a coroutine. `LLMCore()` on its own gives an object
  that is not ready to use.
- `async with` closes network clients and storage when the block ends. Without
  it, call `await llm.close()` yourself.
- The packaged default provider is `ollama`, a local server. The example sets
  `default_provider` because most first runs use a hosted vendor.

---

## 4. Configuration

### Where settings come from

Settings are merged from five places. A later one wins over an earlier one:

| Order | Source | Use it for |
|---|---|---|
| 1 | Packaged defaults (`llmcore/config/default_config.toml`) | Nothing to do; this is the baseline |
| 2 | `~/.config/llmcore/config.toml` | Your machine-wide settings |
| 3 | `LLMCore.create(config_file_path="...")` | A project's settings |
| 4 | Environment variables | Deployment-specific values |
| 5 | `LLMCore.create(config_overrides={...})` | Values your program decides |

Every key, with its type and default, is in the
[configuration reference](CONFIG_REFERENCE.md).

### A config file

```toml
# ~/.config/llmcore/config.toml
[llmcore]
default_provider = "openai"

[providers.openai]
default_model = "gpt-5.4-mini"
timeout = 60

[providers.anthropic]
default_model = "claude-sonnet-5-5"
```

### Credentials

A provider finds its key in this order:

1. `api_key` in its config section. Avoid this in files you commit.
2. The environment variable named by `api_key_env_var` in its section.
3. The vendor's usual variable, for example `OPENAI_API_KEY`,
   `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`. The **Key variables** column of the
   [providers reference](reference/providers.md) lists them for every provider.

Two behaviours to know about:

- **A `.env` file is loaded for you.** `LLMCore.create()` looks for a file
  named `.env` in the current directory, then in each parent directory, and
  loads the first one it finds. Vendor keys and `LLMCORE_*` settings in it both
  take effect. A variable already set in the environment wins over the file.
  `llm.get_dotenv_file_path()` returns the file that was loaded, or `None`.
  If a provider has a key you did not set, that is where to look.
  `await LLMCore.create(load_dotenv_file=False)` skips the search and uses
  only the environment the process was started with.
- **A provider uses only its own key.** `xai`, `groq`, `together`, `gpuai`,
  `deepinfra` and any section with `type = "openai"` and its own `base_url`
  are built on the OpenAI client, but `OPENAI_API_KEY` is not used for them.
  Without their own key they do not load, and the error names the variable to
  set. `OPENAI_API_KEY` is read for OpenAI's address and for the section
  named `openai`, where a `base_url` is your own gateway in front of OpenAI.
  A section named after itself reads `<SECTION>_API_KEY`: `[providers.fast]`
  with `type = "groq"` reads `FAST_API_KEY`, then `GROQ_API_KEY`.
  The same holds for embeddings: `deepinfra:` embedding models read
  `DEEPINFRA_TOKEN` or `DEEPINFRA_API_KEY` and never `OPENAI_API_KEY`.

### Environment variables for settings

The pattern is `LLMCORE_<SECTION>__<KEY>`, upper case, with **two underscores**
between levels:

```bash
export LLMCORE_LLMCORE__DEFAULT_PROVIDER="openai"     # [llmcore] default_provider
export LLMCORE_LLMCORE__LOG_LEVEL="DEBUG"             # [llmcore] log_level
export LLMCORE_PROVIDERS__OPENAI__DEFAULT_MODEL="gpt-5.4-mini"
export LLMCORE_PROVIDERS__OPENAI__TIMEOUT="30"
export LLMCORE_STORAGE__SESSION__TYPE="postgres"
```

Two rules that are easy to get wrong:

- Keys in the `[llmcore]` section need the section name, so the prefix appears
  twice: `LLMCORE_LLMCORE__LOG_LEVEL`. A shorter name such as a bare
  `LOG_LEVEL` after the prefix is accepted without error and sets nothing.
- This pattern only reaches keys that have a value in the packaged defaults.
  A key that is absent there, such as a provider's `api_key` or `base_url`, is
  not set by it. Use the vendor's variable for credentials, and a config file or
  `config_overrides` for the rest.

A variable that sets nothing is reported when the instance is created, by name
and never by value, with the spelling that works when exactly one setting
matches:

```text
WARNING llmcore.api: Environment variable LLMCORE_LOG_LEVEL is set but changes no setting: it was read as 'log_level', which nothing uses. To set llmcore.log_level, use LLMCORE_LLMCORE__LOG_LEVEL.
WARNING llmcore.api: Environment variable LLMCORE_PROVIDERS__OPENAI__API_KEY is set but changes no setting: it was read as 'providers_openai_api_key', which nothing uses. To set providers.openai.api_key, use LLMCORE_PROVIDERS_OPENAI_API_KEY.
```

```python
llm.get_ignored_environment_variables()   # ['LLMCORE_LOG_LEVEL', 'LLMCORE_PROVIDERS__OPENAI__API_KEY']
```

The check covers names that land on no setting. A misspelled key inside a
section that takes any key, such as `LLMCORE_PROVIDERS_OPENAI_TIMEOUTT`, is
stored in that section and is not reported.

### Overrides from code

`config_overrides` takes a nested dictionary shaped like the TOML:

```python
llm = await LLMCore.create(
    config_file_path="project.toml",
    config_overrides={"providers": {"openai": {"timeout": 30}}},
)
```

### Changing settings while running

```python
llm.get_runtime_config("llmcore")["default_provider"]    # read a section
llm.set_runtime_config("providers.openai.default_model", "gpt-5.4")
llm.is_config_dirty()          # True: memory differs from what was loaded
llm.sync_config_to_file()      # write it to ~/.config/llmcore/config.toml
```

---

## 5. Choosing the provider and model

There are three ways to say where a call goes, from least to most specific.

**The defaults.** With no arguments, `chat()` uses
`[llmcore] default_provider` and that provider's `default_model`.

**Per call, by name.** `provider_name` picks a configured provider;
`model_name` picks one of its models:

```python
await llm.chat("hi", provider_name="anthropic", model_name="claude-haiku-5-5")
```

**Per call, by target.** A target is a string of the form
`provider:model?params`. It reaches any provider whose credential is in the
environment, whether or not it has a config section:

```python
await llm.chat("Reply with exactly: pong", target="openai:gpt-5.4-mini")
await llm.chat("hi", target="xai:grok-4.7?effort=high")
```

A target also reproduces a result exactly, because it bypasses every routing
decision. Pools, lanes, failover and classifiers build on targets and are
described in the [routing guide](Routing_usage.md).

To see what is available:

```python
llm.get_available_providers()
# ['openai', 'ollama']

details = await llm.get_provider_model_details("openai")   # from model cards
len(details["openai"])                                     # 136
live = await llm.get_provider_model_details("openai", fetch_remote=True)
```

`get_available_providers()` lists the providers that loaded from configuration.
The list above is what a machine with only `OPENAI_API_KEY` set shows.
`anthropic`, `gemini`, `xai` and the others appear once their own key is set.
`ollama` needs no key. `fetch_remote=True` asks the vendor what your key can reach instead
of reading the shipped cards.

---

## 6. Chat options and streaming

### System message and provider parameters

`system_message` sets the model's instructions for the call. Any keyword that
`chat()` does not define itself is passed to the provider:

```python
reply = await llm.chat(
    "Who are you?",
    system_message="You are a pirate. Answer in five words.",
    temperature=0.2,
    max_tokens=40,
)
# 'Pirate AI, at yer service.'
```

A parameter the provider does not know is rejected before any request is sent:

```python
await llm.chat("hi", bogus_parameter=1)
# ValueError: Unsupported parameter 'bogus_parameter' for provider 'openai'.
# Supported parameters are: ['temperature', 'top_p', 'max_completion_tokens', ...
```

To list what a provider accepts for a model:

```python
sorted(llm.get_provider("openai").get_supported_parameters("gpt-5.4-mini"))
```

`effort=` is the one reasoning control that works across providers. It takes
`none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` and is mapped to
the nearest level the model supports, or dropped for a model with no reasoning
mode.

### Streaming

With `stream=True`, `chat()` returns an async generator of text pieces. Note the
`await` before the loop: the call itself is still a coroutine.

```python
async for piece in await llm.chat("Count from 1 to 5.", stream=True):
    print(piece, end="", flush=True)
```

```text
1 2 3 4 5
```

That reply arrived in 9 pieces. A streaming call cannot fail over to another
target once the first piece has been delivered.

---

## 7. Sessions

A session is a stored conversation. Pass the same `session_id` and the model
sees the earlier turns:

```python
await llm.chat("My favourite colour is teal. Just say OK.", session_id="demo")
await llm.chat("What is my favourite colour? One word.", session_id="demo")
# 'Teal'
```

Sessions are saved by the backend in `[storage.session]`. The default is SQLite
at `~/.llmcore/sessions.db`; `json` and `postgres` are the alternatives.
With SQLite, a session read sees the conversation header, messages and context
from one snapshot. A session save acquires the write transaction before the
first change and preserves recorded episodes. Deleting the conversation also
deletes its episodes.

```python
session = await llm.get_session("demo")       # a ChatSession
[m.role for m in session.messages]            # ['user', 'assistant', 'user', ...]

for row in await llm.list_sessions():         # a list of dictionaries
    print(row["id"], row["message_count"])

await llm.delete_session("demo")
```

Two behaviours worth knowing:

- A call **without** `session_id` is still saved, under a generated id. Pass
  `save_session=False` for a call that should leave nothing behind.
- `Message.role` reads back as a plain string (`"user"`), not as the `Role`
  enum member.

Sessions can also be forked, cloned, exported and imported; see
[Sessions in the API reference](reference/api.md#sessions).

---

## 8. Tokens and cost

`chat_with_usage()` is `chat()` that also returns the token counts:

```python
text, usage = await llm.chat_with_usage("Say hi in three words.", session_id="demo")
print(text, usage)
```

```text
Hi there, friend ChatUsage(prompt_tokens=89, completion_tokens=4, total_tokens=93, provider='openai', model='gpt-5.4-mini')
```

The prompt count includes the session's earlier turns, which is why a
four-word question cost 89 prompt tokens here. `chat_with_usage()` does not
stream; details are in [USAGE_chat_with_usage.md](USAGE_chat_with_usage.md).

Price a call from its counts with the model's card:

```python
cost = llm.estimate_cost("openai", "gpt-5.4-mini",
                         usage.prompt_tokens, usage.completion_tokens)
cost.total_cost          # 8.475e-05
cost.currency            # 'USD'
cost.pricing_source      # 'model_card'
```

Totals for a whole conversation come from the session. `chat()` appends one
record for each call to `session.metadata["interactions"]`, with the token
counts the vendor reported and the cost at the model card's price:

```python
await llm.chat("My name is Ana. Say hi in three words.", session_id="demo")
await llm.chat("What is my name?", session_id="demo")

session = await llm.get_session("demo")
session.metadata["interactions"][-1]      # shown without its 'timestamp'
# {'provider': 'openai', 'model': 'gpt-5.4-mini', 'prompt_tokens': 35,
#  'completion_tokens': 9, 'total_tokens': 44, 'cached_tokens': 0,
#  'cache_write_tokens': 0, 'cost': 6.675e-05, 'source': 'chat',
#  'usage_source': 'provider'}

stats = await llm.get_session_token_stats("demo")
stats.total_prompt_tokens, stats.total_completion_tokens, stats.interaction_count
# (52, 16, 2)
cost = await llm.estimate_session_cost("demo")
round(cost.total_cost, 8), cost.pricing_source, cost.model_id
# (0.000111, 'model_card', 'gpt-5.4-mini')
```

What the records mean:

- `usage_source` is `'provider'` when the counts are the vendor's, which
  includes a stream whose last chunk reports usage. When a response carries no
  usage, llmcore counts the prepared prompt and the reply itself and marks the
  record `'estimated'`. `stats.estimated_interactions` says how many of those
  a session has. Cached and cache-write tokens are known only from the vendor.
- Each call is priced with the model that answered it, so a session that used
  several models (a pool, or a different `model_name` from one call to the
  next) adds up correctly. `cost.model_id` names the model that used the most
  tokens. `cost.pricing_source` is `'partial'` when some calls have no price
  and `'unavailable'` when none has; check it before trusting a total.
  `stats.total_cost` is the sum of the recorded costs, or `None`.
- An agent run is not a `chat()` call. Its host records it with
  `await llm.record_agent_usage(session_id, records)`, and those records join
  the same list with `source: 'darwin'`.
- `chat(save_session=False)` keeps the record in memory only. A streamed turn
  that produced no text is not recorded.
- A session saved by an earlier version has no records for its old turns. With
  no records at all, `get_session_token_stats` falls back to the token count
  stored on each message, which counts each message once and so leaves out the
  system message and the history sent again on every turn, and
  `estimate_session_cost` returns `total_cost=0.0` with
  `pricing_source='unavailable'`.

To count before sending, ask the provider, which uses the model's own tokenizer
where one exists:

```python
provider = llm.get_provider("openai")
await provider.count_tokens("How many tokens is this sentence?", "gpt-5.4-mini")  # 7
provider.get_max_context_length("gpt-5.4-mini")                                   # 272000
```

`preview_context_for_chat(...)` takes the same arguments as `chat()` and returns
what would be sent, with its token count, without calling the model.

---

## 9. Tools

A tool is a function the model may ask your program to run. llmcore sends the
definitions and carries the results; your program runs the function.

```python
import json
from llmcore import Message, Role, Tool

weather = Tool(
    name="get_weather",
    description="Current weather for a city.",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)

def get_weather(city: str) -> dict:
    return {"city": city, "temp_c": 18, "sky": "clear"}

sid = "tools-demo"

# 1. Ask. The model answers with a tool call, so the text comes back empty.
text = await llm.chat("What is the weather in Paris right now?",
                      session_id=sid, tools=[weather])

# 2. Read the tool calls from the raw response.
provider = llm.get_provider("openai")
calls = provider.extract_tool_calls(llm.get_last_raw_response(sid))
# [ToolCall(id='call_15ab...', name='get_weather', arguments={'city': 'Paris'})]

# 3. Run them, then send the calls and their results back.
assistant = Message(role=Role.ASSISTANT, content="", tool_calls=[
    {"id": c.id, "type": "function",
     "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
    for c in calls
])
results = [
    Message(role=Role.TOOL, tool_call_id=c.id,
            content=json.dumps(get_weather(**c.arguments)))
    for c in calls
]
final = await llm.chat("Answer using the tool result.", session_id=sid,
                       tools=[weather], extra_messages=[assistant, *results])
print(final)
```

```text
The weather in Paris right now is 18°C and clear.
```

The rules behind this:

- `chat()` returns text only. Tool calls are in the raw response, which
  `get_last_raw_response(session_id)` keeps for the most recent non-streaming
  call of that session. A `session_id` is therefore required.
- `extract_tool_calls()` turns the vendor's response into `ToolCall` objects.
  It is defined on the chat providers that support tools.
- `extra_messages` are appended to the session before the new user message.
  `message` must not be empty, because the request always ends with it.
- `tool_choice` accepts `"auto"`, `"required"`, `"none"` or a tool's name.
  With OpenAI Responses, `"none"` keeps supplied declarations in the request
  while disabling calls. Context preparation still counts those declarations.
  A recorded stream can use `accept_tools_disabled_stream_rejection=True`
  to seal an unsolicited proposal as a rejection without retaining the call.

Repeat steps 1 to 3 while the model keeps asking for tools. For an agent that
runs this loop for you, with planning, sandboxing and approval, see the
[agent guide](Agentic_System_Guide.md).

---

## 10. Structured output

To get JSON that matches a schema, pass the provider's own parameter for it.
On OpenAI and the providers that follow its wire format this is
`response_format`:

```python
schema = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "population_millions": {"type": "number"},
    },
    "required": ["city", "population_millions"],
    "additionalProperties": False,
}
reply = await llm.chat(
    "Give the capital of France and its approximate population.",
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "capital", "schema": schema, "strict": True},
    },
)
# '{"city":"Paris","population_millions":2.1}'
```

The reply is a JSON string; parse it with `json.loads`. Whether a model
supports this is recorded on its model card, and the accepted parameter name is
in `get_supported_parameters(model)`.

---

## 11. Model cards

```python
card = llm.get_model_card("openai", "gpt-5.4-mini")
card.model_id                                        # 'gpt-5.4-mini'
llm.get_model_context_length("openai", "gpt-5.4-mini")   # 272000
llm.get_model_pricing("openai", "gpt-5.4-mini")
# {'currency': 'USD', 'batch_discount_percent': 50.0, 'input': 0.75,
#  'output': 4.5, 'cached_input': 0.075, 'reasoning_output': None}

llm.list_model_cards(provider_name="anthropic")      # summaries, filterable
```

A model that has no card still gets a context length, because a prompt has to
be sized against something: the provider's default for a model it does not
know. `get_model_context_length_info` returns the number with its source, so
you can tell that default from a stated limit:

```python
info = llm.get_model_context_length_info("openai", "gpt-5.4-mini")
info.tokens, info.source, info.is_known              # (272000, 'model_card', True)

info = llm.get_model_context_length_info("openai", "my-finetune-v3")
info.tokens, info.source, info.is_known              # (4096, 'default', False)
info.detail      # "no model card, and provider 'openai' does not know the model"
```

`source` is `'model_card'`, `'provider'` (the vendor's catalogue, the server,
or the provider's own table) or `'default'`. The first time a default is used
for a model a warning is logged. After a `chat()`,
`llm.get_last_interaction_context_info(session_id).max_context_length_source`
holds the same three values for the window that prompt was sized against. To
state the real limit, [add a model card](howto/add_a_custom_model_card.md).

Prices are in US dollars per million tokens. Your own cards go in
`~/.config/llmcore/model_cards/<provider>/<model>.json` and take precedence over
the shipped ones. The schema, the lookup rules and the tool that refreshes the
shipped cards are in [model_cards.md](model_cards.md).

---

## 12. Errors

Every error llmcore raises derives from `LLMCoreError`. The ones a chat program
meets:

| Exception | Raised when | Useful attributes |
|---|---|---|
| `ConfigError` | Configuration is invalid, or a named provider is not configured | — |
| `ProviderDependencyError` | A selected adapter requires a missing local library | `instance`, `package`, `extra` |
| `ProviderError` | The vendor refused or failed the request | `provider_name`, `model_name`, `status_code`, `retryable`, `retry_after_seconds`, `original_exception` |
| `ContextLengthError` | The prompt does not fit the model even after trimming | `model_name`, `limit`, `actual` |
| `SessionNotFoundError` | A session id does not exist | — |
| `ValueError` | A keyword argument is not a parameter the provider supports | — |

```python
from llmcore import ConfigError, ProviderError

try:
    await llm.chat("hi", model_name="no-such-model-xyz")
except ProviderError as error:
    print(error.status_code, error.retryable, error.provider_name, error.model_name)
    # 404 False openai no-such-model-xyz
except ConfigError as error:
    print(error)
```

`retryable` tells you whether the same request could succeed later (rate
limits, timeouts, server errors) or never will (bad request, unknown model,
missing permission). The full hierarchy is under
[Exceptions in the API reference](reference/api.md#exceptions).

For OpenAI, DeepSeek, and Kimi, read `ProviderDependencyError` from
`llmcore.exceptions`. If client creation fails, `InitializationError`
carries this error as its cause. Looking up an unavailable instance on
an existing client raises it directly. The `extra` names the llmcore
installation extra that supplies the dependency. The error also inherits
`ConfigError` and `ImportError` for callers that already handle either.

A retryable failure is retried for you, by one layer only:

| How the call is made | Who retries | Requests to a target that keeps answering 503 |
|---|---|---|
| `llm.chat()`, `llm.chat_with_usage()`, the agent system's model calls | The `provider_retry_*` keys in `[llmcore]` | 3 (`provider_retry_max_attempts`) |
| `llm.chat(pool=...)` or a lane | The router | 2 for each target (`routing.retry_same_attempts` is 1), then the next target |
| `provider.chat_completion()` on a provider object you fetched | The vendor's SDK | 3 (`max_retries` is 2); 1 on `transport = "httpx"` |

The vendor's SDK makes a single attempt while one of the first two is in
charge, so the numbers do not multiply. The wait between attempts is the
vendor's `Retry-After` when it sends one, otherwise
`provider_retry_base_delay_seconds` doubling each time, and never more than
`provider_retry_max_delay_seconds`. Set `provider_retry_max_attempts = 1` to
get every failure at once. A failure that is not retryable (a rejected key, an
unknown model, a bad request) is raised after the first request.

---

## 13. Logging and debugging

llmcore logs through the standard `logging` module under the `llmcore` logger
and is quiet on the console by default.

```python
llm.set_log_level("DEBUG")            # for this process
llm.set_raw_payload_logging(True)     # log exact request and response bodies
```

The same two settings in configuration are `[llmcore] log_level` and
`[llmcore] log_raw_payloads`. Raw payloads are logged at `DEBUG` level and
contain your prompts, so leave them off in production.

To inspect one call:

```python
raw = llm.get_last_raw_response("demo")          # the vendor's response body
info = llm.get_last_interaction_context_info("demo")   # what was sent, and why
preview = await llm.preview_context_for_chat("Hello", system_message="Be brief.")
preview["final_token_count"], preview["max_context_length"]
```

---

## 14. The other subsystems

Each is optional and does nothing until configured or called.

Gemini transcription through `llm.media.audio.transcribe()` returns
provider-reported input, output, total and input-modality token counts
in `MediaResult.usage` when Gemini supplies those fields.
[Gemini usage fields](https://aistudio.google.com/api-reference/generate-content#Resource:GenerateContentResponse)

| You want to | Use | Guide |
|---|---|---|
| Generate or edit images, video, speech, music; transcribe audio | `llm.media` | [README, Generative media](../README.md#-generative-media) and the provider guides in the [index](README.md) |
| Fail over between vendors, route by request kind, cap cost | `target=`, `pool=`, `lane=` on `chat()`; `llm.routing` | [Routing_usage.md](Routing_usage.md) |
| Serve an open-weights model on rented GPUs | `llm.runtimes` | [Runtimes_usage.md](Runtimes_usage.md) |
| Run against vLLM, llama.cpp or Ollama | `[providers.vllm]`, `[providers.ollama]` | [Local_servers_usage.md](Local_servers_usage.md) |
| Search the web or scholarly papers | `llm.web_search(...)` | [Search_providers_usage.md](Search_providers_usage.md) |
| Answer from your own documents | `llm.add_documents_to_vector_store(...)`, `chat(enable_rag=True)` | [README, RAG](../README.md#-rag-system), [External_RAG_integration_guide.md](External_RAG_integration_guide.md) |
| Run an agent that plans, uses tools and a sandbox | `AgentManager` | [Agentic_System_Guide.md](Agentic_System_Guide.md) |
| Drive an agent loop from your own application | `llm.run_hosted_tool_engine(...)` | [Hosted_engines_usage.md](Hosted_engines_usage.md) |
| Collect sources and check citations | `llmcore.research.ResearchClient` | [Research_usage.md](Research_usage.md) |
| Get calibrated yes/no, choice or score answers | `provider_name="typesafe"` | [TypeSafe_provider_usage.md](TypeSafe_provider_usage.md) |

Step-by-step recipes for common jobs are in the [how-to guides](howto/README.md).
