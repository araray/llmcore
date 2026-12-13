# Command Code provider: usage guide

[Command Code](https://commandcode.ai) is a coding agent with a paid model
gateway, the **Provider API**. One key reaches 110+ models (116 on
2026-12-08): Claude, GPT, Gemini, Grok, DeepSeek, Kimi, GLM, Qwen, MiniMax, Muse
and more. It also serves TypeSafe's Jev decision model.

The gateway speaks **four protocols**, and each model answers on only some of
them:

| Models | Route llmcore uses | Wire shape |
|---|---|---|
| Claude | `/messages` | Anthropic Messages |
| GPT (default policy) | `/responses` | OpenAI Responses |
| everything else | `/chat/completions` | OpenAI Chat Completions |
| `typesafe/jev` | `/systemone` | TypeSafe System One |

Sending a model to a route that does not serve it returns a 400. llmcore reads
each model's routes from the live `/models` catalog and sends the call there,
so you rarely pick the route yourself. You call `chat()` as with any provider.
Every route's answer comes back in the same Chat Completions shape.

> **Verified live on 2026-12-08** with both transports: all four routes,
> streaming, tool loops, structured output, zero data retention, the error
> bodies and Jev. Where this guide states something the vendor's docs do not,
> it says so.

---

## 1. Install and configure

```bash
pip install "namandu-llmcore[commandcode]"
export CMD_API_KEY="..."        # from https://commandcode.ai/studio (API keys)
```

The key is looked up in this order: `api_key`, then `api_key_env_var`, then
`CMD_API_KEY`, `COMMAND_CODE_API_KEY` and `COMMANDCODE_API_KEY`. The first two
variable names are the ones Command Code's own CLI reads, so one key serves
both.

> **Plan:** GOAT, Pro, Max and Team plans include API usage. The Go plan and
> accounts with no plan pay for API calls from credits. A Go key with no
> credits gets `403 upgrade_required`, which llmcore reports as
> `failure_kind = "insufficient_credit"`: add credits in Studio > Billing.

`[providers.commandcode]` (all keys optional):

```toml
[providers.commandcode]
# api_key_env_var = "CMD_API_KEY"
default_model = "claude-sonnet-5-5"
transport = "httpx"          # direct HTTP (default) | "sdk": the OpenAI / Anthropic SDKs
messages_api = "exclusive"   # models served only on /messages | "all": prefer Messages
# zdr = true                 # zero data retention on every request (or env CMD_ZDR=1;
                             # setting zdr = false here would override that variable)
responses_api = "openai"     # GPT -> /responses | "all" | "never"
messages_api = "exclusive"   # /messages only for Claude | "all": every model listing it
catalog_ttl = 3600           # seconds the live /models catalog is trusted
timeout = 120
max_retries = 2
# base_url = "https://api.commandcode.ai/provider"   # env CMD_BASE_URL
```

No section is needed for one-off calls. With a key in the environment, a
dynamic target works on its own:

```python
await llm.chat("hi", target="commandcode:kimi-k3")
await llm.chat("hi", target="commandcode:claude-opus-5-5?effort=high")
```

`command_code` and `command-code` are accepted as provider-name aliases.

---

## 2. Chat

```python
from llmcore import LLMCore

llm = await LLMCore.create()
await llm.chat("Explain CRDTs in two lines", provider_name="commandcode",
               model_name="claude-sonnet-5-5")
await llm.chat("Same, terser", provider_name="commandcode", model_name="kimi-k3")
await llm.chat("Same, in Portuguese", provider_name="commandcode",
               model_name="deepseek/deepseek-v4.1-flash", stream=True)
```

### Model names

A name resolves the way the Command Code CLI resolves `--model`:

1. the exact id (`moonshotai/Kimi-K3`)
2. the same id, ignoring case
3. the part after `/` (`kimi-k3`, `glm-5.3`, `deepseek-v4-flash`)

A short name that matches more than one model raises `ConfigError` and lists
the candidates. It never picks one silently.

```python
cc = llm.get_provider("commandcode")
cc.resolve_model("kimi-k3")          # "moonshotai/Kimi-K3"
cc.route_for("claude-haiku-5-5")     # "messages"
cc.route_for("gpt-6-sol")            # "responses"
cc.route_for("kimi-k3")              # "chat"
await cc.get_models_details()        # every model, with route + context window
await cc.refresh_catalog()           # re-read /models now
```

### Reasoning effort

`effort=` is llmcore's canonical knob, and it is translated per route:

- **Claude** (`/messages`): the Anthropic provider's own rules apply.
  `output_config.effort` with adaptive thinking on Claude 4.6+, and a thinking
  budget on older models.
- **GPT** (`/responses`, the default for GPT): `effort` is sent as
  `reasoning.effort`. Pass `reasoning_summary="auto"` (or
  `reasoning={"effort": ..., "summary": "auto"}`) to also get a readable
  summary, when the model offers one.
- **Everything else** (`/chat/completions`): `effort` is sent as
  `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
  `max`). Upstream-specific `reasoning={...}` and `thinking={...}` are also
  accepted and passed through.

Reasoning text is available the same way on every route:

```python
resp = await cc.chat_completion(messages, "deepseek/deepseek-v4-pro")
cc.extract_reasoning_content(resp)   # open models' `reasoning`, or Claude's thinking
cc.extract_reasoning_details(resp)   # structured reasoning to send back on the next turn
```

For multi-turn tool use on reasoning models, send the model's reasoning back
on the next request. On `/chat/completions`, put `extract_reasoning_details(resp)`
in that assistant message's `metadata["reasoning_details"]`. On `/responses`,
put `extract_reasoning_items(resp)` in `metadata["reasoning_items"]` (see the
Responses section below).

### Tools, vision, caching

These work as they do on the underlying protocol, because each route is served
by llmcore's own Anthropic or OpenAI implementation. That covers `tools=` and
`tool_choice=`, images through `metadata["inline_images"]`, and Claude prompt
caching through `metadata["cache_control"]`. Request bodies are capped at
32 MiB.

**A message holds text and images, nothing else.** The gateway's schema
refuses audio, file and document parts with `400 Invalid input` before any
model sees them, including for models that take audio or PDFs at their own
vendor. llmcore's error says so, and the `commandcode` model cards never claim
audio or video input. The gateway does not check vision per model: an image
sent to a model without vision gets the upstream's own error.

**Usage** arrives at the end of every stream on every route, with no opt-in.
`extract_usage_details()` reports cache reads and writes on all of them. On
some open models the gateway cannot get a reasoning-token count from the
upstream and estimates one; then `reasoning_tokens_estimated` is `True` and the
figure is not a billing figure.

### Models on two wires

Since December 2026 a few open models answer on the Anthropic wire as well as
the OpenAI ones: Kimi K3, GLM-5.3 Flash, DeepSeek V4 Flash, DeepSeek V4.1 Flash
and Ergo 1.0 on 2026-12-08. The vendor's docs name Chat Completions as the home
of its open models and `/messages` as an extra, with an outage of its own
(`503 overloaded_error`). So llmcore keeps these models on their OpenAI wire,
where `reasoning_effort` and `responses=` apply and reasoning tokens are
reported. To use the Anthropic wire:

```python
# one call
await cc.chat_completion(messages, "kimi-k3", route="messages")
await llm.chat("...", provider_name="commandcode", model_name="kimi-k3", route="messages")
```

```toml
# every model that lists /messages
[providers.commandcode]
messages_api = "all"
```

`route=` takes `"chat"`, `"responses"` or `"messages"` and wins over
`responses=`. It is checked against what the model lists, so
`route="messages"` on a GPT model raises before any request is sent. Claude
answers on `/messages` only, whatever the settings.

### Recorded Chat Completions streams

Use `transport = "httpx"` with a model routed to `/chat/completions`.
Open models that list both the OpenAI wire and `/messages` use their
OpenAI wire by default. Set `messages_api = "all"` to prefer Messages.
`LLMCore.can_record_tool_stream(target=...)` checks the selected model.
For a saved stream, pass the session input pin and completion key to
`chat`. Retain native tool requests for tool-enabled calls. The saved
assistant includes the complete call group and the reasoning data needed
for its next request.

The stream needs a verified terminal choice and the gateway's `[DONE]`
marker. If the catalog refresh changes the model's route during that
request, the recorded call stops before dispatching to a different
protocol.

### OpenAI Responses API

Most non-Claude models answer on both `/chat/completions` and `/responses`.
`responses_api` decides which one is used:

| `responses_api` | GPT models | other models |
|---|---|---|
| `"openai"` (default) | `/responses` | `/chat/completions` |
| `"all"` | `/responses` | `/responses` where offered |
| `"never"` | `/chat/completions` | `/chat/completions` |

The default is the same split Command Code's official pi provider makes.
Override it per call with `responses=True` or `responses=False`. A model listed
on only one of the two routes uses that route whatever the setting.

What the Responses route adds:

- **Reasoning that survives a tool loop.** Requests are stateless
  (`store: false`) and ask for encrypted reasoning. Take
  `cc.extract_reasoning_items(resp)` and put it in that assistant turn's
  `metadata["reasoning_items"]`. llmcore sends it back ahead of the turn, so
  the model keeps its chain of thought without anything stored server-side:

  ```python
  first = await cc.chat_completion(history, "gpt-6-sol", tools=[weather])
  history.append(Message(
      role=Role.ASSISTANT, content="",
      tool_calls=first["choices"][0]["message"]["tool_calls"],
      metadata={"reasoning_items": cc.extract_reasoning_items(first) or []},
  ))
  history.append(Message(role=Role.TOOL, content="22C", tool_call_id="call_..."))
  second = await cc.chat_completion(history, "gpt-6-sol", tools=[weather])
  ```

- **Parameters in either spelling.** `max_tokens`, `response_format`,
  `reasoning_effort` and `effort` are translated into `max_output_tokens`,
  `text.format` and `reasoning.effort`. The Responses fields themselves
  (`reasoning={"effort": ..., "summary": "auto"}`, `text`, `include`, `store`,
  `truncation`, …) are accepted and win when both are given. A strict
  `json_schema` `response_format` works as it does at OpenAI.
- **Raw tool declarations** through `extra_tools=[...]` (`custom`,
  `local_shell`), next to llmcore `Tool` objects. The gateway's tool rules:
  - `function` and `custom` tools run in your client, as always.
  - Built-in declarations such as `web_search` are forwarded for the upstream
    to accept or refuse. In testing (2026-11-15 and again 2026-12-08) a
    `web_search` declaration was accepted and produced no search call and no
    citations. So `native_search` is not advertised.
  - Remote `type: "mcp"` tools are refused with a 400. Run the MCP server on
    your side and declare its tools as functions.
  - With zero data retention on, only `function`, `custom` and `local_shell`
    are allowed. Anything else is `422 cmd_zdr_unsupported_tool`.
- **Stateless only.** The gateway returns its own response ids (`gen_...`).
  The upstream refuses them as `previous_response_id`, and there is no
  `GET /responses/{id}`. Carry state by replaying reasoning items, as above;
  llmcore's error for a refused `previous_response_id` says the same.
- **Status mapping.** `status: "incomplete"` reports `finish_reason: "length"`
  (or `content_filter`). `status: "failed"` raises a `ProviderError` with the
  gateway mapping, retryable where the upstream says so.

The request/response conversion is a standalone module,
`llmcore.providers.openai_responses`, so other providers can reuse it.

---

## 3. Zero data retention

```python
await llm.chat("...", provider_name="commandcode", zdr=True)   # this call only
```

`zdr = true` in config (or `CMD_ZDR=1`) turns it on for every call. It sends
`x-cmd-zdr: 1`, so only upstreams that retain nothing serve the request. If a
model has no such upstream, the call fails with `422 cmd_zdr_no_providers`
rather than quietly using one that retains data. Jev has none, and neither do
most free models (the time-limited free rows of paid models are the
exception). Claude's `/messages` route is zero-retention at account level
already. Under ZDR the Responses route accepts only tools your client runs
(see above), and a request can cost more, because fewer upstreams qualify.

---

## 4. Decision model (Jev)

```python
from llmcore.providers.typesafe_provider import Choice, Noul, Score

result = await cc.system_one(
    state="The user said: the build is green and all tests pass.",
    questions={
        "done": Noul(instructions="Is the work finished?"),
        "mood": Choice(instructions="Tone?", criteria={"calm": "...", "urgent": "..."}),
    },
)
result.answers_dict()   # {"done": {"type": "noul", "noul": 0.59}, ...}
```

The arguments and result are those of the
[TypeSafe provider](TypeSafe_provider_usage.md). Jev is billed at $0.042 per
1M input tokens, and output is free. Calling `chat()` with `typesafe/jev`
raises an error that points here.

- `model="typesafe/jev-1.14.0"` pins the 1.14.0 release. Same request, same
  price.
- One request takes up to 100 questions, which share one state. The model's
  budget is 64K tokens for the state plus all questions, and 32K for the state
  plus the longest single question.
- Jev never streams and has no zero-data-retention upstream (`zdr=True` is a
  422).

The gateway's Jev is **text only**. Jev 1.14's image `assets` and `Box`
questions work on the direct `typesafe` provider. Through the gateway,
measured on 2026-11-16, a Box question is a 400, and an image request is
accepted but answered without the image: a red-square Noul came back 0.25,
against 0.99 direct. `cc.system_one` therefore refuses both up front with a
non-retryable `ProviderError` instead of returning a confidently wrong answer.

---

## 5. Errors and tracing

Every error is a `ProviderError` (or a `ContextLengthError`) with these
attributes:

| attribute | meaning |
|---|---|
| `status_code` | HTTP status, or the upstream's code for in-band failures |
| `error_code` | Command Code's code, e.g. `cmd_zdr_no_providers`, `upgrade_required`, `unsupported_model` |
| `failure_kind` | what routing should do: `auth`, `rate_limit`, `server`, `model_not_found`, `refusal`, `insufficient_credit`, … |
| `retryable` | whether the same call may succeed later |
| `trace_id` | Command Code's `x-trace-id`; quote it when reporting a problem |
| `gateway_routing` | the gateway's upstream attempts, when it sent them |

Command Code's 403s are not all the same, and `failure_kind` tells them apart.
`model_region_unavailable` lets routing fail over to a peer.
`upgrade_required` is a Go account with no credits, so it is
`insufficient_credit`: the target cools down and works again once credits are
added.

| status | code or type | `failure_kind` | retry | meaning |
|---|---|---|---|---|
| 400 | `unsupported_model` | `model_not_found`, or `bad_request` when the message names another route | no | not in the catalog, or sent to the wrong wire |
| 400 | `Invalid input` on `messages.N.content` | `bad_request` | no | an audio, file or document part |
| 401 | `authentication_error` | `auth` | no | missing or invalid key |
| 403 | `upgrade_required` | `insufficient_credit` | no | Go plan with no credits |
| 403 | `model_region_unavailable` | `model_not_found` | no | not served in your region; not charged |
| 403 | `content_policy_refused`, `upstream_refused` | `refusal` | no | refused; not charged |
| 404 | `model_not_found` | `model_not_found` | no | listed by `/models`, unknown to its upstream |
| 413 | `request_too_large` | `bad_request` | no | body over 32 MiB |
| 422 | `cmd_zdr_no_providers` | `model_not_found` | no | no zero-data-retention upstream |
| 422 | `cmd_zdr_unsupported_tool` | `bad_request` | no | a built-in tool under ZDR |
| 429 | `rate_limit_error` | `rate_limit` | yes | upstream rate limit |
| 502 | `model_temporarily_unavailable`, `upstream_unavailable` | `server` | yes | gateway-side outage; not charged |
| 503 | `overloaded_error` | `server` | yes | `/messages` only, open models: use the OpenAI wire |

On `/messages` the gateway sends Anthropic's envelope, which has a type and a
message and no code. llmcore reads the wording there, so `error_code` is
`unsupported_model` on every route and the stale-catalog retry works on all of
them.

Gateway behaviour handled for you:

- **Upstream failures sent as HTTP 200.** An upstream can fail mid-response
  and the gateway still answers 200, with `finish_reason: "error"` and partial
  content. llmcore raises a retryable `ProviderError` and keeps the fragment on
  `err.partial_content`. It never returns the fragment as an answer. In a
  stream, the error is raised after the chunks already delivered.
- **Nested error messages.** Some errors carry the upstream error as JSON
  inside `error.message`, with the gateway's routing attempts. These are
  unwrapped into a readable message.
- **Stale catalog.** If the gateway says a model is served on a different
  route, the catalog is re-read and the call retried once on the right one.
- **Stream failures.** A stream that fails before its first chunk raises at
  call time, where routing can still fail over.

`cc.last_call_info()` returns the trace id and route of the last call in the
current task. Non-streaming responses carry the same data under
`response["commandcode"]`, and `extract_usage_details()` includes it.

- With `transport = "sdk"`, successful calls have no trace id: the OpenAI and
  Anthropic SDKs do not hand back response headers. Errors carry it on both
  transports.
- `upstream` (which provider served an open model) is reported when the gateway
  sends it. It did in November 2026 and has not since December.

---

## 6. Model cards and pricing

`default_cards/commandcode/` holds a card for every served model, plus Jev.
`cardctl generate commandcode` rebuilds them from the public catalog and needs
no key.

- **Prices** are transcribed from Command Code's
  [pricing page](https://commandcode.ai/docs/resources/pricing-limits) into
  `tools/cardctl/enrichments/commandcode.toml`, with input, output, cache-read
  and cache-write rates. They are Command Code's prices, which differ from the
  vendors' own.
- **Peak/off-peak** (DeepSeek V4.x): the card holds the *peak* rate, so cost
  estimates never come in low. The off-peak rate and schedule are in
  `provider_extension.off_peak`.
- **Deals** (MiniMax M3, -50%): the card holds the list price, with the deal in
  `provider_extension.deal`.
- **Capabilities and max output** come from llmcore's card for the same model
  at its original vendor (`provider_extension.capabilities_from`), unless that
  card is a placeholder. Then they come from model-family defaults.
- **Audio and video input are never claimed**, whatever the vendor card says,
  because the gateway refuses those parts.
- **Routes.** `provider_extension.routes` lists every wire a model answers on
  and `provider_extension.route` the one llmcore uses by default. The provider
  routes from these when the live catalog cannot be read.
- **Free models** carry their daily request caps
  (`provider_extension.daily_request_cap`), and time-limited ones the date the
  free row ends (`free_until`). Free models come and go within weeks: the
  catalog on 2026-12-08 had seven, one of which (`stealth/tinsel-alpha:free`)
  was listed while its upstream answered 404.
- **No capability data for models without a vendor card.** For those, only
  tool calling is set. Several return reasoning text anyway; the card does not
  say so.

The catalog changes often (20 models added and 2 retired between 2026-11-15
and 2026-12-08). Refresh the cards with:

```bash
python -m tools.cardctl diff commandcode          # what changed, read-only
python -m tools.cardctl generate commandcode      # write new and updated cards
python -m tools.cardctl cleanup commandcode --remove-unlisted --write
```

New models need a price row in `tools/cardctl/enrichments/commandcode.toml`
first, transcribed from the pricing page. Prices match by exact id, so a
`:free` id and its paid sibling each need their own row.

---

## 7. Limits

- Built-in Responses tools (`web_search`) are forwarded by the gateway, but
  have not been seen to run. See the Responses section.
- `/responses` is stateless: no `previous_response_id`, no retrieval, no
  background runs.
- Text and image input only. No audio, file or document parts, no embeddings
  endpoint and no `/messages/count_tokens`.
- Command Code publishes no rate-limit headers and no usage or balance API.
  Spend is visible in Studio.
- No trace id on successful calls over `transport = "sdk"`.
- Token counts are estimates (`o200k_base`). The gateway serves a dozen
  tokenizer families and exposes no count endpoint.
