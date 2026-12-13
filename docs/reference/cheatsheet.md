# llmcore cheat sheet

One page of the calls used most. Every call was run against llmcore 0.53.0 with
a live model, except the image, speech and video generation lines, which are
checked against the code's signatures only. Explanations are in the
[manual](../MANUAL.md); full signatures are in the [API reference](api.md).

## Setup

```bash
pip install "namandu-llmcore[openai,anthropic]"     # one extra per provider
export OPENAI_API_KEY="sk-..."              # the vendor's own variable
```

```python
from llmcore import LLMCore, Message, Role, Tool, ProviderError, ConfigError

llm = await LLMCore.create()                               # defaults + ~/.config/llmcore/config.toml
llm = await LLMCore.create(config_file_path="project.toml")
llm = await LLMCore.create(config_overrides={"llmcore": {"default_provider": "openai"}})
async with await LLMCore.create() as llm: ...              # closes itself
await llm.close()
```

## Chat

```python
text = await llm.chat("Hello")
text = await llm.chat("Hello", system_message="Be brief.", temperature=0.2, max_tokens=200)
text = await llm.chat("Hello", provider_name="anthropic", model_name="claude-haiku-5-5")
text = await llm.chat("Hello", target="openai:gpt-5.4-mini")        # any provider with a key in the environment
text = await llm.chat("Hello", effort="high")                       # none|minimal|low|medium|high|xhigh|max
text = await llm.chat("Hello", save_session=False)                  # leave nothing in storage

async for piece in await llm.chat("Hello", stream=True):            # note the await
    print(piece, end="")

text, usage = await llm.chat_with_usage("Hello")                    # usage.prompt_tokens, .completion_tokens
```

## Sessions

```python
await llm.chat("My name is Ada.", session_id="s1")
await llm.chat("What is my name?", session_id="s1")
session = await llm.get_session("s1")          # ChatSession; session.messages
rows = await llm.list_sessions()               # list of dicts: id, name, message_count, ...
await llm.fork_session("s1")                   # copy to a new session
await llm.delete_session("s1")
```

## Tokens and cost

```python
cost = llm.estimate_cost("openai", "gpt-5.4-mini", prompt_tokens=1000, completion_tokens=200)
cost.total_cost, cost.currency                                    # USD
(await llm.get_session("s1")).metadata["interactions"]            # one record per chat() call: tokens, cost, usage_source
stats = await llm.get_session_token_stats("s1")                   # totals; .total_cost, .estimated_interactions
cost = await llm.estimate_session_cost("s1")                      # each call priced with its own model; check .pricing_source
await llm.record_agent_usage("s1", [{"provider": "openai", "model": "gpt-5.4-mini",   # agent runs are recorded by
    "prompt_tokens": 1200, "completion_tokens": 300}])                                 # their host, into the same list
provider = llm.get_provider("openai")
await provider.count_tokens("some text", "gpt-5.4-mini")
provider.get_max_context_length("gpt-5.4-mini")
preview = await llm.preview_context_for_chat("Hello")             # what would be sent; no model call
```

## Tools

```python
tool = Tool(name="get_weather", description="Weather for a city.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
await llm.chat("Weather in Paris?", session_id="t1", tools=[tool])
calls = llm.get_provider("openai").extract_tool_calls(llm.get_last_raw_response("t1"))
# run each call, then:
await llm.chat("Answer using the tool result.", session_id="t1", tools=[tool], extra_messages=[
    Message(role=Role.ASSISTANT, content="", tool_calls=[...]),    # the calls, in OpenAI's shape
    Message(role=Role.TOOL, content='{"temp_c": 18}', tool_call_id=calls[0].id),
])
```

## Providers and models

```python
llm.get_available_providers()                                     # names loaded from config
await llm.get_provider_model_details("openai")                    # from model cards
await llm.get_provider_model_details("openai", fetch_remote=True) # from the vendor
llm.get_provider("openai").get_supported_parameters("gpt-5.4-mini")
llm.get_model_card("openai", "gpt-5.4-mini")
llm.get_model_context_length("openai", "gpt-5.4-mini")
llm.get_model_context_length_info("openai", "gpt-5.4-mini")       # .tokens .source .is_known
llm.get_model_pricing("openai", "gpt-5.4-mini")                   # USD per million tokens
llm.list_model_cards(provider_name="anthropic")
```

## Routing

```python
await llm.chat("hi", pool="main")              # failover across a configured pool
await llm.chat("hi", lane="deep")              # a named destination from [routing.lanes]
await llm.chat("hi", profile="frugal")         # a named parameter set from [routing.profiles]
plan = await llm.routing.explain("hi")         # where it would go; no call made
print(await llm.routing.why("hi"))
llm.routing.health()
```

## Media, search, documents

```python
image = await llm.media.images.generate("a calico cat asleep on books")
speech = await llm.media.audio.speak("Hello there.")
job = await llm.media.video.generate("a fjord at dawn", provider="fal")
result = await llm.media.wait(job, timeout=600)
llm.media.capabilities()                       # what this configuration can do

found = await llm.web_search("llmcore python", provider="serper", count=5)
found.success, found.items                     # a failed search sets success=False; it does not raise
await llm.add_documents_to_vector_store([{"content": "...", "metadata": {}}], collection_name="docs")
await llm.chat("What do the docs say?", enable_rag=True, rag_collection_name="docs")
```

## Configuration

```toml
# ~/.config/llmcore/config.toml
[llmcore]
default_provider = "openai"

[providers.openai]
default_model = "gpt-5.4-mini"
```

```bash
export LLMCORE_LLMCORE__DEFAULT_PROVIDER="openai"          # [llmcore] keys repeat the section name
export LLMCORE_PROVIDERS__OPENAI__DEFAULT_MODEL="gpt-5.4-mini"
```

```python
llm.get_ignored_environment_variables()   # LLMCORE_* names that are set and changed nothing
```

```python
llm.get_runtime_config("providers")
llm.set_runtime_config("providers.openai.timeout", 30)
llm.sync_config_to_file()
llm.set_log_level("DEBUG"); llm.set_raw_payload_logging(True)
```

Order of precedence, lowest first: packaged defaults, `~/.config/llmcore/config.toml`,
`config_file_path`, environment, `config_overrides`. A `.env` file in the
current directory or a parent is loaded at `create()`; variables already in
the environment win over it. `llm.get_dotenv_file_path()` names the file;
`LLMCore.create(load_dotenv_file=False)` skips it.

## Errors

```python
try:
    await llm.chat("hi")
except ProviderError as e:      # e.status_code, e.retryable, e.retry_after_seconds, e.provider_name, e.model_name
    ...
except ConfigError as e:        # bad configuration, unknown provider name
    ...
```

`ContextLengthError` (`.limit`, `.actual`), `SessionNotFoundError`, and
`ValueError` for a keyword the provider does not support.

## Command line

```bash
llmcore-routing why "summarise this file"       # where a prompt would go
llmcore-routing health
llmcore-runtimes status
llmcore-storage validate
python -m tools.cardctl doctor                  # from a checkout: model card coverage
python -m tools.cardctl generate openai --dry-run
python -m tools.docgen --check                  # from a checkout: are the reference pages current?
```

Every command and option: [cli.md](cli.md).
