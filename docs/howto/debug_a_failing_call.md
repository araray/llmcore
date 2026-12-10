# How to debug a call that fails or answers strangely

Work down this list. Each step answers one question and needs nothing more
than the `LLMCore` object you already have.

## 1. Read the exception

```python
from llmcore import ConfigError, ContextLengthError, ProviderError

try:
    reply = await llm.chat(prompt, session_id=sid)
except ProviderError as error:
    print(error)                        # provider, message, model, HTTP status
    print(error.status_code, error.retryable, error.retry_after_seconds)
    print(repr(error.original_exception))
except ContextLengthError as error:
    print(error.model_name, error.limit, error.actual)
except ConfigError as error:
    print(error)
```

| What you see | What it means | What to do |
|---|---|---|
| `ConfigError: Provider instance 'x' not configured or failed to load. Available instances: [...]` | The name is not one of the loaded providers | Use a listed name, add a `[providers.x]` section, or use `target="x:model"` |
| `ProviderError` with `status_code` 401 or 403 | The key is missing, wrong, or lacks access to the model | Check the vendor's key variable in the environment of **this** process |
| `ProviderError` with `status_code` 404 | The model id is not one this vendor serves | List what the key can reach: `await llm.get_provider_model_details("x", fetch_remote=True)` |
| `ProviderError` with `status_code` 429, `retryable` true | Rate limited | Wait `retry_after_seconds`, or use a [pool](fail_over_between_providers.md) |
| `ProviderError` with `status_code` 400 | The vendor rejected the request body | Go to step 3 and read what was sent |
| `ValueError: Unsupported parameter '...'` | A keyword argument is not one the provider accepts | `llm.get_provider("x").get_supported_parameters(model)` |
| `ContextLengthError` | The prompt does not fit even after trimming | Shorten it, start a new session, or use a model with a larger window |

## 2. Check what llmcore thinks is configured

```python
llm.get_available_providers()                 # which providers loaded
llm.get_runtime_config("llmcore")             # default_provider, log_level, ...
llm.get_runtime_config("providers")["openai"] # this provider's settings
llm.get_provider_details("openai")            # the model that will be used by default
llm.get_config_file_path()                    # the file passed to create(), if any
```

`get_runtime_config` returns values as they are. If `api_key` was set in a
config file or in `config_overrides`, it is in that dictionary in clear text, so
do not print the whole thing into a log or a bug report.

A provider is listed when it loaded, which needs its own key. If one is listed
that you set no key for, the key came from a `.env` file: `LLMCore.create()`
loads the first one it finds in the current directory or a parent.
`llm.get_dotenv_file_path()` returns that file, and
`LLMCore.create(load_dotenv_file=False)` does not look for one. See
[Credentials in the manual](../MANUAL.md#credentials).

A setting you put in the environment and do not see here was not applied.
`llm.get_ignored_environment_variables()` lists the `LLMCORE_*` variables that
are set and changed nothing, and each one was logged as a warning at
`create()`. The variable must be `LLMCORE_<SECTION>__<KEY>` with two
underscores between levels, and it only reaches keys that have a value in the
packaged defaults; see
[Configuration in the manual](../MANUAL.md#4-configuration).

## 3. See exactly what would be sent

`preview_context_for_chat` takes the same arguments as `chat` and calls no
model:

```python
preview = await llm.preview_context_for_chat(prompt, session_id=sid,
                                             system_message="Be brief.")
preview["provider"], preview["model"]
preview["final_token_count"], preview["max_context_length"]
preview["context_truncation_applied"]         # True if history was trimmed to fit
for message in preview["prepared_messages"]:
    print(message)
```

A reply that ignores something said earlier is often explained here: the
earlier turn was trimmed, or it belongs to a different `session_id`.

## 4. See exactly what came back

For the most recent non-streaming call of a session:

```python
raw = llm.get_last_raw_response(sid)          # the vendor's response, as a dict
info = llm.get_last_interaction_context_info(sid)
```

An empty reply with a tool call, a `finish_reason` of `length` (the answer was
cut by `max_tokens`), and a refusal all show up in `raw` and not in the text
`chat()` returned.

## 5. Turn on logging

```python
import logging
logging.basicConfig(level=logging.DEBUG)

llm.set_log_level("DEBUG")
llm.set_raw_payload_logging(True)     # request and response bodies, at DEBUG
```

Raw payload logging prints your prompts and the model's replies. Turn it off
again with `set_raw_payload_logging(False)`.

## 6. If routing is involved

When the call uses `pool=`, `lane=` or a classifier, ask where it went and why:

```python
print(await llm.routing.why(prompt, pool="main"))
llm.routing.health()
```

To reproduce a result without any routing decision, call the same model
directly with `target="provider:model"`.

## 7. Rule out llmcore

Call the provider object directly, with no session, no context preparation
and no routing:

```python
from llmcore import Message, Role

provider = llm.get_provider("openai")
raw = await provider.chat_completion(
    [Message(role=Role.USER, content="Reply with exactly: pong")],
    model="gpt-5.4-mini",
)
provider.extract_response_content(raw)
```

If this fails the same way, the problem is between the provider and the
vendor: the key, the model id, the account. If it works, the problem is in what
llmcore added: the session history, the system message, a parameter.
