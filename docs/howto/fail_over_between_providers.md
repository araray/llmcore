# How to fail over between providers

Use this when one vendor being rate limited, out of credit or down should not
stop your program. You name an ordered list of targets once, as a pool, and
pass `pool=` to `chat()`. llmcore tries the first target and moves to the next
when the failure is one another vendor could avoid.

Verified live with llmcore 0.53.0 on 2026-12-08: the first target had no valid
key, and the call was answered by the second.

## 1. Define a pool

A target is `provider:model`, optionally with parameters after a `?`.

```toml
# ~/.config/llmcore/config.toml
[routing.pools.main]
targets = [
  "anthropic:claude-haiku-5-5",
  "openai:gpt-5.4-mini",
]
strategy = "priority"     # try them in the order written
max_attempts = 3
```

Each provider needs its key in the environment (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`). A provider needs no `[providers.*]` section to be a target.

A target with no key is skipped. With no `ANTHROPIC_API_KEY` set, the pool
above goes straight to OpenAI, and llmcore logs once that
`anthropic:claude-haiku-5-5 cannot be used` with the variable to set. When no
target in the pool has a key, the call raises `NoTargetAvailableError`, and the
message lists each target with the variable it needs.

## 2. Use it

```python
reply = await llm.chat("Reply with exactly: pong", pool="main")
# 'pong'
```

The call looks the same whether the first target answered or the second did.
The output in the next step comes from a run where the Anthropic key was not
valid, so the first target failed with 401 and the second answered.

## 3. See what happened

```python
print(await llm.routing.why("Reply with exactly: pong", pool="main"))
```

```text
pool=main strategy=priority chosen=openai:gpt-5.4-mini est=$0.002309
  -> openai:gpt-5.4-mini
     anthropic:claude-haiku-5-5 — skipped: marked unusable for this process (auth)
```

`why()` makes no model call. It reports where a message would go now, given
what llmcore has learned about each target.

```python
llm.routing.health()
# {'anthropic:claude-haiku-5-5': {'available': False, 'failures': 1,
#    'last_error': "... Authentication failed: Error code: 401 ...", ...},
#  'openai:gpt-5.4-mini': {'available': True, 'failures': 0, 'last_error': None, ...}}
```

Each entry has these keys: `available`, `unusable`, `cooldown_remaining`,
`failures`, `consecutive_failures`, `successes`, `last_error`, `last_failure`,
`ewma_latency_seconds`, `in_flight`, `balance`.

To plan without sending anything:

```python
plan = await llm.routing.explain("Reply with exactly: pong", pool="main")
plan.summary()
# 'pool=main strategy=priority chosen=anthropic:claude-haiku-5-5 est=$0.000257'
```

From a shell, the same questions are `llmcore-routing why "<prompt>" --pool main`
and `llmcore-routing health`.

## What triggers a move to the next target

| Failure | This target | Next target tried? |
|---|---|---|
| Rate limit (429) | Rested for a short time, or for as long as the vendor's `Retry-After` says | Yes |
| Out of credit (402) | Rested for a long time (10 minutes by default) | Yes |
| Key rejected by the vendor (401, 403) | Marked unusable for the rest of the process | Yes |
| No key at all for the provider | Never chosen; nothing is sent to it | Yes. It does not count towards `max_attempts` |
| Timeout | Rested briefly | Yes |
| Server error (5xx), connection failure | Retried once in place first | Yes |
| Model not found (404) | Rested for a long time | Yes |
| Prompt too long for the model | Unchanged | Yes: a target with a larger window is tried |
| A request the vendor rejects as invalid (400) | Unchanged | No: another vendor would reject it too |
| The model refuses the content | Unchanged | No, unless `on_refusal = "failover"` is set |

"Retried once in place" is two requests to that target and no more. While a
pool is in charge of a call, the vendor's SDK does not retry on its own, so a
target that keeps failing is left after the second request.

The complete table, the seven selection strategies, cost ceilings and
per-conversation pinning are in [Routing_usage.md](../Routing_usage.md#2-pools-failover).

## Limits

- **Streaming.** A stream that fails before its first piece fails over. Once a
  piece has been delivered, there is no failover: text already shown cannot be
  taken back.
- **Different models answer differently.** A pool is for targets you consider
  interchangeable for the task. If the second model is weaker, your program
  gets weaker answers during an outage without an error to tell it so. Log
  `llm.routing.health()` or check which target served a call.
- **Conversations stay put.** By default a session keeps the target that
  answered its first turn (`affinity = "session"`), because switching model
  mid-conversation discards the cached prompt. One failed turn moves that turn
  only.
