# Hosted Darwin engines — usage guide

A **hosted engine** runs Darwin's cognitive cycle inside your application
without letting llmcore call a model or run a tool. llmcore writes each prompt,
hands it to a callback you supply, reads the reply and decides the next step.
Your application, the **host**, makes every model call and performs every tool
call.

Use a hosted engine when the host must own those calls: it has its own model
client, its own spending and approval rules, or its own durable record of what
ran. Use a normal agent run (`EnhancedAgentManager.run()`) when llmcore should
call the provider and run the tools itself.

There are two hosted engines. Both are methods of the `LLMCore` facade, and
`"darwin"` is the only engine name they accept.

| Engine | Use it when | Methods |
|---|---|---|
| **advice** | you want one reasoned answer from a context you supply, and the model needs no tools | `describe_hosted_advice_engine`, `run_hosted_advice_engine` |
| **tools** | the model must call tools, and the host must authorize and perform every call | `describe_hosted_tool_engine`, `run_hosted_tool_engine` |

> **Verified offline on 2026-12-08** against llmcore 0.53.0. Every example
> below was run with stand-in callbacks, and its output is shown as printed.
> No model provider was called, and no example needs an API key.

---

## Contents

- [1. What a hosted engine is](#1-what-a-hosted-engine-is)
- [2. Describe: the descriptor](#2-describe-the-descriptor)
- [3. The model requests a run makes](#3-the-model-requests-a-run-makes)
- [4. Run the advice engine](#4-run-the-advice-engine)
- [5. Run the tool engine](#5-run-the-tool-engine)
- [6. Replay](#6-replay)
- [7. How a run ends](#7-how-a-run-ends)
- [8. Errors raised](#8-errors-raised)
- [9. Limits and what the engines do not do](#9-limits-and-what-the-engines-do-not-do)

---

## 1. What a hosted engine is

### Who owns what

| Concern | Owner |
|---|---|
| The prompt for each step, and the order of the steps | llmcore |
| Reading each model reply as a plan, a tool proposal, a reflection or an answer | llmcore |
| Counting model requests and tool calls against the limits you pass | llmcore |
| Calling the model: client, credentials, sampling settings, retries, spend | host, in `request_model` |
| Deciding whether a tool call may run, running it, and knowing how it ended | host, in `request_tool` |
| What the model is told about the task | host: the `question` and `context` strings, nothing else |
| Keeping anything between runs: replies, tool results, the answer | host |

### Compared with a normal agent run

A normal Darwin run is built with `LLMCore.create_enhanced_agent_manager()`
and started with `EnhancedAgentManager.run()`.

| | Normal run | Hosted run |
|---|---|---|
| Model calls | llmcore's provider manager, with your configured keys | the `request_model` callback |
| Tools | llmcore's tool manager | advice: none. tools: the `request_tool` callback |
| Context | retrieved by the memory manager | the `context` argument only |
| Storage | episodes are recorded through the storage manager | nothing is written |
| `[agents]` configuration | applies | not read. Behaviour comes from the call's arguments and fixed defaults |
| Checking a proposed tool call | Darwin's validate step | llmcore checks only that the call names an offered tool and has JSON arguments. The host authorizes each call |
| Outcome | the agent's result | a small result object whose `status` says how the run ended |

The only configuration that changes a hosted run is `[grimoire]`, because it
decides the prompt text. For example, a `[grimoire] prompt_map` entry that
points `finalize_prompt` at another prompt changes that prompt's hash. The
descriptor (section 2) is how a host notices.

### Terms used in this guide

- **Host**: the application that calls the methods in this guide.
- **Run**: one call to `run_hosted_advice_engine` or `run_hosted_tool_engine`.
  Each run builds a new cognitive cycle. llmcore keeps nothing between runs.
- **Iteration**: one pass of the cognitive cycle (plan, think, act, observe,
  reflect).
- **Model request**: one prompt the engine hands to `request_model`.
- **Native tool call**: a structured tool call returned by the model API, as
  opposed to text that names a tool.
- **Effect**: one tool call performed by the host. Each has an **effect id**.
- **Tool position**: one unit of `max_tool_attempts`. Every tool call the
  engine admits uses one.
- **Descriptor**: the dict returned by a describe method.
- **Receipt**: the saved form of one model reply, used for replay.

### Imports

The hosted types are not re-exported from `llmcore` or from
`llmcore.agents.cognitive`. Import them from their modules:

```python
from llmcore import LLMCore
from llmcore.models import Message, Tool, ToolCall, ToolResult
from llmcore.agents.cognitive.hosted_advice import (
    AdviceModelRefused,
    AdviceModelReply,
    AdviceModelRequest,
    HostedAdviceResult,
)
from llmcore.agents.cognitive.hosted_tools import (
    HostedToolBudget,
    HostedToolDeferred,
    HostedToolLimit,
    HostedToolModelReply,
    HostedToolModelRequest,
    HostedToolRequest,
    HostedToolRunResult,
    hosted_effect_id,
)
from llmcore.agents.cognitive.hosted_replay import (
    HostedPhaseReceipt,
    HostedProposalRejection,
    HostedReplay,
)
```

The facade methods need an instance made by `await LLMCore.create()`. That
call works with no provider key. The outputs in this guide are standard
output. With no keys set, `LLMCore.create()` also logs one warning per
unconfigured provider on standard error; those lines are left out.

---

## 2. Describe: the descriptor

Before a run, ask llmcore what the engine is. Both describe methods are
synchronous and call no model.

```python
LLMCore.describe_hosted_advice_engine(self, engine: str) -> dict

LLMCore.describe_hosted_tool_engine(
    self,
    engine: str,
    *,
    replayable: bool = False,
    reflection_mode: str = "on_action",
    require_final_answer: bool = False,
    compact_context: bool = False,
    max_calls_per_reply: int = 1,
    history_limits: dict[str, int] | None = None,
    max_proposal_repairs: int = 0,
    compact_observation_actions: bool = False,
    finalize_on_tool_limit: bool = False,
    allow_host_handoff: bool = False,
    retry_history_iterations: int = 0,
    retry_excerpt_keep_tail: bool = False,
) -> dict
```

```python
import asyncio
import json

from llmcore import LLMCore


async def main():
    llm = await LLMCore.create()
    try:
        advice = llm.describe_hosted_advice_engine("darwin")
        tools = llm.describe_hosted_tool_engine(
            "darwin",
            replayable=True,
            require_final_answer=True,
            finalize_on_tool_limit=True,
        )
        print(json.dumps(advice, indent=2))
        print(json.dumps(tools, indent=2))
    finally:
        await llm.close()


asyncio.run(main())
```

Output:

```text
{
  "engine": "darwin",
  "protocol": "llmcore.hosted-darwin-advice.v1",
  "model_dispatch": "host",
  "context": "supplied_only",
  "tools": false,
  "recovery": "terminal_only",
  "prompt_hashes": {
    "planning_prompt": "5b183bfd564d9325",
    "thinking_prompt": "4a4101ccac0ee1fc",
    "reflection_prompt": "19714a9cab052750",
    "finalize_prompt": "ecbac0600bb490e2"
  }
}
{
  "engine": "darwin",
  "protocol": "llmcore.hosted-darwin-tools.v2",
  "model_dispatch": "host",
  "context": "supplied_only",
  "tools": "host_native",
  "recovery": "host_phase_replay",
  "prompt_hashes": {
    "planning_prompt": "5b183bfd564d9325",
    "native_thinking_prompt": "f796135ff70a7af1",
    "reflection_prompt": "19714a9cab052750",
    "finalize_prompt": "ecbac0600bb490e2"
  },
  "native_calls_per_reply": 1,
  "require_final_answer": true,
  "finalize_on_tool_limit": true
}
```

The hash values are those of the prompts bundled with llmcore 0.53.0. Yours
differ if `[grimoire]` overrides a prompt.

### Descriptor fields

| Key | Value | Meaning |
|---|---|---|
| `engine` | `"darwin"` | the engine |
| `protocol` | advice: `"llmcore.hosted-darwin-advice.v1"`. tools: `"llmcore.hosted-darwin-tools.v1"` to `".v4"` | names the callback contract. For tools the version follows the options: `v4` if `max_proposal_repairs > 0`, else `v3` if `max_calls_per_reply > 1`, else `v2` if `replayable`, else `v1` |
| `model_dispatch` | `"host"` | model requests go to `request_model` |
| `context` | `"supplied_only"` | the model is given the `context` argument and nothing retrieved |
| `tools` | advice: `false`. tools: `"host_native"` | whether the engine sends native tool calls to the host |
| `recovery` | `"terminal_only"` or `"host_phase_replay"` | `"terminal_only"`: a stopped run cannot be continued. `"host_phase_replay"`: it can (section 6). Only the tool engine described with `replayable=True` reports the second value |
| `prompt_hashes` | dict of prompt name to content hash | identity of each prompt the engine will use. The tool engine uses `native_thinking_prompt` where the advice engine uses `thinking_prompt` |
| `native_calls_per_reply` | int | tools only: the `max_calls_per_reply` option |
| `reflection_mode` | `"always"` or `"on_failure"` | tools only. Absent when the mode is `"on_action"` |
| `require_final_answer`, `compact_context`, `compact_observation_actions`, `finalize_on_tool_limit`, `allow_host_handoff` | `true` | tools only. Each is absent when the option is false |
| `history_limits` | dict | tools only. Absent when not given or empty |
| `max_proposal_repairs` | int | tools only. Absent when 0 |

### Why a host pins the descriptor

Keep the descriptor with the run's other inputs and pass it to the run method
unchanged. The run method builds the descriptor again from the prompts llmcore
has now and from the options you pass to the run. Then:

- If the two differ, the run returns status `engine_changed` at once. No model
  request is made. This check comes before the checks on the run's other
  arguments, so a stale descriptor is reported even when those are wrong.
- During the run each prompt's hash is checked again every time it is
  rendered. If one changed, the run stops with `engine_changed`.

So an llmcore upgrade or a `[grimoire]` override that changes a prompt cannot
silently change a run the host admitted earlier. For a replayable tool run the
descriptor is also part of what a replay must match (section 6).

After `engine_changed`, call the describe method again to get the current
descriptor. Receipts saved under the old descriptor do not replay under the
new one.

### Tool engine options

Each option below is given to `describe_hosted_tool_engine` and then, with the
same value, to `run_hosted_tool_engine`. `replayable` is the exception: the run
has no `replayable` argument and takes `replay=` instead.

| Option | Default | Effect | Requires |
|---|---|---|---|
| `replayable` | `False` | the run records receipts and can be continued (section 6). The run must then be given `replay=HostedReplay(...)` | |
| `reflection_mode` | `"on_action"` | when a reflect request is made. `"on_action"`: after each iteration in which the model proposed a tool call. `"on_failure"`: only after a tool call that failed. `"always"`: after every iteration that did not give an answer | |
| `require_final_answer` | `False` | `True`: the run goes on until the model writes an answer or a limit is reached. `False`: the run also stops, with no answer, once every plan step is marked complete or a reflection reports 100 % progress (status `engine_incomplete`) | |
| `compact_context` | `False` | shorter prompts. In think requests the tool list in the prompt text is replaced by one line that points at the attached tool definitions, and one system message is added. The history JSON drops token counts, cost and timings, and drops an observation's text when it only repeats the tool call and its result | |
| `compact_observation_actions` | `False` | applies to an iteration whose tool-call arguments were cut in the history (for example, a string argument over 1000 characters is cut). `compact_context` alone keeps that iteration's observation text whole. With this option the text is replaced by `action_description`, the tool call with its full arguments, and the repeated result is dropped | `compact_context=True` |
| `max_calls_per_reply` | `1` | most native tool calls accepted in one model reply (section 6, Batches) | `replayable=True` |
| `history_limits` | `None` | bounds on the history JSON in prompts. Keys, all optional, each a positive int: `iterations` (default 3) and `excerpt_chars` (default 3000) for think requests; `finalize_iterations` (default: the larger of 5 and `iterations`) and `finalize_excerpt_chars` (default: the larger of 4000 and `excerpt_chars`) for the finalize request | |
| `retry_history_iterations` | `0` | expose a shorter history projection to the host for an eligible phase. The optional `history_limits["retry_excerpt_chars"]` caps output excerpts in that projection, including when only one iteration remains | `replayable=True` when enabled |
| `retry_excerpt_keep_tail` | `False` | retain both ends of the already prepared tool result or observation within the excerpt limit when there is room. The descriptor pins the choice for replay | `retry_history_iterations > 0` and `history_limits["retry_excerpt_chars"]` |
| `max_proposal_repairs` | `0` | how many rejected tool proposals the run may send back to the model for correction (section 6, Proposal repairs) | `replayable=True` |
| `finalize_on_tool_limit` | `False` | when the last tool position is used, ask the model for a final report instead of another think request (section 7) | `replayable=True` |
| `allow_host_handoff` | `False` | at that same point, first ask the host whether it wants control back (section 7). The run must be given `request_handoff=` | `finalize_on_tool_limit=True` |

An option with the wrong type, or without what it requires, raises
`ValueError` (section 8).

With `require_final_answer=False` a run can end with status
`engine_incomplete` right after a successful tool call, before the model is
asked for an answer: a one-step plan is complete at that point. Pass `True`
when the host needs an answer.

Hosts preparing their own decision prompts can use
`llmcore.agents.cognitive.history_projection.clip_retry_history(rows, max_chars, keep_tail=True)`.
Pass disposable rows from the rendered history. The function clips result,
observation and expected-outcome text in place and reports whether it changed
anything. With enough room it keeps both ends of the text and marks the
omission. Native call positions, arguments, statuses and host receipt IDs
remain available. Hosted engine replay uses the original prefix projection.

---

## 3. The model requests a run makes

A run is a loop of iterations. In one iteration the engine makes at most one
plan request, then one think request, then at most one reflect request. In the
tool engine the host performs the proposed tool call, or batch of calls,
between think and reflect.

Each model request is complete in itself. It carries one or two system
messages and one user message. Together they hold the question, the context
and, after the first iteration, a JSON summary of recent iterations. Send
`request.messages` as they are. There is no conversation to keep: tool results
reach the model inside the next request's text, not as tool messages.

`request.operation` says which step is asking:

| `operation` | Made | Tools attached | What the engine reads from the reply |
|---|---|---|---|
| `"cognitive.plan"` | as `planning_mode` says (below) | none | numbered steps under a `PLAN:` line. Without them: any numbered list in the text, else one step equal to the question |
| `"cognitive.think"` | once per iteration | tool engine: the catalog, or the subset `select_tool_names` kept | tool engine: native tool calls. Both engines: `Final Answer:` followed by the answer. A reply with neither ends the iteration with nothing done |
| `"cognitive.reflect"` | tool engine: as `reflection_mode` says (section 2). Advice engine: only after the model wrote a tool action in text | none | a JSON object with `evaluation` (a non-empty string) and `progress` (a number from 0 to 100), and optionally `step_completed`, `plan_needs_update` and `updated_plan` (a list of steps). A reply that is not such an object is read as text: the engine looks for labelled lines (`PROGRESS: 75%`, `STEP_COMPLETED: yes`, `PLAN_UPDATE: yes`, `UPDATED PLAN:` with numbered steps) and otherwise estimates progress from the wording |
| `"cognitive.finalize"` | once, in place of the last iteration, or at the tool ceiling (section 7) | none | the answer |

The request carries no sampling settings. The host chooses temperature and the
rest.

Text from a think reply that has neither a tool call nor an answer is not
carried into later requests. The history holds each iteration's tool call,
its result, the observation and the reflection.

A reflect reply with `plan_needs_update` true and an `updated_plan` replaces
the plan directly. No plan request is made for it. This works at most 3 times
in a run. Later replacements are ignored.

`planning_mode` is an argument of both run methods and is not in the
descriptor:

| `planning_mode` | A plan request is made |
|---|---|
| `"complex_only"` (default) | in the first iteration, if llmcore's goal classifier rates the question `moderate` or `complex`. For other questions: only in an iteration that follows a failed tool call while there is no plan |
| `"first"`, `"always"` | in the first iteration only. The two values behave the same |
| `"on_failure"` | only in an iteration that follows a failed tool call |

In the advice engine "a failed tool call" means a tool action the model wrote
in text, which is always rejected (section 4).

A run makes at most one plan request unless `planning_mode` is `"on_failure"`.
The goal classifier is a heuristic and calls no model. For example, it rates
"Name the capital of France." `moderate` and "What is 2+2?" `simple`. Pass
`"on_failure"` to skip the plan request for a question that needs no plan.

---

## 4. Run the advice engine

```python
LLMCore.run_hosted_advice_engine(self, engine: str, **admission: Any) -> Any
```

The keyword arguments go to
`llmcore.agents.cognitive.hosted_advice.run_hosted_darwin_advice`. The facade
fills in `registry`, so do not pass it. All arguments are keyword-only.

```python
async def run_hosted_darwin_advice(
    *,
    registry: Any,
    descriptor: dict,
    question: str,
    context: str,
    provider: str,
    model: str,
    max_iterations: int,
    max_model_attempts: int,
    request_model: Callable[[AdviceModelRequest], Awaitable[AdviceModelReply]],
    planning_mode: str = "complex_only",
) -> HostedAdviceResult
```

| Argument | Meaning |
|---|---|
| `descriptor` | the dict from `describe_hosted_advice_engine("darwin")` |
| `question` | the task. A non-blank string |
| `context` | everything the model may use. A string; `""` is allowed |
| `provider`, `model` | non-blank labels for the route the host will call. llmcore calls nothing with them. They select model-card pricing for the cost limit in section 7 |
| `max_iterations` | iteration budget, an `int` of 1 or more. See section 7 for the values that are useful |
| `max_model_attempts` | most model requests the run may make, an `int` of 1 or more |
| `request_model` | the host's model callback, below |
| `planning_mode` | see section 3 |

### The `request_model` callback

```python
async def request_model(request: AdviceModelRequest) -> AdviceModelReply: ...
```

`AdviceModelRequest` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `operation` | `str` | one of the four values in section 3 |
| `messages` | `tuple[Message, ...]` | the prompt. Each `Message` has `role` (`"system"` or `"user"`) and `content` |

`AdviceModelReply` is a frozen dataclass:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `text` | `str` | required | the model's text. Must not be blank |
| `prompt_tokens` | `int` | `0` | input tokens the call used. 0 or more; `bool` is refused |
| `completion_tokens` | `int` | `0` | output tokens the call used. Same rule |

What the callback does decides what happens next:

| The callback | Result |
|---|---|
| returns a valid `AdviceModelReply` | the run continues |
| returns anything else, a blank `text`, or a bad token count | the run stops with status `invalid_model_reply` |
| raises `AdviceModelRefused(status)` | the run stops and `status` becomes the result's status. `status` must be a non-empty string other than `"returned"`, or the constructor raises `ValueError` |
| raises any other `Exception` | the run stops with status `host_dispatch_failed`. The exception is discarded: it is not logged and not re-raised, so log it in the callback |
| is a plain function, not `async` | `host_dispatch_failed`, after the function has been called once |
| raises `asyncio.CancelledError` or another non-`Exception` `BaseException` | it propagates out of the run method |

The engine never retries a model request. One failure ends the run.

The advice engine adds a system message to each think request that says the
run has no tools and that the answer goes after `Final Answer:`. If the model
writes a tool action in text anyway, nothing is executed. The action is
recorded as rejected, a reflect request follows, and the loop goes on.

### The result

`HostedAdviceResult` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `status` | `str` | `"returned"` when there is an answer. Otherwise why there is none (section 7) |
| `response` | `str` | the answer, or `""`. From a think reply it is the text after `Final Answer:`. From a finalize reply it is the whole reply text |
| `model_requests` | `int` | model requests the run started |

### Example

```python
import asyncio

from llmcore import LLMCore
from llmcore.agents.cognitive.hosted_advice import AdviceModelReply


async def request_model(request):
    """Stand-in for the host's model call.

    A real host sends request.messages to its own model here and returns
    the model's text and token counts.
    """
    print(request.operation, [message.role for message in request.messages])
    if request.operation == "cognitive.plan":
        return AdviceModelReply(
            "PLAN:\n1. Compare the two stores.\n2. Recommend one.", 180, 24
        )
    return AdviceModelReply(
        "Thought: 200 writes a day is a small load.\n"
        "Final Answer: Use SQLite. One file, atomic writes, and queries.",
        420,
        37,
    )


async def main():
    llm = await LLMCore.create()
    try:
        descriptor = llm.describe_hosted_advice_engine("darwin")
        result = await llm.run_hosted_advice_engine(
            "darwin",
            descriptor=descriptor,
            question="Should receipts go in SQLite or in flat JSON files?",
            context="The service writes about 200 receipts a day.",
            provider="host",
            model="host-model",
            max_iterations=3,
            max_model_attempts=4,
            request_model=request_model,
            planning_mode="first",
        )
        print(result.status)
        print(result.response)
        print(result.model_requests)
    finally:
        await llm.close()


asyncio.run(main())
```

Output:

```text
cognitive.plan ['system', 'user']
cognitive.think ['system', 'system', 'user']
returned
Use SQLite. One file, atomic writes, and queries.
2
```

---

## 5. Run the tool engine

```python
LLMCore.run_hosted_tool_engine(self, engine: str, **admission: Any) -> Any
```

The keyword arguments go to
`llmcore.agents.cognitive.hosted_tools.run_hosted_darwin_tools`. The facade
fills in `registry`. All arguments are keyword-only.

```python
async def run_hosted_darwin_tools(
    *,
    registry,
    descriptor: dict,
    run_id: str,
    question: str,
    context: str,
    provider: str,
    model: str,
    tools: Sequence[Tool],
    max_iterations: int,
    max_model_attempts: int,
    max_tool_attempts: int,
    request_model: Callable[
        [HostedToolModelRequest], Awaitable[HostedToolModelReply]
    ],
    request_tool: Callable[[HostedToolRequest], Awaitable[ToolResult]],
    planning_mode: str = "complex_only",
    replay: HostedReplay | None = None,
    reflection_mode: ReflectMode | str = ReflectMode.ON_ACTION,
    require_final_answer: bool = False,
    compact_context: bool = False,
    max_calls_per_reply: int = 1,
    history_limits: dict[str, int] | None = None,
    max_proposal_repairs: int = 0,
    compact_observation_actions: bool = False,
    finalize_on_tool_limit: bool = False,
    select_tool_names: Callable[
        [int, HostedToolBudget, tuple[str, ...]], tuple[str, ...]
    ] | None = None,
    allow_host_handoff: bool = False,
    request_handoff: Callable[[HostedToolLimit], Awaitable[bool]] | None = None,
    retry_history_iterations: int = 0,
    retry_excerpt_keep_tail: bool = False,
) -> HostedToolRunResult
```

| Argument | Meaning |
|---|---|
| `descriptor` | the dict from `describe_hosted_tool_engine("darwin", ...)`, made with the same options as this call |
| `run_id` | a UUID the host assigns to the run, in any form `uuid.UUID()` parses. llmcore uses its 32-character hex form in request ids and effect ids. Reuse a `run_id` only to replay that run |
| `question`, `context` | as for the advice engine |
| `provider`, `model` | non-blank labels, as for the advice engine. A replay must give the same ones |
| `tools` | the catalog: a list or tuple of `llmcore.models.Tool`. At least one. Names must match `[a-zA-Z0-9_-]+`, be unique, and not be `finish`, `final_answer` or `_hosted_native_batch`. `parameters` must be JSON-serializable |
| `max_iterations` | iteration budget, an `int` of 1 or more (section 7) |
| `max_model_attempts` | most model requests the run may start, an `int` of 1 or more. Replayed requests count |
| `max_tool_attempts` | number of tool positions, an `int` of 1 or more (section 7) |
| `request_model`, `request_tool` | the host's callbacks, below |
| `planning_mode` | see section 3 |
| `replay` | `None`, or a `HostedReplay` when the descriptor was made with `replayable=True` (section 6) |
| `reflection_mode`, `require_final_answer`, `compact_context`, `max_calls_per_reply`, `history_limits`, `max_proposal_repairs`, `compact_observation_actions`, `finalize_on_tool_limit`, `allow_host_handoff` | the options of section 2, with the values given to the describe method |
| `retry_history_iterations`, `retry_excerpt_keep_tail` | retry projection options with the values given to the describe method |
| `select_tool_names` | optional callback that narrows the tools offered in each think request, below |
| `request_handoff` | the handoff callback (section 7). Required when `allow_host_handoff=True`, refused otherwise |

### The `request_model` callback

```python
async def request_model(
    request: HostedToolModelRequest,
) -> HostedToolModelReply: ...
```

`HostedToolModelRequest` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `request_id` | `str` | `"<run hex>/model/<ordinal>"` |
| `operation` | `str` | one of the four values in section 3 |
| `ordinal` | `int` | position of this model request in the run, from 1 |
| `messages` | `tuple[Message, ...]` | the prompt, as copies |
| `tools` | `tuple[Tool, ...]` | the tool definitions to attach to this model call, in catalog order. Empty for plan, reflect and finalize requests |
| `input_sha256` | `str` or `None` | replayable runs: a SHA-256 over everything that defines this request (section 6). `None` otherwise |
| `repair_of` | `int` or `None` | the ordinal of the rejected request this one corrects (section 6). `None` otherwise |
| `budget` | `HostedToolBudget` | `tool_positions`: tool positions still free. `later_model_requests`: `max_model_attempts` minus this request's ordinal |

`HostedToolModelReply` is a frozen dataclass that extends `AdviceModelReply`:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `text` | `str` | required | the model's text. May be `""` when the reply has tool calls |
| `prompt_tokens`, `completion_tokens` | `int` | `0` | as in `AdviceModelReply` |
| `tool_calls` | `tuple[ToolCall, ...]` | `()` | the native tool calls the model returned. A tuple, not a list |
| `proposal_rejection` | `HostedProposalRejection` or `None` | `None` | the host's refusal of the model's proposal (section 6, Proposal repairs) |

Rules for a reply:

- Return a `HostedToolModelReply`. A plain `AdviceModelReply` is refused.
- Each `ToolCall` needs `id` (the model API's id for the call: non-blank and
  unique within the reply), `name` (one of `request.tools`) and `arguments` (a
  dict of finite JSON values).
- Tool calls are accepted in think requests only, at most
  `max_calls_per_reply` per reply.
- When a reply has tool calls, its text is not read as an answer.
- An answer is text that contains `Final Answer:`, in any letter case. In a
  replayable run the marker must start a line.
- The model must use native tool calls. A think reply that names a tool in
  text (`Action: ...`) stops the run with status `unadmitted_tool_call`. The
  one exception is the `finish_tool` case in section 7.

A reply that breaks a rule stops the run with one of the statuses in section
7, before any effect is requested. With proposal repairs on, a rejected tool
proposal is sent back to the model first (section 6). Raising from the
callback has the same results as in section 4.

### The `request_tool` callback

```python
async def request_tool(request: HostedToolRequest) -> ToolResult: ...
```

The engine calls it once for each tool call it admits. The host decides
whether the call may run, runs it, and reports the outcome.

`HostedToolRequest` is a frozen dataclass. The callback gets a copy, so
changing it changes nothing in the run.

| Field | Type | Meaning |
|---|---|---|
| `model_request_id` | `str` | the `request_id` of the model request whose reply proposed this call |
| `provider_call_id` | `str` | the `id` the model API gave the call |
| `call` | `ToolCall` | `call.name` and `call.arguments` as proposed. `call.id` is the **effect id** llmcore assigned: `"<run hex>/tool/<ordinal>"`, or `"<run hex>/tool/<ordinal>/<position>"` for a call in a batch |

`hosted_effect_id(model_request_id, position=1, *, batch=False)` returns the
same id from a model request id.

The effect id is new for every proposal in a run, even when the name and
arguments repeat an earlier call. In a replay the same proposal gets the same
effect id again. Key stored results by it.

| The callback | Result |
|---|---|
| returns `ToolResult(tool_call_id=request.call.id, content=...)` | the run continues and the model sees `content` in its next request |
| returns the same with `is_error=True` | the run continues and the model sees the failure. A reflect request follows in every `reflection_mode`, except at the tool ceiling with `finalize_on_tool_limit=True` (section 7). With `planning_mode="on_failure"` a plan request opens the next iteration |
| raises `HostedToolDeferred("approval_pending")` | the run stops with status `approval_pending` |
| raises `HostedToolDeferred("effect_unconfirmed")` | the run stops with status `effect_unconfirmed` |
| raises any other `Exception`, returns something that is not a `ToolResult`, returns a `tool_call_id` other than `request.call.id`, or is not `async` | the run stops with status `effect_unconfirmed`. An exception is discarded, as in section 4 |
| raises `asyncio.CancelledError` or another non-`Exception` `BaseException` | it propagates out of the run method |

`HostedToolDeferred` accepts only those two strings. Any other raises
`ValueError`. In every stopping case the result's `pending_effect` is the
request that did not settle. The engine never retries an effect.

### The `select_tool_names` callback

```python
def select_tool_names(
    ordinal: int,
    budget: HostedToolBudget,
    offered: tuple[str, ...],
) -> tuple[str, ...]: ...
```

Optional, and a plain function, not `async`. The engine calls it before each
think request that offers tools, with the request's ordinal, its budget and
the tool names on offer in catalog order. Return a tuple of distinct names
from `offered`. Those tools, in catalog order, become `request.tools`. An
empty tuple offers no tools.

- Returning anything else stops the run with status
  `unadmitted_tool_catalog`. Raising stops it with `host_dispatch_failed`. In
  both cases the model request is not made.
- It narrows `request.tools` only. Unless `compact_context=True`, the prompt
  text still lists every tool in the catalog.
- In a replay it is called again for saved requests and must make the same
  selection (section 6).

### The result

`HostedToolRunResult` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `status` | `str` | `"returned"` when there is an answer. Otherwise why there is none (section 7) |
| `response` | `str` | the answer, or `""` |
| `model_requests` | `int` | model requests the run started, replayed ones included |
| `tool_requests` | `int` | calls made to `request_tool` or, in a replay, `reconcile_effect`, whatever their outcome. Calls in a batch that were skipped are not counted |
| `termination_reason` | `str` or `None` | the cognitive cycle's own stop reason, when it set one (section 7) |
| `pending_effect` | `HostedToolRequest` or `None` | the effect that was deferred or unconfirmed |
| `host_handoff` | `HostedToolLimit` or `None` | set when the status is `host_handoff` (section 7) |

### Example

```python
import asyncio

from llmcore import LLMCore
from llmcore.agents.cognitive.hosted_tools import HostedToolModelReply
from llmcore.models import Tool, ToolCall, ToolResult

READ_FILE = Tool(
    name="read_file",
    description="Read one admitted file.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
)
FILES = {"version.txt": "0.53.0\n"}


async def request_model(request):
    """Stand-in for the host's model call.

    A real host sends request.messages and request.tools to its own model
    and returns the model's text and native tool calls.
    """
    print("model", request.request_id, request.operation)
    print("  offers", [tool.name for tool in request.tools], request.budget)
    if request.ordinal == 1:
        call = ToolCall(
            id="call_1", name="read_file", arguments={"path": "version.txt"}
        )
        return HostedToolModelReply("", 310, 18, (call,))
    return HostedToolModelReply(
        "Final Answer: version.txt contains 0.53.0.", 455, 12
    )


async def request_tool(request):
    """The host authorizes and performs the effect."""
    print("tool ", request.call.id, request.provider_call_id, request.call.name)
    path = request.call.arguments["path"]
    if path not in FILES:
        return ToolResult(
            tool_call_id=request.call.id,
            content=f"{path} is not admitted",
            is_error=True,
        )
    return ToolResult(tool_call_id=request.call.id, content=FILES[path])


async def main():
    llm = await LLMCore.create()
    try:
        policy = {"reflection_mode": "on_failure", "require_final_answer": True}
        descriptor = llm.describe_hosted_tool_engine("darwin", **policy)
        result = await llm.run_hosted_tool_engine(
            "darwin",
            descriptor=descriptor,
            run_id="6f1c2a3e-58d4-4b7a-9c0e-2d4f6a8b0c1e",  # str(uuid.uuid4())
            question="Read version.txt and report the version it contains.",
            context="Only version.txt is admitted.",
            provider="host",
            model="host-model",
            tools=[READ_FILE],
            max_iterations=4,
            max_model_attempts=8,
            max_tool_attempts=2,
            request_model=request_model,
            request_tool=request_tool,
            planning_mode="on_failure",
            **policy,
        )
        print(result.status, "|", result.response)
        print(result.model_requests, result.tool_requests)
        print(result.termination_reason)
    finally:
        await llm.close()


asyncio.run(main())
```

Output:

```text
model 6f1c2a3e58d44b7a9c0e2d4f6a8b0c1e/model/1 cognitive.think
  offers ['read_file'] HostedToolBudget(tool_positions=2, later_model_requests=7)
tool  6f1c2a3e58d44b7a9c0e2d4f6a8b0c1e/tool/1 call_1 read_file
model 6f1c2a3e58d44b7a9c0e2d4f6a8b0c1e/model/2 cognitive.think
  offers ['read_file'] HostedToolBudget(tool_positions=1, later_model_requests=6)
returned | version.txt contains 0.53.0.
2 1
final_answer_text
```

---

## 6. Replay

Replay lets a host stop a tool run and continue it later, in the same process
or another one, without asking the model again for replies it already gave.

### What is replayable

| | Replayable |
|---|---|
| An advice run | no. Its descriptor says `"recovery": "terminal_only"`. Start it again |
| A tool run described with `replayable=False` | no |
| Model replies of a tool run described with `replayable=True` | yes. llmcore hands each accepted reply to the host as a receipt. Given the receipts back, it builds every request again, checks that it is the same request, and uses the saved reply instead of calling `request_model` |
| Effects | llmcore keeps no tool results. For each effect a saved reply proposed, it calls the host's `reconcile_effect`, and the host returns the stored result or performs the effect now |
| The outcome | yes. A finished run replays to an equal `HostedToolRunResult` with no call to `request_model` or `request_tool` |

### How to use it

1. Describe with `replayable=True`.
2. On every call pass `replay=HostedReplay(record_model, receipts,
   reconcile_effect)`. On the first call `receipts` is empty.
3. In `record_model`, store the receipt durably before returning.
4. In `request_tool` and `reconcile_effect`, store each result under
   `request.call.id` before returning it.
5. To continue, call `run_hosted_tool_engine` again with the same arguments
   and all the receipts saved so far, in order.

`HostedReplay` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `record_model` | `async (HostedPhaseReceipt) -> None` | required. Called once for each live model reply the engine accepts, before any effect of that reply is requested, and once for each rejected proposal it sends back for correction. If it raises, the run stops with status `phase_receipt_unavailable` and the effect is not requested. Not called for replayed replies |
| `receipts` | `tuple[HostedPhaseReceipt, ...]`, default `()` | the saved receipts, in order, starting with the first. A tuple, not a list. No more than `max_model_attempts` |
| `reconcile_effect` | `async (HostedToolRequest) -> ToolResult`, default `None` | required when `receipts` is not empty. Called instead of `request_tool` for every effect a saved reply proposed. Same contract as `request_tool`, `HostedToolDeferred` included |
| `record_skipped` | `async (HostedToolRequest, str) -> None`, default `None` | required when `max_calls_per_reply > 1` (Batches, below) |
| `finish_batch` | async callable, default `None` | optional (Batches, below) |

`HostedPhaseReceipt` is a frozen pydantic model:

| Field | Type | Meaning |
|---|---|---|
| `request_id` | `str` | the model request it answers |
| `input_sha256` | `str` | the request's `input_sha256`, 64 hex characters |
| `operation` | `str` | the request's `operation` |
| `text` | `str` | the reply text in the recorded form below |
| `prompt_tokens`, `completion_tokens` | `int` | as the host reported them |
| `tool_calls` | `tuple[ToolCall, ...]` | the proposed calls, with their original ids |
| `proposal_rejection` | `HostedProposalRejection` or `None` | set when the receipt records a rejected proposal |

Save a receipt with `receipt.model_dump_json()` and load it with
`HostedPhaseReceipt.model_validate_json(text)`. The model is strict:
`HostedPhaseReceipt.model_validate(json.loads(text))` raises
`pydantic.ValidationError`, because JSON arrays arrive as lists where tuples
are required.

### What a receipt records

A replayable run does not keep the model's raw text. It reduces each reply to
a recorded form, uses that form itself, and puts it in the receipt. So the
live run and every replay read the same text.

| Request | Recorded `text` |
|---|---|
| plan | `PLAN:` and the numbered steps. Reasoning and risks are dropped |
| reflect | a JSON object with `progress`, `step_completed`, `plan_needs_update` and `updated_plan`. Its `evaluation` is always `"Recorded reflection"` |
| think, with tool calls | `""` |
| think, with `Final Answer:` at the start of a line | `Final Answer:` and what follows it. Text before the marker is dropped |
| think, with neither | `"No native action or final answer."` If the text has a line that starts with `Action:`, the run stops with status `unadmitted_tool_call` instead |
| finalize | the text after `Final Answer:`. Or the whole reply, if it starts with a Markdown heading `Final Answer` or `Final Report` (`#` to `######`, optionally followed by `: title`) and has a body. Any other reply stops the run with status `invalid_model_reply` |

A replayable run accepts an empty reply to a plan, think or reflect request
and records the form above: a one-step plan equal to the question, the "no
native action" text, or a reflection with an estimated progress figure. A run
that is not replayable stops with `invalid_model_reply` on any empty reply.

The engine adds a system message to a replayable run's finalize request that
asks for `Final Answer:` at the start.

### What a replay must match

`input_sha256` covers the descriptor, `run_id`, `question`, `context`,
`provider`, `model`, the tool catalog, `max_iterations`,
`max_model_attempts`, `max_tool_attempts`, `planning_mode`, and the request's
own operation, ordinal, messages and offered tools. Message ids and timestamps
are left out, and a replayable run keeps timings out of its prompts.

| If this differs from the original run | Result |
|---|---|
| a prompt in llmcore, or an option that does not match the descriptor passed | status `engine_changed`, before anything is replayed |
| the descriptor and its options, changed together | status `replay_changed` |
| `question`, `context`, `provider`, `model`, `tools`, `max_iterations`, `max_model_attempts`, `max_tool_attempts` or `planning_mode` | status `replay_changed` at the first request |
| what `select_tool_names` returns for a saved request | status `replay_changed` at that request |
| the `content` or `is_error` that `reconcile_effect` returns for an effect | status `replay_changed` at the next saved request. When no receipt follows the effect, the result is used as it is |
| `run_id`, a gap or wrong order in `receipts`, more receipts than `max_model_attempts`, or receipts without `reconcile_effect` | `ValueError` |
| the run reaches an answer before using every receipt | status `replay_changed` |

After `replay_changed` the receipts do not belong to these inputs. Either
restore the original inputs or start a new run with a new `run_id`.

### Example: stop for approval, continue, reopen

`settle` serves as both `request_tool` and `reconcile_effect`. It performs an
effect at most once and returns the stored result after that.

```python
import asyncio
import json

from llmcore import LLMCore
from llmcore.agents.cognitive.hosted_replay import (
    HostedPhaseReceipt,
    HostedReplay,
)
from llmcore.agents.cognitive.hosted_tools import (
    HostedToolDeferred,
    HostedToolModelReply,
)
from llmcore.models import Tool, ToolCall, ToolResult

WRITE_FILE = Tool(
    name="write_file",
    description="Replace the text of one admitted file.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
        "required": ["path", "text"],
    },
)

# A real host keeps these three in durable storage.
journal = []  # one JSON line per receipt, in order
ledger = {}  # effect id -> ToolResult JSON
approved = set()  # effect ids a person has approved
files = {"version.txt": "0.53.0\n"}


async def request_model(request):
    """Stand-in for the host's model call."""
    print("  live model request", request.ordinal, request.operation)
    if request.ordinal == 1:
        call = ToolCall(
            id="call_1",
            name="write_file",
            arguments={"path": "version.txt", "text": "0.54.0\n"},
        )
        return HostedToolModelReply("", 300, 20, (call,))
    return HostedToolModelReply(
        "Final Answer: version.txt now contains 0.54.0.", 420, 14
    )


async def record_model(receipt):
    journal.append(receipt.model_dump_json())


async def settle(request):
    """Perform an effect once. Later calls return the stored result."""
    effect_id = request.call.id
    if effect_id in ledger:
        return ToolResult.model_validate_json(ledger[effect_id])
    if effect_id not in approved:
        raise HostedToolDeferred("approval_pending")
    files[request.call.arguments["path"]] = request.call.arguments["text"]
    result = ToolResult(tool_call_id=effect_id, content="written")
    ledger[effect_id] = result.model_dump_json()
    print("  effect performed", effect_id)
    return result


async def main():
    llm = await LLMCore.create()
    try:
        policy = {"reflection_mode": "on_failure", "require_final_answer": True}
        descriptor = llm.describe_hosted_tool_engine(
            "darwin", replayable=True, **policy
        )

        async def run():
            receipts = tuple(
                HostedPhaseReceipt.model_validate_json(row) for row in journal
            )
            return await llm.run_hosted_tool_engine(
                "darwin",
                descriptor=descriptor,
                run_id="6f1c2a3e-58d4-4b7a-9c0e-2d4f6a8b0c1e",
                question="Set the version in version.txt to 0.54.0.",
                context="Only version.txt is admitted.",
                provider="host",
                model="host-model",
                tools=[WRITE_FILE],
                max_iterations=4,
                max_model_attempts=8,
                max_tool_attempts=2,
                request_model=request_model,
                request_tool=settle,
                planning_mode="on_failure",
                replay=HostedReplay(record_model, receipts, settle),
                **policy,
            )

        print("call 1")
        first = await run()
        print(" ", first.status, first.pending_effect.call.id)
        print("  receipts saved:", len(journal))

        approved.add(first.pending_effect.call.id)
        print("call 2, after approval")
        second = await run()
        print(" ", second.status, "|", second.response)
        print("  receipts saved:", len(journal))

        print("call 3, with the complete journal")
        third = await run()
        print("  same result:", third == second)
        print("  receipts saved:", len(journal))

        print(json.dumps(json.loads(journal[0]), indent=2))
    finally:
        await llm.close()


asyncio.run(main())
```

Output:

```text
call 1
  live model request 1 cognitive.think
  approval_pending 6f1c2a3e58d44b7a9c0e2d4f6a8b0c1e/tool/1
  receipts saved: 1
call 2, after approval
  effect performed 6f1c2a3e58d44b7a9c0e2d4f6a8b0c1e/tool/1
  live model request 2 cognitive.think
  returned | version.txt now contains 0.54.0.
  receipts saved: 2
call 3, with the complete journal
  same result: True
  receipts saved: 2
{
  "request_id": "6f1c2a3e58d44b7a9c0e2d4f6a8b0c1e/model/1",
  "input_sha256": "cec9180200b0938bb0f97cfdc960c37c966f5961d17e91c395b71e5ac8bfd9c6",
  "operation": "cognitive.think",
  "text": "",
  "prompt_tokens": 300,
  "completion_tokens": 20,
  "tool_calls": [
    {
      "id": "call_1",
      "name": "write_file",
      "arguments": {
        "path": "version.txt",
        "text": "0.54.0\n"
      }
    }
  ],
  "proposal_rejection": null
}
```

Call 2 made no model request for ordinal 1: that reply came from the receipt.
Call 3 made none at all.

### Batches

With `max_calls_per_reply` above 1, a think reply may carry several tool
calls. The `HostedReplay` must then have `record_skipped`.

- The calls get effect ids `"<run hex>/tool/<ordinal>/<position>"`, with
  positions from 1 in the order proposed.
- The engine requests them one at a time, in that order.
- After the first call whose result has `is_error=True`, the rest are not
  requested. For each of them the engine awaits `record_skipped(request,
  blocked_by)`, where `blocked_by` is the effect id of the failed call.
- If `finish_batch` is set, the engine then awaits `finish_batch(requests,
  results)` with two tuples of equal length. `results` holds a `ToolResult`
  for each requested call and `None` for each skipped one. It must return a
  tuple of the same shape: `None` stays `None`, and each `ToolResult` keeps
  its `tool_call_id` and `is_error`. It may change `content`.
- The model then sees each call with a status of `succeeded`, `failed` or
  `not_dispatched`.
- Every call in a batch uses one tool position, requested or not. While at
  least one position is left, a batch larger than the positions left is a
  rejected proposal with status `tool_attempt_limit` (Proposal repairs,
  below). With no position left, any proposal stops the run with that status.
- If `record_skipped` or `finish_batch` raises, or `finish_batch` returns the
  wrong shape, the run stops with status `effect_unconfirmed`.
  `pending_effect` is then the skipped request, or for `finish_batch` the last
  request of the batch.
- In a replay, `record_skipped` and `finish_batch` are called again for the
  same batch.

### Proposal repairs

A **rejected proposal** is a think reply refused before any of its effects is
requested. The engine rejects a proposal with one of these statuses:
`unsupported_tool_batch` (too many calls), `unadmitted_tool_call` (a tool not
offered, or a blank or repeated call id), `invalid_tool_arguments` (arguments
that are not finite JSON), `tool_attempt_limit` (a batch larger than the
positions left).

The host can reject one too. Its `request_model` returns a reply with empty
text, no tool calls and a `HostedProposalRejection`:

| Field | Type | Meaning |
|---|---|---|
| `status` | `str` | one of `invalid_model_reply`, `invalid_tool_arguments`, `unadmitted_tool_call`, `unsupported_tool_batch`, `tool_attempt_limit`, `redundant_read` |
| `detail` | `str` | one printable line of 1 to 2048 characters, with no line break. It is sent to the model and stored in the receipt |
| `allowed_tools` | `tuple[str, ...]`, default `()` | if not empty, the correction request offers only these tools. Each must be among the tools the rejected request offered |

`HostedProposalRejection` is a strict, frozen pydantic model. A wrong value
raises `pydantic.ValidationError` when it is built.

With `max_proposal_repairs=0`, a rejected proposal stops the run and the
rejection's status is the result's status. No receipt is saved for it. A
reply that carries a `proposal_rejection` is accepted in replayable runs
only.

With `max_proposal_repairs` above 0, a rejected proposal of a think request
that offered tools is sent back for correction:

1. The engine saves a receipt that holds the rejection, with empty `text` and
   no tool calls.
2. It makes a new think request. Its messages are those of the rejected
   request, with a paragraph added to the last one that says the proposal was
   rejected and ends with `detail`. Its `repair_of` is the rejected request's
   ordinal.
3. That request uses one of `max_model_attempts`. If none is left, the run
   stops with status `model_attempt_limit`.

The run stops with the rejection's status when `max_proposal_repairs`
corrections have been made in the run as a whole, when the same rejection
(same `status`, `detail` and `allowed_tools`) comes back for the same think
step, or when the rejected request offered no tools. An `allowed_tools` name
that the rejected request did not offer stops the run with status
`unadmitted_tool_catalog`.

---

## 7. How a run ends

A run method returns a result object in every case except the errors of
section 8. Read `status` first.

### Statuses

`returned` is the only status with an answer. With every other status
`response` is `""`. Effects requested earlier in the run have still happened:
check `tool_requests`.

Both engines:

| `status` | Trigger |
|---|---|
| `returned` | the model gave an answer. It is in `response` |
| `engine_changed` | the descriptor passed does not equal the one llmcore builds now, or a prompt changed during the run (section 2) |
| `engine_incomplete` | the cognitive cycle stopped with no answer. See the stop reasons below |
| `model_attempt_limit` | the cycle needed another model request after `max_model_attempts` were made |
| `host_dispatch_failed` | `request_model` raised an exception other than `AdviceModelRefused`, or is not `async`. Tool engine also: `select_tool_names` raised |
| the string given to `AdviceModelRefused` | `request_model` raised `AdviceModelRefused` |
| `invalid_model_reply` | `request_model` returned a reply of the wrong type, a bad token count, or blank text with no tool calls (replayable runs accept that for plan, think and reflect requests, section 6). Replayable runs also: a finalize reply with no `Final Answer:` or heading; a `proposal_rejection` together with text or tool calls |
| `route_changed`, `unsupported_model_request`, `tool_denied` | guards inside the engine: the cycle asked for another provider or model, asked for a streamed or unknown operation, or (advice) tried to execute a tool. They guard against faults in llmcore. No host input produced them in the tests behind this guide |

Tool engine only:

| `status` | Trigger |
|---|---|
| `approval_pending` | `request_tool` or `reconcile_effect` raised `HostedToolDeferred("approval_pending")`. `pending_effect` is set |
| `effect_unconfirmed` | the callback raised `HostedToolDeferred("effect_unconfirmed")` or another exception, or returned an unusable result (section 5). Also a failure in `record_skipped` or `finish_batch`. `pending_effect` is set |
| `unadmitted_tool_call` | the model proposed a tool that the request did not offer, gave a blank or repeated call id, proposed a call outside a think request, or named a tool in text instead of a native call |
| `unsupported_tool_batch` | a reply had more tool calls than `max_calls_per_reply` |
| `invalid_tool_arguments` | a call's arguments are not finite JSON |
| `redundant_read` | the host rejected the proposal with this status. The engine never produces it itself |
| `tool_attempt_limit` | the model proposed a call when no tool position was left, or a batch larger than the positions left (below). Also, with `finalize_on_tool_limit=True`, the finalize request at the tool ceiling could not be built |
| `unadmitted_tool_catalog` | `select_tool_names` returned something other than a tuple of distinct offered names, or a rejection's `allowed_tools` named a tool that was not offered |
| `phase_receipt_unavailable` | `record_model` raised. The reply's effects were not requested |
| `replay_changed` | a replay did not match its receipts (section 6) |
| `host_handoff` | `request_handoff` returned `True` (below). `host_handoff` is set |
| `host_handoff_unconfirmed` | `request_handoff` raised or returned something that is not a `bool` |

A host rejection (`HostedProposalRejection`, section 6) that is not sent back
for correction ends the run with the rejection's own status, which is one of
`invalid_model_reply`, `invalid_tool_arguments`, `unadmitted_tool_call`,
`unsupported_tool_batch`, `tool_attempt_limit` and `redundant_read`.

For `approval_pending` and `effect_unconfirmed` in a replayable run: settle
the effect, then call again with the receipts. `reconcile_effect` is asked for
that effect. In a run that is not replayable, start a new run.

### The tool ceiling

`max_tool_attempts` is the number of tool positions. Each tool call the engine
admits uses one, whether its effect succeeded, failed, was deferred or was
skipped in a batch. Every model request reports the positions left in
`request.budget.tool_positions`.

What happens once the last position is used depends on two options.

**Default.** The loop goes on. The next think request still offers the tools,
with `budget.tool_positions == 0`. If the model answers, the status is
`returned`. If it proposes another call, the run stops with status
`tool_attempt_limit`, no answer, and `termination_reason=None`.

**`finalize_on_tool_limit=True`.** When an iteration ends with no position
left and no answer, the engine skips that iteration's reflect request, makes
no further think request, and makes one finalize request. That request has no
tools, names `tool_attempt_limit` as its reason, and carries a system message
that tells the model to report from settled tool results and to name work that
remains. The reply must follow the finalize rule of section 6. The result then
has status `returned` and `termination_reason="tool_attempt_limit"`. If the
finalize request fails, the status is that failure (for example
`model_attempt_limit`), and `termination_reason` is still
`"tool_attempt_limit"`.

**`allow_host_handoff=True`.** Before that finalize request the engine awaits
`request_handoff(limit)`:

```python
async def request_handoff(limit: HostedToolLimit) -> bool: ...
```

| `HostedToolLimit` field | Type | Meaning |
|---|---|---|
| `model_request_id` | `str` | the model request whose proposal used the last position |
| `effect_ids` | `tuple[str, ...]` | the effect ids of that proposal |
| `later_model_requests` | `int` | `max_model_attempts` minus the model requests made so far |

Return `True` to take control: the run returns status `host_handoff` with the
same `HostedToolLimit` in `host_handoff`, and no finalize request is made.
Return `False` to let the finalize request go ahead. The return value must be
a `bool`. In a replay whose receipts already hold the finalize reply, the
callback is not called and the saved reply is used.

```python
import asyncio

from llmcore import LLMCore
from llmcore.agents.cognitive.hosted_replay import HostedReplay
from llmcore.agents.cognitive.hosted_tools import HostedToolModelReply
from llmcore.models import Tool, ToolCall, ToolResult

READ_FILE = Tool(
    name="read_file",
    description="Read one admitted file.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
)


async def request_model(request):
    """Stand-in for the host's model call."""
    print(
        "  model",
        request.ordinal,
        request.operation,
        [tool.name for tool in request.tools],
        request.budget.tool_positions,
    )
    if request.operation == "cognitive.finalize":
        return HostedToolModelReply(
            "Final Answer: version.txt contains 0.53.0. "
            "CHANGELOG.md was not read.",
            480,
            21,
        )
    call = ToolCall(
        id="call_1", name="read_file", arguments={"path": "version.txt"}
    )
    return HostedToolModelReply("", 310, 18, (call,))


async def request_tool(request):
    return ToolResult(tool_call_id=request.call.id, content="0.53.0\n")


async def record_model(receipt):
    pass  # a real host stores the receipt durably


async def main():
    llm = await LLMCore.create()
    try:
        common = {
            "run_id": "6f1c2a3e-58d4-4b7a-9c0e-2d4f6a8b0c1e",
            "question": "Report the version in version.txt and the latest "
            "entry in CHANGELOG.md.",
            "context": "version.txt and CHANGELOG.md are admitted.",
            "provider": "host",
            "model": "host-model",
            "tools": [READ_FILE],
            "max_iterations": 6,
            "max_model_attempts": 8,
            "max_tool_attempts": 1,
            "request_model": request_model,
            "request_tool": request_tool,
            "planning_mode": "on_failure",
        }

        print("finalize at the tool ceiling")
        policy = {
            "reflection_mode": "on_failure",
            "require_final_answer": True,
            "finalize_on_tool_limit": True,
        }
        result = await llm.run_hosted_tool_engine(
            "darwin",
            descriptor=llm.describe_hosted_tool_engine(
                "darwin", replayable=True, **policy
            ),
            replay=HostedReplay(record_model),
            **common,
            **policy,
        )
        print(" ", result.status, result.termination_reason)
        print(" ", result.response)

        print("hand control back to the host instead")

        async def request_handoff(limit):
            print("  handoff offered:", limit.effect_ids)
            print("  model requests left:", limit.later_model_requests)
            return True

        policy["allow_host_handoff"] = True
        result = await llm.run_hosted_tool_engine(
            "darwin",
            descriptor=llm.describe_hosted_tool_engine(
                "darwin", replayable=True, **policy
            ),
            replay=HostedReplay(record_model),
            request_handoff=request_handoff,
            **common,
            **policy,
        )
        print(" ", result.status, result.termination_reason)
        print(" ", result.host_handoff.model_request_id, repr(result.response))
    finally:
        await llm.close()


asyncio.run(main())
```

Output:

```text
finalize at the tool ceiling
  model 1 cognitive.think ['read_file'] 1
  model 2 cognitive.finalize [] 0
  returned tool_attempt_limit
  version.txt contains 0.53.0. CHANGELOG.md was not read.
hand control back to the host instead
  model 1 cognitive.think ['read_file'] 1
  handoff offered: ('6f1c2a3e58d44b7a9c0e2d4f6a8b0c1e/tool/1',)
  model requests left: 7
  host_handoff tool_attempt_limit
  6f1c2a3e58d44b7a9c0e2d4f6a8b0c1e/model/1 ''
```

The string `tool_attempt_limit` has three uses. Do not mix them up:

| Where | Meaning |
|---|---|
| `result.status` | the run stopped at the ceiling with no answer |
| `result.termination_reason` | the ceiling was reached with `finalize_on_tool_limit=True`. The status may still be `returned` |
| `HostedProposalRejection.status` | one proposal was rejected because it needs more positions than are left |

### Stop reasons

`HostedToolRunResult.termination_reason` is the value the cognitive cycle
stamped when it stopped, a member of
`llmcore.agents.cognitive.models.TerminationReason`. It adds detail to
`status`. The advice result has no such field.

| `termination_reason` | Trigger | `status` seen with it |
|---|---|---|
| `None` | the engine stopped the run before the cycle stamped a reason. Also: every plan step was marked complete with `require_final_answer=False` | any status but `returned` |
| `"final_answer_text"` | a think reply contained `Final Answer:` | `returned` |
| `"forced_finalize"` | the answer came from the finalize request made in place of the last iteration | `returned` |
| `"tool_attempt_limit"` | the tool ceiling was reached with `finalize_on_tool_limit=True` | `returned`, `host_handoff`, `host_handoff_unconfirmed`, `tool_attempt_limit`, or the failure of the finalize request |
| `"plan_complete"` | a reflection reported 100 % progress with `require_final_answer=False` | `engine_incomplete` |
| `"circuit_breaker"` | a built-in limit stopped the cycle (below). Also: `max_iterations=1` and the one iteration gave no answer | `engine_incomplete` |
| `"finish_tool"` | not replayable runs only: a think reply wrote `Action: finish` and `Action Input: {"answer": "..."}` as text. The answer is taken from it. With `reflection_mode` `"on_action"` or `"always"` one reflect request is still made before the run returns | `returned` |
| `"error"` | the finalize request made in place of the last iteration could not be built, for example because its prompt failed to render | `engine_incomplete` |

The other members of `TerminationReason` are `"synthesis_fallback"`,
`"update_stopped"`, `"human_approval_required"` and `"max_iterations"`. They
belong to paths the tool engine does not take: with `max_iterations` of 2 or
more the finalize request always replaces the last iteration, and the
validate step that can ask for human approval is off. A run that uses up its
iterations reports `"forced_finalize"` or `"circuit_breaker"`.

### Iterations and built-in limits

`max_iterations` counts iterations, not model requests.

- With `max_iterations` of 2 or more, the last iteration is replaced by one
  finalize request. The model gets at most `max_iterations - 1` think turns.
  Unless the run is replayable, the whole text of the finalize reply becomes
  `response`, including a `Final Answer:` prefix if the model writes one.
- With `max_iterations=1` there is one iteration and no finalize request. If
  it gives no answer, the status is `engine_incomplete`.

Four more limits come from Darwin's circuit breaker. A hosted run does not
read `[agents.circuit_breaker]`, so they cannot be changed. Each is checked at
the end of an iteration that gave no answer. Each ends the run with status
`engine_incomplete` and `termination_reason="circuit_breaker"`, and no
finalize request is made.

| Limit | Value | Consequence |
|---|---|---|
| Iterations | 15 | with `max_iterations` of 16 or more, the run ends after its 15th iteration. Use 15 or less to keep the finalize request |
| Iterations without progress | 5 in a row | the first iteration is not counted, so a run that never makes progress ends after its 6th iteration. Progress is a reflect reply that reports a completed step or progress at least 1 point higher. When no reflect request was made, progress is a tool call that succeeded. An iteration whose tool call failed is never progress, whatever the reflect reply says. Nor is an iteration with no tool call and no reflect request |
| Time | 1800 seconds | measured from the start of the run, time inside the callbacks included. It is checked only at the end of an iteration, so it does not interrupt a slow callback |
| Cost | 25 US dollars | computed from the token counts the host reports and the model card for `provider` and `model`. It applies only when llmcore has a card with pricing under those names |

The breaker also ends a run in which the cycle itself fails with the same
error in 3 iterations, for example a prompt that cannot be rendered. Failures
in host callbacks never reach it: they end the run at once with the statuses
above.

The advice engine has no tools, so a think turn that gives no answer is not
progress. A model that has not answered by its sixth think request ends the
run with `engine_incomplete`. For such a model the finalize request is
reached only with `max_iterations` from 2 to 6.

---

## 8. Errors raised

Failures inside the host's callbacks become statuses (section 7). The
exceptions below are raised to the caller instead. All of them mean the call
was wrong, and none of them is worth retrying unchanged.

Every method:

| Exception and message | Cause | What to do |
|---|---|---|
| `ValueError`: `Unknown hosted advice engine 'x'` or `Unknown hosted tool engine 'x'` | `engine` is not `"darwin"` | pass `"darwin"` |
| `ValueError`: `Hosted Darwin requires an active Grimoire prompt registry` | the `LLMCore` instance has no prompt registry, for example because it was made with `LLMCore()` and not `await LLMCore.create()` | create the instance with `await LLMCore.create()` |
| `ValueError`: `Hosted Darwin requires a content identity for <prompt name>` | the registry's active version of that prompt has no content hash. The prompts bundled with llmcore all have one | check the `[grimoire]` setting that replaces the named prompt |

`describe_hosted_tool_engine`, and `run_hosted_tool_engine` given the same
options:

| `ValueError` message | Cause |
|---|---|
| `'x' is not a valid ReflectMode` | `reflection_mode` is not `"always"`, `"on_action"` or `"on_failure"` |
| `The hosted completion policy requires a boolean` | `require_final_answer` is not a `bool` |
| `The hosted context policy requires a boolean` | `compact_context` is not a `bool` |
| `Compacting observation actions requires compact hosted context` | `compact_observation_actions` is not a `bool`, or is `True` without `compact_context=True` |
| `The hosted native call limit requires a positive integer` | `max_calls_per_reply` is not an `int` of 1 or more |
| `Hosted native batches require recorded replay` | `max_calls_per_reply > 1` without replay |
| `Hosted proposal repairs require a nonnegative integer limit` | `max_proposal_repairs` is not an `int` of 0 or more |
| `Hosted proposal repairs require recorded replay` | `max_proposal_repairs > 0` without replay |
| `Hosted tool limit finalization requires a boolean and recorded replay` | `finalize_on_tool_limit` is not a `bool`, or is `True` without replay |
| `Hosted handoff requires recorded tool limit finalization` | `allow_host_handoff` is not a `bool`, or is `True` without `finalize_on_tool_limit=True` |
| `Hosted history limits require known fields and positive integers` | `history_limits` is not a dict of the four known keys to positive ints |
| `Keeping the hosted retry tail requires a boolean and a retry excerpt limit` | `retry_excerpt_keep_tail` is not a bool, or it is enabled without `retry_excerpt_chars` |

Fix the options. "Without replay" means `replayable=False` in the describe
method and `replay=None` in the run method.

The run methods. These checks come after the descriptor check, so a call with
a stale descriptor returns `engine_changed` and does not raise them.

| Exception and message | Method | Cause |
|---|---|---|
| `ValueError`: `Hosted Darwin requires a question, direct route, callback, and positive limits` | both | `question`, `provider` or `model` is blank or not a string; `context` is not a string; `request_model` is not callable; `max_iterations` or `max_model_attempts` is not an `int` of 1 or more |
| `pydantic.ValidationError` (a `ValueError`) | both | `planning_mode` is not one of the four values in section 3 |
| `TypeError` | both | a required keyword argument is missing, an unknown one is given, or `registry` is passed through the facade. Python raises this when the call is made, before the descriptor check |
| `ValueError`: `The hosted tool selector must be callable` | tools | `select_tool_names` is neither `None` nor callable |
| `ValueError`: `Hosted handoff requires its admitted callback` | tools | `request_handoff` is given without `allow_host_handoff=True`, or is missing with it, or is not callable |
| `ValueError`: `Hosted Darwin tools require a host-assigned UUID` | tools | `run_id` is not a string that `uuid.UUID()` parses |
| `ValueError`: `Hosted Darwin replay requires a contiguous model prefix and effect reconciliation` | tools | `replay` is not a `HostedReplay`; `record_model` is not callable; `receipts` is not a tuple of `HostedPhaseReceipt` whose `request_id` values are `<run hex>/model/1`, `/2`, ... in order; there are more receipts than `max_model_attempts`; receipts are given without a callable `reconcile_effect`; `max_calls_per_reply > 1` without a callable `record_skipped`; `finish_batch` is set and not callable |
| `ValueError`: `Hosted Darwin requires unique native tool names outside its reserved action names` | tools | an item of `tools` is not a `Tool`, or its name is malformed, reserved or repeated (section 5) |
| `ValueError`: `Hosted Darwin tools require a catalog, callback and positive effect limit` | tools | `tools` is empty, `request_tool` is not callable, or `max_tool_attempts` is not an `int` of 1 or more |
| `ValueError` or `TypeError` from the `json` module | tools | a tool's `parameters` is not JSON-serializable: `ValueError` for `NaN` or infinity, `TypeError` for a type JSON does not have |

Constructors the host calls:

| Exception | Raised by | Cause |
|---|---|---|
| `ValueError`: `A refused advice request requires a failure status` | `AdviceModelRefused(status)` | `status` is not a non-empty string, or is `"returned"` |
| `ValueError`: `A deferred tool must be awaiting approval or reconciliation` | `HostedToolDeferred(status)` | `status` is neither `"approval_pending"` nor `"effect_unconfirmed"` |
| `pydantic.ValidationError` | `HostedProposalRejection(...)`, `HostedPhaseReceipt(...)` and their `model_validate*` methods | a field has the wrong type or value. Both models are strict and refuse unknown fields |

Passed through unchanged: `asyncio.CancelledError`, `KeyboardInterrupt` and
any other `BaseException` that is not an `Exception`, when a callback raises
it. In a replayable run, continue later from the receipts saved so far.

---

## 9. Limits and what the engines do not do

- **No model is called and no key is used.** llmcore never contacts a
  provider in a hosted run. `provider` and `model` are labels. llmcore does
  not check that the host used that route.
- **No streaming.** A model request is one buffered prompt and one reply.
- **No sampling settings.** The requests carry no temperature, token limit,
  tool choice or response format.
- **No memory, retrieval or storage.** The model sees `question`, `context`
  and the run's own tool results. Nothing is saved in llmcore: no session, no
  episode, no receipt, no tool result.
- **No `[agents]` configuration.** Planning, reflection and the limits come
  from the call's arguments and the fixed values in section 7.
- **No retries.** A failed model request or effect ends the run. Retrying and
  backing off belong to the host's callbacks.
- **No tool execution, sandbox or approval logic.** llmcore checks that a
  proposed call names an offered tool, has a usable id and has JSON
  arguments. It does not check the arguments against the tool's schema, judge
  risk, or look for repeated calls. Darwin's validate step, its deterministic
  guards and its redundant-call detector are off in the tool engine.
- **No text-format tools.** Only native tool calls are admitted. The
  `Action: finish` case in section 7 is the one exception, and replayable
  runs refuse it too.
- **No parallel effects.** Within a run the engine awaits one callback at a
  time. A batch is requested in order and stops at its first failure.
- **The advice engine has no tools and no replay.**
- **Replay does not make effects safe to repeat.** It tells the host, by
  effect id, which effect is being asked for again. Performing it once is the
  host's job.
- **A replayable run keeps no raw model text.** Reasoning, plan commentary and
  reflection commentary are dropped (section 6).
- **`returned` means the model wrote an answer.** It does not mean the answer
  is right or that the model verified it.
- **The result is small.** It has no plan, no history, no per-request record
  and no token or cost totals. Keep those in the host's callbacks.
- **One engine.** `"darwin"` is the only name accepted.
