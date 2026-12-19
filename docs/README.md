# llmcore documentation

Everything written about using llmcore, grouped by what you need it for.

| If you want to | Start with |
|---|---|
| Learn the library from the beginning | The [manual](MANUAL.md) |
| Do one specific job | A [how-to guide](#how-to-guides) |
| Understand one subsystem in depth | A [guide](#guides) |
| Look up a name, a signature, a key or an option | The [reference](#reference) |
| Point a coding agent at the project | [For AI agents](#for-ai-agents) |

## Start here

| Page | What it is |
|---|---|
| [MANUAL.md](MANUAL.md) | Install, configure, chat, stream, keep sessions, call tools, count cost, handle errors. Every example was run live |
| [reference/cheatsheet.md](reference/cheatsheet.md) | The most-used calls on one page |
| [../README.md](../README.md) | Project overview: what llmcore covers, with short examples of each subsystem |

## How-to guides

Step-by-step recipes. The full list with descriptions is in
[howto/README.md](howto/README.md).

| Page | Job |
|---|---|
| [howto/fail_over_between_providers.md](howto/fail_over_between_providers.md) | Keep working when a vendor is rate limited, out of credit or down |
| [howto/debug_a_failing_call.md](howto/debug_a_failing_call.md) | Find out why a call failed or answered strangely |
| [howto/add_a_custom_model_card.md](howto/add_a_custom_model_card.md) | Describe a model llmcore has no card for, or change its price |
| [howto/add_a_provider.md](howto/add_a_provider.md) | Add a new vendor to llmcore, in every place that must know about it |
| [howto/refresh_model_cards.md](howto/refresh_model_cards.md) | Update the shipped models and prices with `cardctl` |
| [howto/keep_the_docs_current.md](howto/keep_the_docs_current.md) | Regenerate the reference and pass the documentation checks |

## Guides

Each guide explains one subsystem: what it is for, how to set it up, each
feature with an example, the errors it raises, and its limits.

### Core

| Page | Covers |
|---|---|
| [USAGE_chat_with_usage.md](USAGE_chat_with_usage.md) | `chat_with_usage()`: token counts per call |
| [model_cards.md](model_cards.md) | Model cards: the schema, where cards live, the registry API, `cardctl` |
| [Routing_usage.md](Routing_usage.md) | Targets, failover pools, lanes, cascades, prompt transforms, proxy mode |
| [Search_providers_usage.md](Search_providers_usage.md) | Web and scholarly search: Bright Data, Serper, SerpApi, Semantic Scholar, SearXNG |
| [Research_usage.md](Research_usage.md) | `llmcore.research`: collect sources under a fetch policy, verify quotations, check claims |
| [External_RAG_integration_guide.md](External_RAG_integration_guide.md) | Using your own retrieval engine with llmcore as the model backend |
| [SEMANTISCAN_CONFIG_GUIDE.md](SEMANTISCAN_CONFIG_GUIDE.md) | The `[semantiscan]` configuration section |

### Agents

| Page | Covers |
|---|---|
| [Agentic_System_Guide.md](Agentic_System_Guide.md) | The Darwin agent system: cognitive cycle, personas, sandboxing, human approval, observability |
| [Hosted_engines_usage.md](Hosted_engines_usage.md) | Hosted engines: Darwin's loop driven by your application, which makes every model and tool call |

### Running models yourself

| Page | Covers |
|---|---|
| [Local_servers_usage.md](Local_servers_usage.md) | vLLM, llama.cpp and Ollama: setup, context length, token counting, tools, reasoning budgets |
| [Runtimes_usage.md](Runtimes_usage.md) | `llm.runtimes`: rent GPU compute, serve an open-weights model, attach it as a provider |

### Providers

Providers that need more than a config section have their own guide. For the
others, the [providers reference](reference/providers.md) and the
[configuration reference](CONFIG_REFERENCE.md) are complete.

| Page | Provider | Kind |
|---|---|---|
| [OpenAI_provider_usage.md](OpenAI_provider_usage.md) | OpenAI | Chat, media, typed SDK access, REST operations and webhooks |
| [CommandCode_provider_usage.md](CommandCode_provider_usage.md) | Command Code | 110+ chat models behind one key, over three wire formats |
| [Friendli_provider_usage.md](Friendli_provider_usage.md) | FriendliAI | Chat: serverless, dedicated and container endpoints |
| [GpuAI_provider_usage.md](GpuAI_provider_usage.md) | gpu.ai | Chat and embeddings |
| [TypeSafe_provider_usage.md](TypeSafe_provider_usage.md) | TypeSafe.ai | Typed judgments: yes/no, choice, score |
| [Deepgram_provider_usage.md](Deepgram_provider_usage.md) | Deepgram | Speech to text, text to speech, voice agent |
| [ElevenLabs_provider_usage.md](ElevenLabs_provider_usage.md) | ElevenLabs | Speech, sound effects, music, voice design |
| [Fal_provider_usage.md](Fal_provider_usage.md) | fal | Image, video and audio generation |
| [Replicate_provider_usage.md](Replicate_provider_usage.md) | Replicate | Image, video and audio generation |
| [HuggingFace_media_usage.md](HuggingFace_media_usage.md) | Hugging Face | The media half of the `huggingface` provider |

## Reference

For looking things up. The first three pages are generated from the code and
checked by tests, so they match the version you have checked out.

| Page | Contains | Maintained |
|---|---|---|
| [reference/api.md](reference/api.md) | Every public method of `LLMCore`, the subsystem objects, the provider interface, data models, exceptions, exports | Generated |
| [reference/providers.md](reference/providers.md) | Every provider name: aliases, class, key variables, pip extra, default model, media capabilities. Search providers, embedding models, storage backends | Generated |
| [reference/cli.md](reference/cli.md) | Every command, argument and option | Generated |
| [reference/cheatsheet.md](reference/cheatsheet.md) | The most-used calls on one page | By hand |
| [CONFIG_REFERENCE.md](CONFIG_REFERENCE.md) | Every configuration key: type, default, meaning | By hand |
| [model_cards.md](model_cards.md) | The model card schema, field by field | By hand |

## For AI agents

| File | Purpose |
|---|---|
| [../llms.txt](../llms.txt) | A plain list of every documentation page with a one-line description, for a tool that needs to choose what to read |
| [../AGENTS.md](../AGENTS.md) | Instructions for an agent changing this repository: layout, commands, rules, checks to run |
| [reference/cheatsheet.md](reference/cheatsheet.md) | The smallest page that is enough to write correct calling code |
| [reference/api.md](reference/api.md) | Exact signatures. Read the relevant section before writing a call; do not guess a parameter name |

## Contributing to the docs

| Page | Covers |
|---|---|
| [howto/keep_the_docs_current.md](howto/keep_the_docs_current.md) | Which pages are generated, what to run after a change, what the tests check |
| [Diagrams_usage.md](Diagrams_usage.md) | The diagrams are generated too: how to change and rebuild them |
| [examples/README.md](examples/README.md) | Data files that accompany the guides |
