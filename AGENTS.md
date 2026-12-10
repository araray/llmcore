# AGENTS.md

Instructions for an AI coding agent working in this repository. A person new to
the project can use it the same way.

## What this is

llmcore is an async Python library that puts 25 model providers behind one
interface (`LLMCore.chat()`), with sessions, model cards, routing, generative
media, web search, RAG, agents and remote GPU runtimes as optional subsystems.
It is a library: there is no server to start. Python 3.11 or later.

## If you are writing code that *uses* llmcore

Read these, in this order, and stop when you have enough:

1. `docs/reference/cheatsheet.md`: the common calls on one page.
2. `docs/MANUAL.md`: the same ground with explanations and real output.
3. `docs/reference/api.md`: every public signature. Look up a call here before
   you write it. Do not guess a method or parameter name.
4. `llms.txt`: one line per documentation page, to find the guide for a
   subsystem.

Four facts that prevent most wrong code:

- Create the object with `await LLMCore.create(...)`, never `LLMCore()`.
- `chat()` returns a string. With `stream=True` it returns an async generator,
  and the call is still awaited: `async for piece in await llm.chat(..., stream=True)`.
- Tool calls are not in the returned string. Read them with
  `llm.get_provider(name).extract_tool_calls(llm.get_last_raw_response(session_id))`.
- A keyword argument the provider does not support raises `ValueError` before
  any request is sent. `get_supported_parameters(model)` lists what is accepted.

## Layout

| Path | Contents |
|---|---|
| `src/llmcore/api.py` | `LLMCore`, the facade. Most user-facing behaviour starts here |
| `src/llmcore/providers/` | One module per provider; `manager.py` holds the registry (`PROVIDER_MAP`) |
| `src/llmcore/config/default_config.toml` | Every setting with its default and a comment. The source of truth for configuration |
| `src/llmcore/model_cards/` | The card schema, the registry, and the shipped cards in `default_cards/<provider>/` |
| `src/llmcore/{media,routing,runtimes,search,research,agents,storage,embedding}/` | The subsystems |
| `tools/cardctl/` | Generates the shipped model cards from vendors' live catalogs |
| `tools/docgen/` | Generates `docs/reference/{api,providers,cli}.md` from the code |
| `tools/diagrams/` | Generates `docs/diagrams/*.svg` |
| `tests/` | Mirrors `src/llmcore/`; `tests/integration/` calls real services |
| `docs/` | Usage documentation. `docs/README.md` is the index |

## Setup and commands

```bash
# confy and grimoire come from GitHub; the PyPI packages with those names
# are other projects. Skip these two lines if they are already installed.
pip install "confy @ git+https://github.com/araray/confy.git@v0.4.3"
pip install "grimoire @ git+https://github.com/araray/grimoire.git@v0.4.0"
pip install -e ".[dev,all]"

# The tests CI runs (no network, no keys, no services)
python -m pytest tests \
  --ignore=tests/integration --ignore=tests/adhoc_checks \
  -m "not slow and not integration and not docker and not vm and not sandbox and not requires_postgres and not requires_pgvector and not requires_ollama" \
  -q

# One area while you work
python -m pytest tests/providers/test_openai_provider.py -q

# The lint gate CI enforces (C901 is the complexity ceiling in pyproject.toml)
ruff check src/ tests/ --select E9,F63,F7,C901

# Documentation: regenerate, then check
python -m tools.docgen
python -m pytest tests/docs -q

# Model cards: coverage audit (needs no key)
python -m tools.cardctl doctor
```

CI runs the tests on Python 3.11 and 3.12. Do not use syntax or standard-library
features newer than 3.11.

## Rules

**Verify against the code, not against memory.** Model names, parameter names,
vendor limits and prices change. Before stating one, find it: in the source, in
a model card, or by calling the API. Before fixing a bug, reproduce it.

**Tests come with the change.** Unit tests use mocked HTTP (`respx`) and must
pass with no vendor key in the environment: clear the vendor's variables with
`monkeypatch.delenv` so a test cannot pass only on a machine that has a key.
Tests that call a real service go in `tests/integration/`, are marked
`pytest.mark.integration`, and skip when the key is absent.

**Documentation comes with the change.**

- `docs/reference/api.md`, `providers.md` and `cli.md` are generated. Never edit
  them. Run `python -m tools.docgen` after changing a public signature, a
  registry or a command-line option, and commit the result.
- A new public `LLMCore` method must be added to a group in `FACADE_GROUPS` in
  `tools/docgen/api.py`.
- A new or changed config key needs its comment in `default_config.toml`, its
  row in `docs/CONFIG_REFERENCE.md` and its entry in
  `tools/llmcore.confy-schema.json`.
- A new page must be linked from `docs/README.md` and listed in `llms.txt`.
- Examples in the docs must have been run. Show real output.
- `docs/` holds usage documentation only: no design history, plans or
  machine-specific paths.
- `tests/docs/` enforces most of this. Details:
  `docs/howto/keep_the_docs_current.md`.

**Providers.** Adding one touches nine places. Follow
`docs/howto/add_a_provider.md` step by step and finish with
`python -m tools.cardctl doctor`.

**Model cards.** The files under `default_cards/` are generated by `cardctl`.
To change one, change the adapter or the overlay in
`tools/cardctl/enrichments/<provider>.toml` and regenerate; see
`docs/howto/refresh_model_cards.md`. Prices come from the vendor's own pricing
page, never from a third-party list.

**Secrets.** Never write a key, token or account identifier into code, tests,
docs, logs or commit messages. Never print one. Read credentials from the
environment.

**Errors.** Raise the specific class from `llmcore.exceptions`. A provider error
is a `ProviderError` with `status_code` and `retryable` set from what the
vendor's response means; routing and retries act on those fields.

**Scope.** Keep a change to what was asked. Do not reformat files you did not
otherwise change. Do not add a dependency without saying so; a new provider
dependency goes in its own extra in `pyproject.toml`.

## Before you say the work is done

```bash
ruff check src/ tests/ --select E9,F63,F7,C901
python -m tools.docgen --check
python -m pytest tests/docs -q
python -m pytest <the tests for what you changed> -q
```

Then run the CI test command above. Report what you ran and what it printed. If
a test fails and your change did not cause it, say so and show the failure;
do not hide it and do not "fix" it by weakening the test.
