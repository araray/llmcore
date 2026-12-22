# How to refresh the shipped model cards

The cards under `src/llmcore/model_cards/default_cards/` are generated from each
vendor's live model catalog by `cardctl`, a tool in this repository. Refresh
them when a vendor adds or retires models or changes prices. Run every command
from the root of a checkout. All options are in the
[command-line reference](../reference/cli.md#python--m-toolscardctl).

Live catalog commands use the vendor's key from the environment (for example
`OPENAI_API_KEY`), or `--api-key`. Schema and wheel checks run offline.

## The usual sequence

```bash
python -m tools.cardctl doctor                       # 1. is anything missing?
python -m tools.cardctl diff openai                  # 2. what changed at the vendor? (read-only)
python -m tools.cardctl generate openai --dry-run    # 3. what would be written?
python -m tools.cardctl generate openai              # 4. write
python -m tools.cardctl cleanup openai --remove-unlisted          # 5. what would be removed?
python -m tools.cardctl cleanup openai --remove-unlisted --write  # 6. remove it
python -m tools.cardctl validate openai              # 7. schema check
python -m pytest tests/model_cards tests/tools -q    # 8. the tests that read the cards
```

What each step is for:

| Step | Command | Notes |
|---|---|---|
| 1 | `doctor` | Lists providers with no adapter (an error), adapters with no cards, and keys that are not set. Run it first; it needs no key |
| 2 | `diff <provider>` | Compares the cards on disk with the live catalog and writes nothing. `--format json` for a machine-readable result |
| 3–4 | `generate <provider>` | Creates and updates cards. `--all` does every provider. `--include-deprecated` keeps models the vendor marks deprecated |
| 5–6 | `cleanup <provider>` | Deletes nothing without `--write`. `--remove-unlisted` targets cards the vendor no longer lists; `--remove-invalid` targets cards that fail the schema |
| 7 | `validate [provider]` | With no provider, checks every card |

## Check the wheel before installing

Build the preview wheel in a fresh checkout or source export. A reused build
directory can carry cards that were removed from the source tree into a new
wheel. Compare the resulting wheel with the source directory that built it.

```bash
python -m tools.cardctl check-wheel dist/namandu_llmcore-0.57.0-py3-none-any.whl
```

The check compares file names and bytes, including the catalog manifest. An
extra, missing, duplicate or changed file returns exit code 1 and identifies
the path. The command reads the wheel archive directly.

## What `generate` will not touch

Each card has a `source` field:

| `source` | Meaning | `generate` | `cleanup --remove-unlisted` |
|---|---|---|---|
| `generated` | Written by `cardctl` | Rewrites it | Removes it if the vendor no longer lists the model |
| `builtin` | Written by hand | Leaves it alone unless `--force` is given | Never removes it |

So a hand-corrected card survives a refresh, and a hand-written card must be
retired by hand.

## Data the vendor's API does not return

Catalog endpoints rarely return prices. That data lives in an overlay file per
provider, `tools/cardctl/enrichments/<provider>.toml`, which `generate` merges
into each card. `generate` never modifies the overlay.

```toml
# tools/cardctl/enrichments/acme.toml
# Source: the vendor's pricing page. Last updated: 2026-12-08

[pricing]
# USD per million tokens
"acme-large"   = { input = 2.0, output = 10.0, cached_input = 0.2, cache_write = 2.5 }
"acme-small"   = { input = 0.1, output = 0.5 }

[architecture]
"acme-" = { family = "acme", type = "transformer" }

[overrides]
"acme-large" = { display_name = "Acme Large", tags = ["flagship"] }

[provider_extension."acme-small"]
note = "Rate limited to 60 requests per minute."

[exclude]
patterns = ["acme-internal-"]
```

How a model id is matched to an entry differs by table, on purpose:

| Table | Match | Why |
|---|---|---|
| `[pricing]` | The exact id, or the id followed by a snapshot suffix (`-20250514`, `-2025-05-14`, `-001`) | A prefix match once gave a text-to-speech model the price of the chat model whose name it started with |
| `[architecture]`, `[overrides]`, `[provider_extension]` | The exact id, otherwise the longest key the id starts with | These describe families |
| `[exclude]` | Any id starting with a pattern | Keeps a model out of the cards entirely |

Take prices from the vendor's own pricing page, and write the date in the
file's header.

## Check the result

```bash
git status --short src/llmcore/model_cards/default_cards/openai | head
python -m tools.cardctl stats
```

Read the diff before committing. Things worth a second look: a context window
that dropped to a round default such as `128000`, a card whose capability flags
are all false, and a price that changed by a large factor. Each usually means
the vendor's catalog omitted a field, not that the model changed.

## Providers without a catalog

`fal`, `replicate` and `higgsfield` have no endpoint that lists models with
their properties. Their adapters carry a curated list of the models llmcore
calls by default, and every card they write is tagged `curated`. See
[model_cards.md](../model_cards.md#adapters-for-providers-with-no-catalog-endpoint).

No cards are shipped for `vllm`: a vLLM server serves whatever it was started
with, so there is no catalog to generate from. Its adapter needs a server
address, and the `cardctl` command line has no option to give one (the error
message names a `--base-url` option that does not exist), so
`cardctl generate vllm` reports an error and writes nothing. llmcore reads a vLLM model's
context window from the server at run time instead; see
[Local_servers_usage.md](../Local_servers_usage.md).

## Related

- [model_cards.md](../model_cards.md): the card schema and the registry API.
- [Add a custom model card](add_a_custom_model_card.md): for a model only you
  use, without touching the shipped cards.
