# How to keep the documentation current

The documentation has two kinds of page. Generated pages are built from the
code and must never be edited by hand. Written pages are edited by hand and are
checked against the code by tests. This page says which is which and what to
run after a change. It applies equally to a person and to a coding agent.

## Which pages are generated

| Page | Built from | By |
|---|---|---|
| [reference/api.md](../reference/api.md) | `src/llmcore/api.py`, the subsystem managers, `models.py`, `exceptions.py`, `__init__.py` | `python -m tools.docgen` |
| [reference/providers.md](../reference/providers.md) | The registries in `providers/manager.py`, `search/manager.py`, `embedding/manager.py`, `storage/manager.py`; `pyproject.toml`; the packaged config | `python -m tools.docgen` |
| [reference/cli.md](../reference/cli.md) | The argument parser of every command | `python -m tools.docgen` |
| `docs/diagrams/*.svg` | `tools/diagrams/` | `python -m tools.diagrams` |

Each generated page starts with a comment saying so. Everything else under
`docs/`, and `README.md`, `AGENTS.md` and `llms.txt` at the top, is written by
hand.

## After changing code

```bash
python -m tools.docgen             # rebuild the reference pages
python -m pytest tests/docs -q     # run the documentation checks
```

Commit the regenerated pages with the code change that caused them.

| You changed | Also do |
|---|---|
| A public method of `LLMCore`, or its signature | Regenerate. If the method is new, add its name to the right group in `FACADE_GROUPS` in `tools/docgen/api.py`; a test fails until you do |
| A docstring's first paragraph | Regenerate: it is the summary shown in `api.md` |
| A provider registry, an alias, a key variable, an extra | Regenerate |
| A command-line option | Regenerate |
| A key in `default_config.toml` | Update its row in `docs/CONFIG_REFERENCE.md` and its entry in `tools/llmcore.confy-schema.json` |
| The behaviour a guide describes | Update the guide, and re-run its examples |

## After adding a page

1. Put usage guides in `docs/`, recipes in `docs/howto/`, reference material in
   `docs/reference/`.
2. Link it from [docs/README.md](../README.md), under the heading that matches
   its kind.
3. Add a line for it to `llms.txt` at the top of the repository.

Tests fail if step 2 or 3 is skipped.

## What the tests check

`tests/docs/` needs no network and no keys.

| Check | Catches |
|---|---|
| Generated pages match a fresh build | A reference page that was not regenerated, or was edited by hand |
| Every public `LLMCore` method is in `api.md` and filed under a task | A new method with no documentation |
| Every registered provider and console script is listed | A new provider or command missing from the reference |
| Relative links and same-page anchors resolve | A moved or renamed file, a renamed heading |
| Every page is linked from `docs/README.md` and listed in `llms.txt` | A page nobody can find |
| Every `llm.<method>(...)` in a Python block exists and accepts the keywords shown | An example that names a method or argument that does not exist |
| Every `from llmcore... import X` in a Python block resolves | A renamed or removed export |
| Every `LLMCORE_*` variable named in the docs or the packaged config sets a real key | A variable that is accepted and silently ignored |
| The diagrams match their source | A hand-edited or stale SVG |

The tests check that examples are consistent with the code. They do not run the
examples against a model, so behaviour still has to be verified by running it.

## Writing a page

- Write for a reader who has not seen the code: a person new to the project, or
  an agent with only this page in context.
- Give exact names: the function, the parameter, the config key, the
  environment variable, the exception class. "The retry setting" sends the
  reader searching; `[llmcore] provider_retry_max_attempts` does not.
- Show output that was really produced. Say which version it was run against.
- State limits and failure modes as plainly as features.
- Keep design history, plans and measurements out of this repository's `docs/`.
  It holds usage documentation only.
- Do not write machine-specific paths, real keys or account names.
