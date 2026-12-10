# How to add a model card of your own

Use this when llmcore has no card for a model you run (a local model, a
fine-tune, a model released yesterday) or when you want different numbers from
the shipped card, for example a negotiated price. Your card lives in your home
directory; nothing in the package changes.

Verified with llmcore 0.53.0 on 2026-12-08.

## 1. Write the file

The path is `~/.config/llmcore/model_cards/<provider>/<any-name>.json`. The
`<provider>` directory is the name used in `[providers.<name>]`.

```json
{
  "model_id": "my-custom-model",
  "display_name": "My Custom Model",
  "provider": "ollama",
  "model_type": "chat",
  "context": {
    "max_input_tokens": 32768,
    "max_output_tokens": 4096
  },
  "capabilities": {
    "streaming": true,
    "tools": false,
    "vision": false
  },
  "pricing": {
    "per_million_tokens": { "input": 0.1, "output": 0.2 }
  }
}
```

Three fields are required: `model_id`, `provider` and `model_type`. `context`
is optional, but without it llmcore does not know the model's window; when it
is present, `max_input_tokens` is required. `model_id` must be the exact string
you pass as `model_name`. Leave `pricing` out for a model that costs nothing per
token. Every field is described in the
[schema reference](../model_cards.md#schema-reference).

## 2. Check that llmcore sees it

Cards are read once per process, the first time any card is looked up, so
start a new process after adding or changing a file:

```python
card = llm.get_model_card("ollama", "my-custom-model")
card.source                                               # 'user'
llm.get_model_context_length("ollama", "my-custom-model") # 32768
llm.get_model_pricing("ollama", "my-custom-model")
# {'currency': 'USD', 'batch_discount_percent': None, 'input': 0.1,
#  'output': 0.2, 'cached_input': None, 'reasoning_output': None}
llm.estimate_cost("ollama", "my-custom-model", 1000, 1000).total_cost
# 0.00030000000000000003
```

`source` is `'user'` for a card from your directory and `'builtin'` for a
shipped one. If `get_model_card` returns `None`, the file
failed to load: set `[llmcore] log_level = "DEBUG"` and look for the validation
message, or see
[Validation and troubleshooting](../model_cards.md#validation--troubleshooting).

## 3. Override a shipped card

Give your card the same `provider` and `model_id` as the shipped one. Yours
wins. Only the fields in your file are used: it replaces the shipped card, it
does not patch it, so a file with only a new context window has no price. Copy
the shipped card and edit the copy:

```bash
mkdir -p ~/.config/llmcore/model_cards/openai
python - <<'EOF'
import json, pathlib
from llmcore import get_model_card
card = get_model_card("openai", "gpt-5.4-mini")
path = pathlib.Path.home() / ".config/llmcore/model_cards/openai/gpt-5.4-mini.json"
path.write_text(card.model_dump_json(indent=2, exclude_none=True))
print(path)
EOF
```

## Keeping cards somewhere else

```toml
[model_cards]
user_cards_path = "/srv/llmcore/model_cards"
```

or `LLMCORE_MODEL_CARDS__USER_CARDS_PATH` in the environment.

## From code, without a file

```python
from llmcore.model_cards.schema import ModelCard

card = ModelCard.model_validate({...})     # the same structure as the JSON
path = llm.save_model_card(card)           # writes it to the user directory, returns the path
```

## Related

- [model_cards.md](../model_cards.md): the full guide, with five complete
  examples.
- [Refresh model cards](refresh_model_cards.md): for the shipped cards.
