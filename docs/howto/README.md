# How-to guides

Each page here does one job from start to finish, with the commands to run and
the result to expect. For learning the library in order, read the
[manual](../MANUAL.md) instead. For a lookup, use the
[reference](../README.md#reference).

## Using llmcore

| To | Read |
|---|---|
| Keep working when a vendor is rate limited, out of credit or down | [Fail over between providers](fail_over_between_providers.md) |
| Find out why a call failed or answered strangely | [Debug a failing call](debug_a_failing_call.md) |
| Teach llmcore about a model it has no card for, or change a price | [Add a custom model card](add_a_custom_model_card.md) |

These jobs are covered step by step in the manual:

| To | Read |
|---|---|
| Make a first call | [Manual, section 3](../MANUAL.md#3-first-call) |
| Set options from a file, the environment or code | [Manual, section 4](../MANUAL.md#4-configuration) |
| Stream a reply | [Manual, section 6](../MANUAL.md#6-chat-options-and-streaming) |
| Keep a conversation | [Manual, section 7](../MANUAL.md#7-sessions) |
| Count tokens and price a call | [Manual, section 8](../MANUAL.md#8-tokens-and-cost) |
| Let the model call your functions | [Manual, section 9](../MANUAL.md#9-tools) |
| Get JSON that matches a schema | [Manual, section 10](../MANUAL.md#10-structured-output) |

## Working on llmcore

| To | Read |
|---|---|
| Add a new vendor | [Add a provider](add_a_provider.md) |
| Update models and prices after a vendor changes them | [Refresh model cards](refresh_model_cards.md) |
| Regenerate the reference and pass the documentation checks | [Keep the docs current](keep_the_docs_current.md) |
