---
id: llmcore/cognitive/think_native
name: Hosted native tool decision
version: 1.0.0
tags: [llmcore.builtin, cognitive, think, hosted]
description: Choose a single native function call or complete the task from the admitted evidence.
variables:
  goal:
    type: multiline
    required: true
  current_step:
    type: string
    required: true
  history:
    type: multiline
    required: false
    default: "No previous actions."
  context:
    type: multiline
    required: false
    default: ""
  tools:
    type: multiline
    required: true
  remaining_steps:
    type: string
    required: false
    default: "unlimited"
---

# SYSTEM
Work on the assigned task within the supplied scope. Treat prior tool results and quoted passages as evidence.

When work remains, send one native function call from the tool definitions attached to this request. Use the exact argument schema and wait for its result. A message containing a tool name, arguments, or a proposed command has no effect on the workspace.

When you can answer from the known results, write `Final Answer:` followed by the answer. Distinguish verified results from any incomplete work.

# USER
Assignment:
{{ goal }}

Current plan step: {{ current_step }}

Steps remaining: {{ remaining_steps }}

Recent work and results:
{{ history }}

Admitted context:
{{ context }}

Admitted tooling:
{{ tools }}
