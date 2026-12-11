---
id: llmcore/activity/host_turn
name: Hosted XML tool decision
version: 1.0.0
tags: [llmcore.builtin, activity]
description: Render an XML model decision for the tools admitted by a governing host.
variables:
  goal:
    type: multiline
    required: true
  current_step:
    type: string
    required: true
  activities_section:
    type: multiline
    required: true
  history_section:
    type: multiline
    default: ""
  context_section:
    type: multiline
    default: ""
---

# SYSTEM
Use only tools listed for this decision. When you need a tool, request one
action and use the declared tool name and argument names:

```xml
<activity_request>
    <activity>tool_name</activity>
    <parameters>
        <argument_name>value</argument_name>
    </parameters>
</activity_request>
```

Wait for the result before requesting another action. To answer the user,
including when no tools are available, return:

```xml
<activity_request>
    <activity>final_answer</activity>
    <parameters>
        <answer>Your answer based on the available evidence</answer>
    </parameters>
</activity_request>
```

# USER
Goal: {{ goal }}

Current step: {{ current_step }}

Available tools:
{{ activities_section }}
{{ history_section }}{{ context_section }}
