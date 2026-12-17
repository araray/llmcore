# src/llmcore/memory/context_builder.py
"""
Core context assembly and truncation logic for the MemoryManager.

This module is responsible for the detailed process of building the final
context payload to be sent to an LLM. It gathers various components like
system messages, chat history, and user-provided context items, assembles them
according to a defined priority, and truncates them intelligently if the
payload exceeds the model's token limit.
"""

import logging
from collections import Counter
from collections.abc import Callable
from itertools import groupby
from typing import Any

from ..context.budgeting import ContextBudget, build_context_budget
from ..context.guidance import prepend_request_guidance
from ..context.history_handoff import ResolvedHistoryHandoff, ToolResultProjection, project_tool_result_history
from ..context.messages import (
    ToolPairRepair,
    is_native_tool_message,
    sanitize_tool_message_pairs,
    tool_exchange_spans,
)
from ..context.tool_feedback import required_tool_exchange
from ..exceptions import ContextError, RequiredContextOverflow, RequiredFeedbackOverflow
from ..models import (
    ChatSession,
    ContextItem,
    ContextItemType,
    ContextPreparationDetails,
    ContextPreparationEvidence,
    Message,
    PreparationAction,
    PreparationSource,
)
from ..models import Role as LLMCoreRole
from ..tokens import MessageTokenCounter

logger = logging.getLogger(__name__)

_HistoryInterval = tuple[PreparationAction, PreparationSource, ResolvedHistoryHandoff]


class _PreparationObservations:
    """Attribute projection and repair to the input objects used on this attempt."""

    def __init__(
        self, note_sources: dict[int, PreparationSource], *, enabled: bool, rendered_retrieval: bool,
    ) -> None:
        self.enabled = enabled
        self.rendered_retrieval = rendered_retrieval
        self.note_sources = note_sources
        self.history_sources: dict[int, PreparationSource] = {}
        self.retrieval_items: set[int] = set()
        self.changes: Counter[tuple[PreparationAction, PreparationSource]] = Counter()
        self.repairs: Counter[ToolPairRepair] = Counter()

    def source(self, category: str, message: Message) -> PreparationSource:
        if category == "system_history":
            return "system"
        if category == "history_chat":
            if label := self.note_sources.get(id(message)) or self.history_sources.get(id(message)):
                return label
            return "tool_exchange" if is_native_tool_message(message) else "history"
        if category == "final_user_query":
            return "retrieval_query" if self.rendered_retrieval else "query"
        if id(message) in self.retrieval_items:
            return "retrieval"
        return "staged" if category == "explicitly_staged" else "active_item"

    def observe_item(self, category: str, item: ContextItem, message: Message, *, included: bool) -> None:
        if item.type in (ContextItemType.RAG_SNIPPET, ContextItemType.PRESET_RAG_CONTENT):
            self.retrieval_items.add(id(message))
        if item.is_truncated and included:
            self.changes["item_clipped", self.source(category, message)] += 1

    def repair(
        self, messages: list[Message], labels: list[PreparationSource],
    ) -> tuple[list[Message], list[PreparationSource]]:
        removed: set[int] = set()

        def record(index: int, action: ToolPairRepair) -> None:
            self.repairs[action] += 1
            if action == "orphan_result":
                removed.add(index)
            if self.enabled:
                self.changes[action, labels[index]] += 1

        repaired = sanitize_tool_message_pairs(messages, on_repair=record)
        return repaired, [label for index, label in enumerate(labels) if index not in removed]

    def build_evidence(
        self,
        prepared: list[Message],
        sources: list[PreparationSource],
        original: list[Message],
        intervals: tuple[_HistoryInterval, ...],
    ) -> ContextPreparationEvidence | None:
        if not self.enabled:
            return None
        evidence = ContextPreparationEvidence(
            sources=tuple(sources),
            changes=tuple((action, label, count) for (action, label), count in sorted(self.changes.items())),
        )
        evidence._message_objects = tuple(prepared)
        evidence._handoffs = {
            action: (handoff.start, handoff.end, handoff.message, tuple(original[handoff.start:handoff.end]))
            for action, _, handoff in intervals
        }
        return evidence


async def build_context_payload(
    session: ChatSession,
    provider: MessageTokenCounter,
    target_model: str,
    max_model_tokens: int,
    config: dict[str, Any],
    active_context_item_ids: list[str] | None = None,
    explicitly_staged_items: list[Message | ContextItem] | None = None,
    message_inclusion_map: dict[str, bool] | None = None,
    final_user_query_content: str = "",
    *,
    observe_preparation: bool = False,
    rendered_retrieval: bool = False,
    required_tool_result_ids: tuple[str, ...] = (),
    required_inline_image_ids: tuple[str, ...] = (),
    history_handoff: ResolvedHistoryHandoff | None = None,
    active_history_handoff: ResolvedHistoryHandoff | None = None,
    tool_result_projections: tuple[ToolResultProjection, ...] = (),
    required_staged_tool_result_projections: tuple[ToolResultProjection, ...] = (),
    request_guidance: str | None = None,
    response_token_reserve: int | None = None,
    measured_input_count: Callable[[list[Message]], int] | None = None,
) -> ContextPreparationDetails:
    """
    Assembles and truncates the context payload, returning detailed information.

    This is the core function that implements the multi-stage process of
    assembling the final context. It prioritizes what to include, and then
    decides what to truncate if the model's token limit is exceeded.

    Args:
        session: The ChatSession containing messages and context items.
        provider: The LLM provider instance for token counting.
        target_model: The specific model name.
        max_model_tokens: The precise context length for the target model.
        config: A dictionary containing context management settings.
        active_context_item_ids: List of context item IDs to include from the session.
        explicitly_staged_items: Items to include with high priority.
        message_inclusion_map: A map to filter chat history messages.
        final_user_query_content: The final, potentially RAG-formatted, user query.
        history_handoff: A verified interval replacement in the prepared history.
        active_history_handoff: A later verified interval following the saved task.
        tool_result_projections: Verified replacement text for optional saved native results.
        required_staged_tool_result_projections: Verified replacement text for mandatory staged results.
        request_guidance: Literal guidance for the prepared query only.
        response_token_reserve: Output space to reserve for this request.

    Returns:
        A `ContextPreparationDetails` object containing the final messages,
        token counts, and truncation details.
    """
    reserved_response_tokens = (config.get("reserved_response_tokens", 500)
                                if response_token_reserve is None else response_token_reserve)
    tool_schema_tokens = config.get("tool_schema_tokens", 0)
    safety_margin_tokens = config.get("safety_margin_tokens", 0)
    inclusion_priority = config.get("inclusion_priority_order", [])
    truncation_priority = config.get("truncation_priority_order", [])
    feedback = required_tool_exchange(session.messages, required_tool_result_ids)
    image_ids = set(required_inline_image_ids)
    images = tuple(message for message in session.messages if message.id in image_ids) if image_ids else ()
    if len(images) != len(image_ids) or any(
        message.role != LLMCoreRole.USER or not message.metadata.get("inline_images") for message in images
    ):
        raise ContextError("Required inline images have ambiguous or missing source messages")
    required = (*feedback, *images)
    intervals = tuple(
        (action, label, handoff) for action, label, handoff in (
            ("history_handoff", "compacted_history", history_handoff),
            ("active_history_handoff", "compacted_active_history", active_history_handoff),
        ) if handoff is not None
    )
    messages = session.messages
    if tool_result_projections or required_staged_tool_result_projections:
        required_ids = {message.id for message in required}
        replaced_by_handoff = {
            message.id for _, _, handoff in intervals for message in messages[handoff.start:handoff.end]
        }
        messages = project_tool_result_history(
            messages, tool_result_projections, protected_ids=replaced_by_handoff | (required_ids - set(required_tool_result_ids)),
            required_projections=required_staged_tool_result_projections, required_result_ids=required_tool_result_ids,
        )
        required = tuple(message for message in messages if message.id in required_ids)
    task = messages[active_history_handoff.start - 1] if active_history_handoff else None
    history, required_history, note_sources = _project_history(messages, required, intervals, task)
    protected = frozenset(map(id, required_history))
    preserve_query = bool(protected or request_guidance or response_token_reserve is not None)
    if preserve_query:
        required_categories = {"final_user_query"}
        if protected:
            required_categories.add("history_chat")
        if any(message.role == LLMCoreRole.SYSTEM for message in history):
            required_categories.add("system_history")
        if not required_categories.issubset(inclusion_priority) or any(
            message_inclusion_map and not message_inclusion_map.get(message.id, True) for message in required_history
        ):
            raise ContextError("Context policy excludes mandatory history or instructions")
        if (intervals or images or request_guidance) and any(
            inclusion_priority.count(category) != 1 for category in required_categories
        ):
            raise ContextError("Context policy repeats a mandatory context component")

    budget = build_context_budget(
        context_window_tokens=max_model_tokens,
        reserved_output_tokens=reserved_response_tokens,
        tool_schema_tokens=tool_schema_tokens,
        safety_margin_tokens=safety_margin_tokens,
    )
    available_tokens_for_prompt = budget.prompt_tokens_available
    truncation_actions: dict[str, Any] = {"details": [], "budget": budget.to_dict()}
    truncation_applied = False
    if measured_input_count is not None:
        if (response_token_reserve is None or protected or intervals or tool_result_projections or active_context_item_ids
                or explicitly_staged_items or message_inclusion_map or request_guidance
                or rendered_retrieval or tool_schema_tokens
                or len(history) not in (1, 2) or history[-1].role != LLMCoreRole.USER
                or any(message.role != LLMCoreRole.SYSTEM for message in history[:-1])
                or final_user_query_content != history[-1].content):
            raise ContextError("Measured context requires an unmodified standalone text request")
        return _prepare_measured_payload(
            history, inclusion_priority, measured_input_count, budget, target_model, max_model_tokens,
            truncation_actions, observe_preparation=observe_preparation,
        )
    if budget.reserve_overflows_context:
        truncation_actions["details"].append(
            "Context reserves exceed the model window by "
            f"{budget.reserve_overflow_tokens} token(s)."
        )

    all_categories = set(inclusion_priority) | set(truncation_priority)
    components: dict[str, list[Message]] = {cat: [] for cat in all_categories}
    component_tokens: dict[str, int] = dict.fromkeys(all_categories, 0)
    observations = _PreparationObservations(
        note_sources, enabled=observe_preparation, rendered_retrieval=rendered_retrieval,
    )
    if observe_preparation and tool_result_projections:
        observations.changes["history_tool_result", "tool_exchange"] = len(tool_result_projections)
    if observe_preparation and required_staged_tool_result_projections:
        observations.changes["required_staged_tool_result", "tool_exchange"] = len(required_staged_tool_result_projections)

    # 1. Gather and Prepare All Potential Components
    for action, _, handoff in intervals:
        covered = session.messages[handoff.start:handoff.end]
        name = "History handoff" if action == "history_handoff" else "Active history handoff"
        truncation_actions["details"].append(f"{name} replaced {len(covered)} message(s).")
        if observe_preparation:
            observations.changes.update((action, observations.source("history_chat", message)) for message in covered)
    # System messages from session history
    for msg in history:
        if msg.role == LLMCoreRole.SYSTEM:
            if msg.tokens is None:
                msg.tokens = await provider.count_message_tokens([msg], target_model)
            components["system_history"].append(msg)
            component_tokens["system_history"] += msg.tokens or 0

    # Explicitly staged items
    if explicitly_staged_items:
        for item in explicitly_staged_items:
            formatted_msg = await _format_and_tokenize_item_as_message(
                item, provider, target_model, "explicitly_staged", config
            )
            components["explicitly_staged"].append(formatted_msg)
            component_tokens["explicitly_staged"] += formatted_msg.tokens or 0
            if "explicitly_staged" in inclusion_priority and isinstance(item, ContextItem):
                truncation_applied |= item.is_truncated
            if observe_preparation and isinstance(item, ContextItem):
                observations.observe_item(
                    "explicitly_staged", item, formatted_msg, included="explicitly_staged" in inclusion_priority,
                )

    # Active user items from session pool
    if active_context_item_ids and session.context_items:
        for item_id in active_context_item_ids:
            item = session.get_context_item(item_id)
            if item:
                formatted_msg = await _format_and_tokenize_item_as_message(
                    item, provider, target_model, "user_items_active", config
                )
                components["user_items_active"].append(formatted_msg)
                component_tokens["user_items_active"] += formatted_msg.tokens or 0
                if "user_items_active" in inclusion_priority:
                    truncation_applied |= item.is_truncated
                if observe_preparation:
                    observations.observe_item(
                        "user_items_active", item, formatted_msg, included="user_items_active" in inclusion_priority,
                    )

    # Final User Query
    last_user_message_obj = next(
        (msg for msg in reversed(history) if msg.role == LLMCoreRole.USER), None
    )
    final_query_message = Message(
        role=LLMCoreRole.USER,
        content=prepend_request_guidance(final_user_query_content, request_guidance),
        session_id=session.id,
        id=f"final_query_{last_user_message_obj.id if last_user_message_obj else 'new'}",
    )
    final_query_message.tokens = await provider.count_message_tokens(
        [final_query_message], target_model
    )
    components["final_user_query"] = [final_query_message]
    component_tokens["final_user_query"] = final_query_message.tokens or 0

    essential = []
    essential_count = 0
    if preserve_query:
        essential_by_category = {
            "system_history": components.get("system_history", []),
            "history_chat": required_history,
            "final_user_query": [final_query_message],
        }
        essential = [message for category in inclusion_priority for message in essential_by_category.get(category, ())]
        essential_count = await provider.count_message_tokens(essential, target_model)
        if essential_count > available_tokens_for_prompt:
            reserved = budget.reserved_non_prompt_tokens
            if feedback:
                raise RequiredFeedbackOverflow(
                    target_model, max_model_tokens, essential_count, available_tokens_for_prompt, reserved,
                )
            source_name = (
                "inline_images" if images else "history_handoff" if intervals else
                "request_guidance" if request_guidance else "chat_request"
            )
            raise RequiredContextOverflow(
                target_model, max_model_tokens, essential_count, available_tokens_for_prompt, reserved,
                source=source_name,
            )
        # The previous attempt may have used a different tokenizer.
        for message in required_history:
            message.tokens = await provider.count_message_tokens([message], target_model)

    history_messages = _select_context_history(
        history, last_user_message_obj, message_inclusion_map, observations,
        include_history="history_chat" in inclusion_priority,
    )
    tokens_for_non_history = sum(
        component_tokens.get(cat, 0) for cat in inclusion_priority if cat != "history_chat"
    )
    budget_for_history = available_tokens_for_prompt - tokens_for_non_history
    if protected:
        if not protected.issubset(map(id, history_messages)):
            raise ContextError("Preparation could not retain the required history")
        budget_for_history = max(budget_for_history, sum(message.tokens or 0 for message in required_history))
    if preserve_query:
        # All other components can yield to the bound query and exchange.
        truncation_priority = [
            category for category in dict.fromkeys([*truncation_priority, *inclusion_priority])
            if category not in ("system_history", "final_user_query")
        ]

    built_history, built_tokens = await _build_history_messages(
        history_messages, provider, target_model, budget_for_history, config, protected=protected,
    )
    components["history_chat"] = built_history
    component_tokens["history_chat"] = built_tokens
    omitted_history = len(history_messages) - len(built_history)
    if omitted_history > 0 and "history_chat" in inclusion_priority:
        truncation_actions["details"].append(f"History selection omitted {omitted_history} message(s).")
        truncation_applied = True
        if observe_preparation:
            retained = Counter(map(id, built_history))
            for message in history_messages:
                identifier = id(message)
                if retained[identifier]:
                    retained[identifier] -= 1
                else:
                    observations.changes["history_budget", observations.source("history_chat", message)] += 1

    truncation_applied |= _trim_context_components(
        components, component_tokens, inclusion_priority, truncation_priority,
        available_tokens_for_prompt, protected, truncation_actions["details"], observations,
    )

    assembled = [message for category in inclusion_priority for message in components[category]]
    sources = [
        observations.source(category, message)
        for category in inclusion_priority for message in components[category]
    ] if observe_preparation else []
    final_payload_messages, sources = observations.repair(assembled, sources)
    if observations.repairs["orphan_result"]:
        truncation_actions["details"].append(
            "Removed orphan tool result message(s) during context preparation."
        )
        truncation_applied = True
    if observations.repairs["request_repaired"]:
        truncation_actions["details"].append("Repaired dangling tool declarations during context preparation.")
        truncation_applied = True
    current_tokens = sum(msg.tokens or 0 for msg in final_payload_messages)

    # Final check
    if current_tokens > available_tokens_for_prompt:
        # This should be a rare case, but as a safeguard
        logger.error(
            "Context still too long (%s/%s) after all truncation.",
            current_tokens,
            available_tokens_for_prompt,
        )
        # We might need a final, more aggressive truncation here, or raise an error.
        # For now, we'll let the caller handle the oversized payload.

    final_token_count = await provider.count_message_tokens(final_payload_messages, target_model)
    if preserve_query:
        final_payload_messages, sources, fell_back = _retain_mandatory_payload(
            final_payload_messages, sources, essential, final_token_count, available_tokens_for_prompt, observations,
        )
        if fell_back:
            final_token_count = essential_count
            truncation_actions["details"].append("Kept mandatory input after counting the complete context.")
            truncation_applied = True
    evidence = observations.build_evidence(final_payload_messages, sources, session.messages, intervals)

    return ContextPreparationDetails(
        prepared_messages=final_payload_messages,
        final_token_count=final_token_count,
        mandatory_input_tokens=essential_count if preserve_query else None,
        max_tokens_for_model=max_model_tokens,
        reserved_response_tokens=budget.reserved_output_tokens,
        tool_schema_tokens=budget.tool_schema_tokens,
        safety_margin_tokens=budget.safety_margin_tokens,
        available_context_tokens=budget.prompt_tokens_available,
        truncation_actions_taken=truncation_actions,
        context_truncation_applied=truncation_applied,
        **({"preparation_evidence": evidence} if evidence is not None else {}),
    )


def _prepare_measured_payload(
    history: list[Message],
    inclusion_priority: list[str],
    measured_input_count: Callable[[list[Message]], int],
    budget: ContextBudget,
    target_model: str,
    max_model_tokens: int,
    truncation_actions: dict[str, Any],
    *,
    observe_preparation: bool,
) -> ContextPreparationDetails:
    """Use a provider tokenizer measurement for the exact standalone input."""
    query = history[-1].model_copy(update={"id": f"final_query_{history[-1].id}"})
    text_components = {"system_history": history[:-1], "final_user_query": [query]}
    messages = [message for category in inclusion_priority for message in text_components.get(category, ())]
    count = measured_input_count(messages)
    available = budget.prompt_tokens_available
    if budget.reserve_overflows_context or count > available:
        raise RequiredContextOverflow(
            target_model, max_model_tokens, count, available, budget.reserved_non_prompt_tokens, source="chat_request",
        )
    evidence = None
    if observe_preparation:
        evidence = ContextPreparationEvidence(
            sources=tuple("system" if message.role == LLMCoreRole.SYSTEM else "query" for message in messages),
            changes=(),
        )
        evidence._message_objects = tuple(messages)
    return ContextPreparationDetails(
        prepared_messages=messages, final_token_count=count, max_tokens_for_model=max_model_tokens,
        reserved_response_tokens=budget.reserved_output_tokens, tool_schema_tokens=budget.tool_schema_tokens,
        safety_margin_tokens=budget.safety_margin_tokens, available_context_tokens=available,
        truncation_actions_taken={**truncation_actions, "input_token_basis": "provider_tokenizer"},
        context_truncation_applied=False, preparation_evidence=evidence,
    )


def _select_context_history(
    history: list[Message],
    last_user_message: Message | None,
    inclusion_map: dict[str, bool] | None,
    observations: _PreparationObservations,
    *,
    include_history: bool,
) -> list[Message]:
    if not include_history:
        return []

    def belongs_to_history(message: Message) -> bool:
        return (
            message.role != LLMCoreRole.SYSTEM
            and (last_user_message is None or message.id != last_user_message.id)
        )

    # Repair the original ranges before excluding separators or joining ranges.
    # Otherwise an orphan could attach to an earlier request that reused its wire ID.
    selected = []
    for included, original in groupby(history, key=belongs_to_history):
        if not included:
            continue
        run = list(original)
        sources = [observations.source("history_chat", message) for message in run] if observations.enabled else []
        repaired, labels = observations.repair(run, sources)
        selected.extend(repaired)
        if observations.enabled:
            observations.history_sources.update(zip(map(id, repaired), labels, strict=True))
    if not inclusion_map:
        return selected

    allowed = []
    for start, end in tool_exchange_spans(selected):
        unit = selected[start:end]
        if all(inclusion_map.get(message.id, True) for message in unit):
            allowed.extend(unit)
        elif observations.enabled:
            observations.changes.update(("history_policy", observations.source("history_chat", msg)) for msg in unit)
    return allowed


def _trim_context_components(
    components: dict[str, list[Message]],
    component_tokens: dict[str, int],
    inclusion_priority: list[str],
    truncation_priority: list[str],
    available_tokens: int,
    protected: frozenset[int],
    details: list[str],
    observations: _PreparationObservations,
) -> bool:
    current_tokens = sum(component_tokens[category] for category in inclusion_priority)
    if current_tokens <= available_tokens:
        return False

    logger.info("Context over budget (%s/%s). Applying truncation.", current_tokens, available_tokens)
    truncated = False
    for category in truncation_priority:
        if current_tokens <= available_tokens:
            break
        occurrences = inclusion_priority.count(category)
        if not occurrences:
            continue
        tokens_to_free = current_tokens - available_tokens
        kept, removed, freed = _truncate_message_list_from_start(
            components[category], (tokens_to_free + occurrences - 1) // occurrences, protected=protected,
        )
        if freed <= 0:
            continue
        details.append(f"Truncated '{category}': removed {len(removed)} item(s), freed {freed} tokens.")
        components[category] = kept
        current_tokens -= freed * occurrences
        truncated = True
        if observations.enabled:
            for message in removed:
                observations.changes["late_budget", observations.source(category, message)] += occurrences
    return truncated


def _retain_mandatory_payload(
    messages: list[Message],
    sources: list[PreparationSource],
    essential: list[Message],
    token_count: int,
    available_tokens: int,
    observations: _PreparationObservations,
) -> tuple[list[Message], list[PreparationSource], bool]:
    mandatory = set(map(id, essential))
    if not mandatory.issubset(map(id, messages)):
        raise ContextError("Prepared context lost mandatory messages")
    if token_count <= available_tokens:
        return messages, sources, False

    # Aggregate tokenization can exceed the sum of isolated estimates.
    if observations.enabled:
        kept = []
        for message, label in zip(messages, sources, strict=True):
            if id(message) in mandatory:
                kept.append(label)
            else:
                observations.changes["late_budget", label] += 1
        sources = kept
    return essential, sources, True


def _project_history(
    messages: list[Message],
    required: tuple[Message, ...],
    intervals: tuple[_HistoryInterval, ...],
    task: Message | None,
) -> tuple[list[Message], tuple[Message, ...], dict[int, PreparationSource]]:
    if not intervals:
        return messages, required, {}

    current = next((message for message in reversed(messages) if message.role == LLMCoreRole.USER), None)
    mandatory_ids = {message.id for message in required}
    if task is not None:
        if task is current or task.role != LLMCoreRole.USER or sum(m.id == task.id for m in messages) != 1:
            raise ContextError("The active history handoff has no distinct saved task")
        mandatory_ids.add(task.id)
    projected, note_sources = [], {}
    cursor = 0
    existing = {message.id for message in messages}
    for _, label, handoff in intervals:
        if handoff.start < cursor or any(
            message is current or message.id in mandatory_ids for message in messages[handoff.start:handoff.end]
        ):
            raise ContextError("History handoff overlaps the current request or required history")
        if handoff.message.id in existing:
            raise ContextError("History handoff message identity already exists in the transcript")
        # Copy attempt-local token estimates, including when a pool prepares another route.
        projected.extend(message.model_copy(deep=True) for message in messages[cursor:handoff.start])
        note = handoff.message.model_copy(deep=True)
        projected.append(note)
        note_sources[id(note)] = label
        existing.add(note.id)
        cursor = handoff.end
    projected.extend(message.model_copy(deep=True) for message in messages[cursor:])
    mandatory = tuple(message for message in projected if id(message) in note_sources or message.id in mandatory_ids)
    return projected, mandatory, note_sources


async def _format_and_tokenize_item_as_message(
    item: Message | ContextItem,
    provider: MessageTokenCounter,
    target_model: str,
    item_category: str,
    config: dict[str, Any],
) -> Message:
    """Formats a ContextItem into a Message or tokenizes an existing Message."""

    # Type validation: ensure item is Message or ContextItem
    if not isinstance(item, (Message, ContextItem)):
        raise TypeError(
            f"explicitly_staged_items must contain Message or ContextItem objects, "
            f"got {type(item).__name__}. Ensure all items are properly typed."
        )

    if isinstance(item, Message):
        if item.tokens is None:
            item.tokens = await provider.count_message_tokens([item], target_model)
        return item

    max_chars_per_item = config.get("max_chars_per_user_item", 40000)
    content_for_llm = item.content
    item.is_truncated = False
    if not item.metadata.get("ignore_char_limit", False) and len(item.content) > max_chars_per_item:
        content_for_llm = item.content[:max_chars_per_item]
        item.is_truncated = True

    item_type_str = item.type.value if isinstance(item.type, ContextItemType) else str(item.type)
    source_desc = f"SourceID: {item.source_id}" if item.source_id else f"ID: {item.id}"
    header = f"--- Context Item ({source_desc}, Type: {item_type_str}) ---"
    footer = f"--- End Context Item ({source_desc}) ---"
    formatted_content = f"{header}\n{content_for_llm}\n{footer}"

    msg = Message(
        role=LLMCoreRole.USER,  # Using USER role for context items to be clearly separated
        content=formatted_content,
        session_id=item.metadata.get("session_id_for_message", "context_item_session"),
        id=f"{item_category}_{item.id}",
    )
    msg.tokens = await provider.count_message_tokens([msg], target_model)
    return msg


async def _build_history_messages(
    history_messages: list[Message],
    provider: MessageTokenCounter,
    target_model: str,
    budget: int,
    config: dict[str, Any],
    *,
    protected: frozenset[int] = frozenset(),
) -> tuple[list[Message], int]:
    """Builds the chat history part of the context within a given token budget."""
    if not history_messages or (budget <= 0 and not protected):
        return [], 0

    user_retained_count = config.get("user_retained_messages_count", 5)

    for msg in history_messages:
        if msg.tokens is None:
            msg.tokens = await provider.count_message_tokens([msg], target_model)

    units = [
        (start, end, sum(message.tokens or 0 for message in history_messages[start:end]))
        for start, end in tool_exchange_spans(history_messages)
    ]
    selected = {
        index for index, (start, _, _) in enumerate(units) if id(history_messages[start]) in protected
    }
    current_tokens = sum(units[index][2] for index in selected)
    num_user_retained = 0

    # Select complete units, then render them in original transcript order.
    for index in range(len(units) - 1, -1, -1):
        if index in selected:
            continue
        start, _, tokens = units[index]
        if current_tokens + tokens > budget:
            break
        selected.add(index)
        current_tokens += tokens
        if history_messages[start].role == LLMCoreRole.USER:
            num_user_retained += 1
            if user_retained_count > 0 and num_user_retained >= user_retained_count:
                break

    if current_tokens < budget:
        candidates = sorted(
            (index for index in range(len(units)) if index not in selected),
            key=lambda index: history_messages[units[index][1] - 1].timestamp,
            reverse=True,
        )
        for index in candidates:
            _, _, tokens = units[index]
            if current_tokens + tokens > budget:
                break
            current_tokens += tokens
            selected.add(index)

    selected_history = []
    for index in sorted(selected):
        start, end, _ = units[index]
        selected_history.extend(history_messages[start:end])
    return selected_history, current_tokens


def _truncate_message_list_from_start(
    messages: list[Message], tokens_to_free: int, *, protected: frozenset[int] = frozenset()
) -> tuple[list[Message], list[Message], int]:
    """Evict whole native exchanges from the beginning of a component."""
    freed_so_far = 0
    kept, removed = [], []
    for start, end in tool_exchange_spans(messages):
        if freed_so_far >= tokens_to_free:
            kept.extend(messages[start:])
            break
        group = messages[start:end]
        if id(group[0]) in protected:
            kept.extend(group)
        else:
            removed.extend(group)
            freed_so_far += sum(message.tokens or 0 for message in group)
    return kept, removed, freed_so_far
